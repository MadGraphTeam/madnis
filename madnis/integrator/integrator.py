import dataclasses
import itertools
import math
import signal
import time
import warnings
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import astuple, dataclass, field
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from ..nn import MLP, DiscreteMADE, DiscreteTransformer, Distribution, Flow, MixedFlow
from .buffer import Buffer, ChannelBuffer
from .integrand import Integrand
from .losses import MultiChannelLoss, kl_divergence, stratified_variance, variance
from .metrics import (
    IntegrationMetrics,
    UnweightingMetrics,
    integration_metrics,
    unweighting_metrics,
)
from .monitoring import StepTiming, TrainingStatistics, peak_memory, synchronize

# Decay factor of the moving averages used to estimate the channel-wise cut efficiencies
EFFICIENCY_DECAY = 0.8


@dataclass
class TrainingStatus:
    """
    Contains the MadNIS training status to pass it to a callback function. It is returned by
    ``Integrator.train_step`` and passed to the callback of ``Integrator.train``. All quantities
    are computed from the samples of the training step, without evaluating the integrand at
    additional points. Buffered steps do not generate new samples, so the integration metrics
    and sample counts are only available for online steps.

    Args:
        step: optimization step
        loss: loss from the optimization step
        buffered: whether the optimization was performed on buffered samples
        learning_rate: current learning rate if learning rate scheduler is present
        dropped_channels: number of channels dropped after this optimization step
        integration: integration metrics of the online batch, with channel-wise integrals,
            errors and relative standard deviations. None for buffered steps.
        unweighting: unweighting metrics of the online batch, combined over all channels. Only
            computed with ``unweighting_status=True`` in the ``Integrator``, otherwise None.
        channel_unweighting: channel-wise unweighting metrics of the online batch for
            multi-channel integrals, computed like ``unweighting``
        sample_count: number of samples generated in this step, including samples with zero
            integrand. This is the number of integrand evaluations.
        nonzero_count: number of generated samples with non-zero integrand
        invalid_count: number of invalid integrand values that were set to zero, see the
            ``invalid_integrand`` argument of the ``Integrator``
        channel_sample_counts: channel-wise ``sample_count`` for multi-channel integrals
        channel_nonzero_counts: channel-wise ``nonzero_count`` for multi-channel integrals
        negative_weight_fraction: fraction of negative weights among the non-zero weights of
            the online batch
        grad_norm: norm of the gradients before clipping, or None if the step was skipped
        grad_clipped: whether the gradients were clipped, see ``grad_clip_threshold``
        skipped: whether the optimization was skipped because the loss was nan
        buffer_size: number of samples in the buffer after this step
        buffer_stored: number of samples stored in the buffer in this step
        active_channels: number of active channels for multi-channel integrals
        timing: wall times of the training step
    """

    step: int
    loss: float
    buffered: bool
    learning_rate: float | None
    dropped_channels: int
    integration: IntegrationMetrics | None = None
    unweighting: UnweightingMetrics | None = None
    channel_unweighting: list[UnweightingMetrics] | None = None
    sample_count: int = 0
    nonzero_count: int = 0
    invalid_count: int = 0
    channel_sample_counts: list[int] | None = None
    channel_nonzero_counts: list[int] | None = None
    negative_weight_fraction: float | None = None
    grad_norm: float | None = None
    grad_clipped: bool = False
    skipped: bool = False
    buffer_size: int = 0
    buffer_stored: int = 0
    active_channels: int | None = None
    timing: StepTiming = field(default_factory=StepTiming)

    @property
    def cut_efficiency(self) -> float | None:
        """Fraction of the generated samples with non-zero integrand, None for buffered steps"""
        if self.sample_count == 0:
            return None
        return self.nonzero_count / self.sample_count


@dataclass
class _StepRecord:
    """Information collected during a training step to build the ``TrainingStatus``"""

    timing: StepTiming = field(default_factory=StepTiming)
    collect_weights: bool = False
    weights: torch.Tensor | None = None
    weight_channels: torch.Tensor | None = None
    zero_counts: torch.Tensor | None = None
    sample_counts: torch.Tensor | None = None
    nonzero_counts: torch.Tensor | None = None
    invalid_count: int = 0
    grad_norm: float | None = None
    grad_clipped: bool = False
    skipped: bool = False
    buffer_stored: int = 0


@dataclass
class SampleBatch:
    """
    Contains a batch of samples

    Args:
        x: samples generated by the flow, shape (n, dim)
        y: remapped samples returned by the integrand, shape (n, remapped_dim)
        q_sample: probabilities of the samples, shape (n, )
        func_vals: integrand value, shape (n, )
        channels: channels indices for multi-channel integration, shape (n, ), otherwise None
        alphas_prior: prior channel weights, shape (n, channels), or None for single-channel
            integration
        alpha_channel_indices: channel indices if not all prior channel weights are stored,
            otherwise None
        integration_channels: index of the channel group in case the integration is performed at the
            level of channel groups, shape (n, ), otherwise None
        weights: integration weight, shape (n, ). Only set when returned from Integrator.sample
            function, otherwise None.
        alphas: channel weights including learned correction, shape (n, channels). Only set when
            returned from Integrator.sample function, otherwise None.
        zero_counts: channel-wise counts of samples with zero-weights that are not included in the
            batch, shape (channels, ). This field is ignored by most methods, as it behaves
            does not have the batch size as its first dimension
    """

    x: torch.Tensor
    y: torch.Tensor | None
    q_sample: torch.Tensor
    func_vals: torch.Tensor
    channels: torch.Tensor | None
    alphas_prior: torch.Tensor | None = None
    alpha_channel_indices: torch.Tensor | None = None
    integration_channels: torch.Tensor | None = None
    weights: torch.Tensor | None = None
    alphas: torch.Tensor | None = None
    zero_counts: torch.Tensor | None = None

    def __iter__(self) -> Iterable[torch.Tensor | None]:
        """
        Returns iterator over the fields of the class
        """
        return iter(astuple(self)[:-1])

    def map(self, func: Callable[[torch.Tensor], torch.Tensor]) -> "SampleBatch":
        """
        Applies function to all fields in the batch that are not None and returns a new SampleBatch

        Args:
            func: function that is applied to all fields in the batch. Expects a tensor as argument
                and returns a new tensor
        Returns:
            Transformed SampleBatch
        """
        return SampleBatch(*(None if field is None else func(field) for field in self))

    def split(self, batch_size: int) -> Iterable["SampleBatch"]:
        """
        Splits up the fields into batches and yields SampleBatch objects for every batch.

        Args:
            batch_size: maximal size of the batches
        Returns:
            Iterator over the batches
        """
        for batch in zip(
            *(
                itertools.repeat(None) if field is None else field.split(batch_size)
                for field in self
            )
        ):
            yield SampleBatch(*batch)

    @staticmethod
    def cat(batches: Iterable["SampleBatch"]) -> "SampleBatch":
        """
        Concatenates multiple batches. If the field zero_counts is not None, the zero_counts of
        all batches are added.

        Args:
            batches: Iterable over SampleBatch objects
        Return:
            New SamplaBatch object containing the concatenated batches
        """
        cat_batch = SampleBatch(
            *(
                None if item[0] is None else torch.cat(item, dim=0)
                for item in zip(*batches)
            )
        )
        if batches[0].zero_counts is not None:
            cat_batch.zero_counts = torch.stack(
                [batch.zero_counts for batch in batches], dim=1
            ).sum(dim=1)
        return cat_batch


class Integrator(nn.Module):
    """
    Implements MadNIS training and integration logic. MadNIS integrators are torch modules, so
    their state can easily be saved and loaded using the torch.save and torch.load methods.
    """

    def __init__(
        self,
        integrand: Callable[[torch.Tensor], torch.Tensor] | Integrand,
        dims: int = 0,
        flow: Distribution | None = None,
        flow_kwargs: dict[str, Any] = {},
        discrete_flow_kwargs: dict[str, Any] = {},
        discrete_model: Literal["made", "transformer"] = "made",
        train_channel_weights: bool = True,
        cwnet: nn.Module | None = None,
        cwnet_kwargs: dict[str, Any] = {},
        loss: MultiChannelLoss | None = None,
        optimizer: (
            Optimizer | Callable[[Iterable[nn.Parameter]], Optimizer] | None
        ) = None,
        batch_size: int = 1024,
        batch_size_per_channel: int = 0,
        learning_rate: float = 1e-3,
        scheduler: LRScheduler | Callable[[Optimizer], LRScheduler] | None = None,
        uniform_channel_ratio: float = 1.0,
        integration_history_length: int = 20,
        drop_zero_integrands: bool = False,
        batch_size_threshold: float = 0.5,
        max_oversampling: float = 10.0,
        buffer_capacity: int = 0,
        minimum_buffer_size: int = 50,
        buffered_steps: int = 0,
        max_stored_channel_weights: int | None = None,
        channel_dropping_threshold: float = 0.0,
        channel_dropping_interval: int = 100,
        channel_grouping_mode: Literal["none", "uniform", "learned"] = "none",
        freeze_cwnet_iteration: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        rescale_dropped_zeros: bool = True,
        buffer_unweighting_quantile: float | None = None,
        buffer_weight_limit: float | None = None,
        grad_clip_threshold: float | None = None,
        invalid_integrand: Literal["raise", "zero"] = "raise",
        detailed_timing: bool = False,
        unweighting_status: bool = False,
    ):
        """
        Args:
            integrand: the function to be integrated. In the case of a simple single-channel
                integration, the integrand function can directly be passed to the integrator.
                In more complicated cases, like multi-channel integrals, use the ``Integrand`` class.
            dims: dimension of the integration space. Only required if a simple function is given
                as integrand.
            flow: sampling distribution used for the integration. If None, a flow is constructed
                using the ``Flow`` class. Otherwise, it has to be compatible with a normalizing flow,
                i.e. have the interface defined in the ``Distribution`` class.
            flow_kwargs: If flow is None, these keyword arguments are passed to the `Flow`
                constructor.
            discrete_flow_kwargs: If flow is None, these keyword arguments are passed to the
                constructor of the discrete model (``DiscreteMADE`` or ``DiscreteTransformer``).
            discrete_model: If flow is None and the integrand has discrete dimensions, this
                specifies the model used for them, ``"made"`` for ``DiscreteMADE`` or
                ``"transformer"`` for ``DiscreteTransformer`` (single-channel only).
            train_channel_weights: If True, construct a channel weight network and train it. Only
                necessary if cwnet is None.
            cwnet: network used for the trainable channel weights. If None and
                train_channel_weights is True, the cwnet is built using the ``MLP`` class.
            cwnet_kwargs: If cwnet is None and train_channel_weights is True, these keyword
                arguments are passed to the ``MLP`` constructor.
            loss: Loss function used for training. If not provided, the KL divergence is chosen in
                the single-channel case and the stratified variance is chosen in the multi-channel
                case.
            optimizer: optimizer for the training. Can be an optimizer object or function that is
                called with the model parameters as argument and returns the optimizer. If None, the
                Adam optimizer is used.
            batch_size: Training batch size
            batch_size_per_channel: used to compute the batch size as a function of the number of
                active channels, ``batch_size + n_active_channels * batch_size_per_channel``
            learning_rate: learning rate used for the Adam optimizer
            scheduler: learning rate scheduler for the training. Can be a learning rate scheduler
                object or a function that gets the optimizer as argument and returns the scheduler.
                If None, a constant learning rate is used.
            uniform_channel_ratio: part of samples in each batch that will be distributed equally
                between all channels, value has to be between 0 and 1.
            integration_history_length: number of batches for which the channel-wise means and
                variances are stored. This is used for stratified sampling during integration, and
                during the training if uniform_channel_ratio is different from one.
            drop_zero_integrands: If True, points with integrand zero are dropped and not used for
                the optimization. See also ``rescale_dropped_zeros``.
            batch_size_threshold: During training, more samples are drawn in channels where the
                fraction of samples with non-zero integrand is below this threshold, such that
                on average at least batch_size_threshold times the requested number of samples
                in that channel have a non-zero integrand. The fraction is estimated from the
                previous training steps, so the number of samples is fixed before sampling and
                the integral estimates remain unbiased.
            max_oversampling: maximal number of samples drawn for a channel in one training step
                in units of the number of requested samples for that channel. This limits the
                cost of channels with a very small fraction of non-zero integrand values.
            buffer_capacity: number of samples that are stored for buffered training in every
                integration channel, i.e. in every channel group if channel grouping is used
            minimum_buffer_size: minimal total number of buffered samples, summed over all
                channels, to run buffered training
            buffered_steps: number of optimization steps on buffered samples after every online
                training step. The number of buffered samples per channel in each step is
                chosen in the same way as for the online training.
            max_stored_channel_weights: number of prior channel weights that are buffered for each
                sample. If None, all prior channel weights are saved, otherwise only those for the
                channels with the largest contributions.
            channel_dropping_threshold: all channels which a cumulated contribution to the
                integrand that is smaller than this threshold are dropped
            channel_dropping_interval: number of training steps after which channel dropping
                is performed
            channel_grouping_mode: If "none" all channels are treated as separate channels in the
                loss and integration, even when they grouped together. If "uniform", the channels
                within each group are sampled with equal probability. If "learned", a discrete
                normalizing flow is used to sample the channel index within a group.
            freeze_cwnet_iteration: If not None, specifies the training iteration after which the
                channel weight network is frozen
            device: torch device used for training and integration. If None, use default device.
            dtype: torch dtype used for training and integration. If None, use default dtype.
            rescale_dropped_zeros: Only relevant if drop_zero_integrands is True. If True, the
                sampling probabilities of the kept samples are multiplied by the channel-wise
                ratio of generated to kept samples, as done by ``drop_cuts_and_rescale`` in
                MadGraph7. Then all estimates computed from the kept samples are unbiased, in
                particular the channel-wise means and variances entering the loss and the
                buffered samples. If False, the kept samples are used with their original
                sampling probabilities.
            buffer_unweighting_quantile: If not None, the samples are partially unweighted before
                they are stored in the buffer, as done by the ``BufferUnweighter`` in MadGraph7.
                In every channel, the given quantile of the absolute non-zero weights is used as
                maximum weight. The sampling probabilities of the stored samples are multiplied by
                their acceptance probability and the channel-wise ratio of total to accepted
                samples, such that buffered training remains unbiased. MadGraph7 uses 0.95.
            buffer_weight_limit: If not None, the batches for buffered training are drawn from
                the buffer with a probability proportional to the weights of the samples, which
                gives batches of unweighted events. Every stored batch counts with its effective
                number of events, and weights above ``buffer_weight_limit`` times their mean are
                reduced to this value. Only supported for single-channel integrals.
            grad_clip_threshold: If not None or zero, the gradients are rescaled before every
                optimization step such that their global norm does not exceed
                ``grad_clip_threshold * sqrt(n)``, where n is the number of trained parameters.
                Hence, the root mean square of the gradient components is at most
                ``grad_clip_threshold``. This is the gradient clipping of MadGraph7, which uses
                0.003.
            invalid_integrand: Behavior for invalid integrand values, i.e. non-finite integrand
                values, negative or non-finite prior channel weights, and prior channel weights
                that are all zero at points with non-zero integrand. With "raise", an exception
                is raised. With "zero", the integrand is set to zero at these points, as
                MadGraph7 does for invalid reweighting factors, and they are counted in the
                training status and statistics. This biases the integral by the contribution of
                these points.
            detailed_timing: If True, the device is synchronized before and after every timed
                phase of a training step, such that the times of the sampling, integrand and
                optimization are exact on GPUs. This slows down the training slightly. Without
                it, the times are still exact on CPUs, and the total time is always exact.
            unweighting_status: If True, the training status contains the unweighting metrics of
                every online batch. They require a loop over the channels and are therefore not
                computed by default.
        """
        super().__init__()

        if grad_clip_threshold is not None and grad_clip_threshold < 0:
            raise ValueError("grad_clip_threshold must not be negative")
        if invalid_integrand not in ("raise", "zero"):
            raise ValueError(f"Unknown invalid_integrand mode {invalid_integrand}")
        if not isinstance(integrand, Integrand):
            integrand = Integrand(integrand, dims)
        self.integrand = integrand
        self.multichannel = integrand.channel_count is not None
        discrete_dims = integrand.discrete_dims
        input_dim = integrand.input_dim
        if integrand.channel_grouping is None or channel_grouping_mode == "none":
            self.integration_channel_count = integrand.channel_count
            self.group_channels = False
            self.group_channels_uniform = False
        elif channel_grouping_mode == "uniform":
            self.integration_channel_count = integrand.unique_channel_count()
            self.group_channels = True
            self.group_channels_uniform = True
        elif channel_grouping_mode == "learned":
            self.integration_channel_count = integrand.unique_channel_count()
            self.group_channels = True
            self.group_channels_uniform = False
            # The index of the channel within its group is sampled as the first discrete
            # dimension, which has to be provided by the integrand
            self.channel_group_dim = (
                0
                if integrand.discrete_dims_position == "first"
                else input_dim - len(discrete_dims)
            )
            max_group_size = max(
                len(group.channel_indices)
                for group in integrand.channel_grouping.groups
            )
            if len(discrete_dims) == 0 or discrete_dims[0] < max_group_size:
                raise ValueError(
                    "channel_grouping_mode='learned' requires that the first discrete "
                    "dimension of the integrand encodes the index of the channel within its "
                    f"group, with at least {max_group_size} options"
                )
        else:
            raise ValueError(f"Unknown channel grouping mode {channel_grouping_mode}")

        if self.group_channels:
            self.register_buffer(
                "channel_group_sizes",
                torch.tensor(
                    [
                        len(group.channel_indices)
                        for group in integrand.channel_grouping.groups
                    ]
                ),
            )
            self.register_buffer(
                "channel_group_remap",
                torch.zeros(
                    (len(self.channel_group_sizes), max(self.channel_group_sizes)),
                    dtype=torch.int64,
                ),
            )
            for group in integrand.channel_grouping.groups:
                for i, chan_index in enumerate(group.channel_indices):
                    self.channel_group_remap[group.group_index][i] = chan_index

        if flow is None:
            channel_remap_function = (
                None
                if self.group_channels and not self.group_channels_uniform
                else self.integrand.remap_channels
            )
            if len(discrete_dims) == 0:
                flow = Flow(
                    dims_in=input_dim,
                    channels=integrand.unique_channel_count(),
                    channel_remap_function=channel_remap_function,
                    **flow_kwargs,
                )
            elif len(discrete_dims) == input_dim:
                if discrete_model == "made":
                    flow = DiscreteMADE(
                        dims_in=discrete_dims,
                        channels=integrand.unique_channel_count(),
                        channel_remap_function=channel_remap_function,
                        prior_prob_function=integrand.discrete_prior_prob_function,
                        **discrete_flow_kwargs,
                    )
                elif discrete_model == "transformer":
                    flow = DiscreteTransformer(
                        dims_in=discrete_dims,
                        prior_prob_function=integrand.discrete_prior_prob_function,
                        **discrete_flow_kwargs,
                    )
                    if self.multichannel:
                        raise NotImplementedError(
                            "DiscreteTransformer only supported for "
                            "single-channel integration"
                        )
                else:
                    raise ValueError("discrete_model must be 'made' or 'transformer'")
            else:
                discrete_kwargs = dict(
                    prior_prob_function=integrand.discrete_prior_prob_function,
                    **discrete_flow_kwargs,
                )
                if self.multichannel:
                    discrete_kwargs["channel_remap_function"] = channel_remap_function
                flow = MixedFlow(
                    dims_in_continuous=input_dim - len(discrete_dims),
                    dims_in_discrete=discrete_dims,
                    discrete_dims_position=integrand.discrete_dims_position,
                    discrete_model=discrete_model,
                    channels=integrand.unique_channel_count(),
                    continuous_kwargs=dict(
                        channel_remap_function=channel_remap_function,
                        **flow_kwargs,
                    ),
                    discrete_kwargs=discrete_kwargs,
                )

        if cwnet is None and train_channel_weights and self.multichannel:
            cwnet_dim = integrand.remapped_dim
            if self.group_channels and not self.group_channels_uniform:
                if not integrand.has_remapped_dim:
                    # the index of the channel within its group is not an input
                    cwnet_dim -= 1
            cwnet = MLP(cwnet_dim, integrand.channel_count, **cwnet_kwargs)
        if cwnet is None:
            parameters = flow.parameters()
        else:
            parameters = itertools.chain(flow.parameters(), cwnet.parameters())
        if optimizer is None:
            self.optimizer = torch.optim.Adam(parameters, learning_rate)
        elif isinstance(optimizer, Optimizer):
            self.optimizer = optimizer
        else:
            self.optimizer = optimizer(parameters)
        if scheduler is None or isinstance(scheduler, LRScheduler):
            self.scheduler = scheduler
        else:
            self.scheduler = scheduler(self.optimizer)

        self.flow = flow
        self.cwnet = cwnet
        self.batch_size_offset = batch_size
        self.batch_size_per_channel = batch_size_per_channel
        self.batch_size = batch_size + batch_size_per_channel * (
            self.integration_channel_count or 1
        )
        self.uniform_channel_ratio = uniform_channel_ratio
        self.drop_zero_integrands = drop_zero_integrands
        self.rescale_dropped_zeros = rescale_dropped_zeros
        self.grad_clip_threshold = grad_clip_threshold or None
        self.invalid_integrand = invalid_integrand
        self.detailed_timing = detailed_timing
        self.unweighting_status = unweighting_status
        self._record: _StepRecord | None = None
        self._statistics = TrainingStatistics()
        self.batch_size_threshold = batch_size_threshold
        self.max_oversampling = max_oversampling
        # Exponential moving averages of the channel-wise number of generated samples and of
        # samples with non-zero integrand during training, used to estimate the cut efficiencies
        n_channels = self.integration_channel_count or 1
        self.register_buffer(
            "_generated_ema", torch.zeros(n_channels), persistent=False
        )
        self.register_buffer("_nonzero_ema", torch.zeros(n_channels), persistent=False)
        if loss is None:
            self.loss = stratified_variance if self.multichannel else kl_divergence
        else:
            self.loss = loss

        self.minimum_buffer_size = minimum_buffer_size
        self.buffer_unweighting_quantile = buffer_unweighting_quantile
        self.buffer_weight_limit = buffer_weight_limit
        self._cumulative_weights: torch.Tensor | None = None
        self._weight_moments: torch.Tensor | None = None
        if buffer_weight_limit is not None and self.multichannel:
            raise NotImplementedError(
                "buffer_weight_limit only supported for single-channel integration"
            )
        self.buffered_steps = buffered_steps
        self.max_stored_channel_weights = (
            None
            if max_stored_channel_weights is None
            or integrand.channel_count is None
            or max_stored_channel_weights >= integrand.channel_count
            else max_stored_channel_weights
        )
        if buffer_capacity > 0:
            channel_count = self.max_stored_channel_weights or integrand.channel_count
            buffer_fields = [
                (input_dim,),
                None if integrand.remapped_dim is None else (integrand.remapped_dim,),
                (),
                (),
                None if integrand.channel_count is None else (),
                None if not integrand.has_channel_weight_prior else (channel_count,),
                None if self.max_stored_channel_weights is None else (channel_count,),
                () if self.group_channels else None,
                None,
                None,
            ]
            buffer_dtypes = [
                None,
                None,
                None,
                None,
                torch.int64,
                None,
                torch.int64,
                torch.int64,
                None,
                None,
            ]
            self.buffer = ChannelBuffer(
                self.integration_channel_count or 1,
                buffer_capacity,
                buffer_fields,
                persistent=False,
                dtypes=buffer_dtypes,
            )
        else:
            self.buffer = None
        self.channel_dropping_threshold = channel_dropping_threshold
        self.channel_dropping_interval = channel_dropping_interval
        self.freeze_cwnet_iteration = freeze_cwnet_iteration
        hist_shape = (self.integration_channel_count or 1,)
        self.integration_history = Buffer(
            integration_history_length,
            [hist_shape, hist_shape, hist_shape],
            dtypes=[None, None, torch.int64],
        )
        self.step = 0
        self.step_type_count = 0
        if self.multichannel:
            self.register_buffer(
                "active_channels_mask",
                torch.ones((self.integration_channel_count,), dtype=torch.bool),
            )
        # Dummy to determine device and dtype
        self.register_buffer("dummy", torch.zeros((1,)))

        if device is not None:
            self.to(device)
        if dtype is not None:
            self.to(dtype)

    def _active_channels_mask_ungrouped(self) -> torch.Tensor:
        """
        Returns the mask of active channels for the individual channels of the integrand, i.e.
        expanded from channel groups to channels if channels are grouped.

        Returns:
            boolean tensor with shape (channel_count, )
        """
        if not self.group_channels:
            return self.active_channels_mask
        return self.active_channels_mask[
            self.integrand.remap_channels(
                torch.arange(self.integrand.channel_count, device=self.dummy.device)
            )
        ]

    def _get_alphas(self, samples: SampleBatch) -> torch.Tensor:
        """
        Runs the channel weight network and returns the normalized channel weights, taking prior
        channel weights and dropped channels into account.

        Args:
            samples: batch of samples
        Returns:
            channel weights, shape (n, channels)
        """
        if self.cwnet is None:
            if samples.alphas_prior is None:
                return samples.x.new_full(
                    (samples.x.shape[0], self.integrand.channel_count),
                    1 / self.integrand.channel_count,
                )
            return self._restore_prior(samples)

        if samples.alphas_prior is None:
            alpha_prior = samples.x.new_ones(
                (samples.x.shape[0], self.integrand.channel_count)
            )
        else:
            alpha_prior = self._restore_prior(samples)

        alpha = alpha_prior * self._active_channels_mask_ungrouped()
        mask = samples.func_vals != 0
        y = self._cwnet_input(samples)
        alpha[mask] *= self.cwnet(y[mask]).exp()
        # At points where all channel weights vanish, the integrand is zero (this is checked
        # when the integrand is called), so the channel weights can be set to zero there.
        alpha_sum = alpha.sum(dim=1, keepdim=True)
        return alpha / torch.where(alpha_sum > 0, alpha_sum, torch.ones_like(alpha_sum))

    def _check_integrand_output(
        self,
        x: torch.Tensor,
        func_vals: torch.Tensor,
        alphas_prior: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Checks the values returned by the integrand for values that cannot be integrated:
        non-finite integrand values, negative or non-finite prior channel weights, and prior
        channel weights that are all zero at points with non-zero integrand. With
        ``invalid_integrand="raise"``, an exception is raised, because these points cannot be
        recovered from by sampling further and ignoring them would bias the result. With
        ``invalid_integrand="zero"``, the integrand and the prior channel weights are set to zero
        at these points, and they are counted.

        Args:
            x: sampled points, shape (n, input_dim)
            func_vals: integrand values, shape (n, )
            alphas_prior: prior channel weights, shape (n, channels), or None
        Returns:
            tuple of the integrand values and prior channel weights, with invalid points set to
            zero if ``invalid_integrand="zero"``
        """
        n = len(func_vals)
        non_finite = ~torch.isfinite(func_vals)
        if alphas_prior is None:
            invalid_alphas = None
            all_zero = None
        else:
            invalid_alphas = (~torch.isfinite(alphas_prior) | (alphas_prior < 0)).any(
                dim=1
            )
            all_zero = (alphas_prior.sum(dim=1) == 0) & (func_vals != 0)

        if self.invalid_integrand == "zero":
            invalid = non_finite
            if alphas_prior is not None:
                invalid = invalid | invalid_alphas | all_zero
                alphas_prior = torch.where(invalid_alphas[:, None], 0.0, alphas_prior)
            invalid_count = int(invalid.sum().item())
            self._statistics.invalid_samples += invalid_count
            if self._record is not None:
                self._record.invalid_count += invalid_count
            return torch.where(invalid, 0.0, func_vals), alphas_prior

        if non_finite.any():
            raise ValueError(
                f"The integrand returned {non_finite.sum().item()} non-finite values (nan or "
                f"inf) for {n} points, for example at x = {x[non_finite][0].tolist()}. A "
                "non-finite value cannot be integrated, so MadNIS stops here. This usually "
                "means that the integrand or the phase-space mapping is not defined at some "
                "points, for example at a threshold or for a zero or negative width. Use "
                'invalid_integrand="zero" to set these values to zero instead.'
            )
        if alphas_prior is None:
            return func_vals, alphas_prior
        if invalid_alphas.any():
            raise ValueError(
                f"The integrand returned negative or non-finite prior channel weights for "
                f"{invalid_alphas.sum().item()} of {n} points, for example "
                f"{alphas_prior[invalid_alphas][0].tolist()} at x = "
                f"{x[invalid_alphas][0].tolist()}. Prior channel weights have to be "
                "non-negative and finite."
            )
        if all_zero.any():
            raise ValueError(
                f"The prior channel weights are all zero for {all_zero.sum().item()} of {n} "
                f"points with non-zero integrand, for example at x = "
                f"{x[all_zero][0].tolist()}. At least one channel needs a positive prior "
                "weight wherever the integrand is non-zero."
            )
        return func_vals, alphas_prior

    @contextmanager
    def _timed(self, phase: str) -> Iterator[None]:
        """
        Adds the wall time of the enclosed code to the given phase of the current training
        step. Does nothing outside of training steps.

        Args:
            phase: name of the field of ``StepTiming``
        """
        record = self._record
        if record is None:
            yield
            return
        if self.detailed_timing:
            synchronize(self.dummy.device)
        start = time.perf_counter()
        try:
            yield
        finally:
            if self.detailed_timing:
                synchronize(self.dummy.device)
            setattr(
                record.timing,
                phase,
                getattr(record.timing, phase) + time.perf_counter() - start,
            )

    def _trained_parameters(self) -> list[torch.Tensor]:
        """
        Returns:
            parameters of the optimizer that are trained and have gradients
        """
        return [
            param
            for group in self.optimizer.param_groups
            for param in group["params"]
            if param.requires_grad and param.grad is not None
        ]

    def _cwnet_input(self, samples: SampleBatch) -> torch.Tensor:
        """
        Returns the input of the channel weight network. This is the remapped point y if the
        integrand provides it, and otherwise the sampled point x. For learned channel grouping,
        the index of the channel within its group is removed from x, because it labels the
        channel and is not a coordinate of the integration space. Otherwise, the channel weights
        would not be normalized at a fixed point of the integration space, and the integral
        would be biased.

        Args:
            samples: batch of samples
        Returns:
            input of the channel weight network, shape (n, cwnet input dimension)
        """
        if samples.y is not None:
            return samples.y
        if self.group_channels and not self.group_channels_uniform:
            keep = torch.arange(samples.x.shape[1], device=samples.x.device)
            return samples.x[:, keep != self.channel_group_dim]
        return samples.x

    def _learned_group_channels(
        self, x: torch.Tensor, groups: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Determines the channel indices for learned channel grouping, where the index of the
        channel within its group is sampled as a discrete dimension. If a group is smaller than
        the number of options of that dimension, the larger indices do not correspond to a
        channel. These samples are mapped onto the last channel of the group and have to be
        assigned zero weight.

        Args:
            x: sampled points, shape (n, input_dim)
            groups: channel group indices, shape (n, )
        Returns:
            A tuple containing

              - channel indices, shape (n, )
              - mask of the samples with a valid index within the group, shape (n, )
        """
        chan_in_group = x[:, self.channel_group_dim].long()
        group_sizes = self.channel_group_sizes[groups]
        valid = chan_in_group < group_sizes
        chan_in_group = torch.minimum(chan_in_group, group_sizes - 1)
        return self.channel_group_remap[groups, chan_in_group], valid

    def _compute_integral(
        self, samples: SampleBatch
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes normalized integrand and channel-wise means, variances and counts

        Args:
            samples: batch of samples
        Returns:
            A tuple containing

              - normalized integrand, shape (n, )
              - channel-wise means of the integral, shape (channels, )
              - channel-wise variances of the integral, shape (channels, )
              - channel-wise number of samples, shape (channels, )
        """
        if self.multichannel:
            alphas = torch.gather(
                self._get_alphas(samples), index=samples.channels[:, None], dim=1
            )[:, 0]
            f_true = alphas * samples.func_vals
            n_channels = self.integration_channel_count
        else:
            f_true = samples.func_vals
            n_channels = 1
        channels = self._batch_channels(samples)
        f_div_q = f_true.detach() / samples.q_sample
        counts = torch.bincount(channels, minlength=n_channels)
        zero_counts = samples.zero_counts
        if zero_counts is not None:
            total_counts = counts + zero_counts
            if self.rescale_dropped_zeros:
                # undo the rescaling of q_sample to recover the plain importance weights
                f_div_q = (
                    f_div_q
                    * (total_counts / counts.clip(min=1)).to(f_div_q.dtype)[channels]
                )
            counts = total_counts
        record = self._record
        if record is not None and record.collect_weights:
            record.weights = f_div_q
            record.weight_channels = channels
            record.zero_counts = zero_counts
            record.collect_weights = False
        means = torch.bincount(
            channels, weights=f_div_q, minlength=n_channels
        ) / counts.clip(min=1)
        squared_deviations = torch.bincount(
            channels, weights=(f_div_q - means[channels]).square(), minlength=n_channels
        )
        if zero_counts is not None:
            # every dropped sample has weight zero and contributes mean^2
            squared_deviations = squared_deviations + zero_counts * means.square()
        variances = squared_deviations / counts
        return f_true, means, variances, counts

    def _optimization_step(
        self,
        samples: SampleBatch,
    ) -> tuple[float, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Perform one optimization step of the networks for the given samples

        Args:
            samples: batch of samples
        Returns:
            A tuple containing

              - value of the loss
              - channel-wise means of the integral, shape (channels, )
              - channel-wise variances of the integral, shape (channels, )
              - channel-wise number of samples, shape (channels, )
        """
        with self._timed("optimization"):
            return self._optimization_step_untimed(samples)

    def _optimization_step_untimed(
        self,
        samples: SampleBatch,
    ) -> tuple[float, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Implementation of ``_optimization_step`` without timing"""
        self.optimizer.zero_grad()
        # TODO: depending on the loss function and for drop_zero_weights=False, we can encounter
        # zero-weight events here and it might be sufficient to evaluate the flow for events with
        # func_val != 0. That might however give wrong results for other loss functions
        q_test = self.flow.prob(
            samples.x,
            channel=(
                samples.integration_channels
                if self.group_channels and not self.group_channels_uniform
                else samples.channels
            ),
        )
        f_true, means, variances, counts = self._compute_integral(samples)
        loss = self.loss(
            f_true,
            q_test,
            q_sample=samples.q_sample,
            channels=(
                samples.channels
                if samples.integration_channels is None
                else samples.integration_channels
            ),
        )
        if loss.isnan().item():
            warnings.warn("nan batch: skipping optimization")
            if self._record is not None:
                self._record.skipped = True
        else:
            loss.backward()
            if self.grad_clip_threshold is not None:
                self._clip_gradients()
            elif self._record is not None:
                grads = [param.grad for param in self._trained_parameters()]
                self._record.grad_norm = (
                    torch.linalg.vector_norm(
                        torch.stack([torch.linalg.vector_norm(grad) for grad in grads])
                    ).item()
                    if len(grads) > 0
                    else 0.0
                )
            self.optimizer.step()
        return loss.item(), means, variances, counts

    def _clip_gradients(self) -> torch.Tensor:
        """
        Rescales the gradients of all parameters of the optimizer, such that their global norm
        does not exceed ``grad_clip_threshold * sqrt(n)``, where n is the number of parameters
        with gradients. Frozen parameters, for example the channel weight network after
        ``freeze_cwnet_iteration``, do not count.

        Returns:
            global norm of the gradients before clipping
        """
        params = self._trained_parameters()
        param_count = sum(param.numel() for param in params)
        max_norm = self.grad_clip_threshold * math.sqrt(param_count)
        norm = nn.utils.clip_grad_norm_(params, max_norm)
        if self._record is not None:
            self._record.grad_norm = norm.item()
            self._record.grad_clipped = self._record.grad_norm > max_norm
        return norm

    def _restore_prior(self, samples: SampleBatch) -> torch.Tensor:
        """
        Restores the full prior channel weights if only the largest channel weights and their
        indices were saved.

        Args:
            samples: batch of samples
        Returns:
            Tensor of prior channel weights with shape (n, channels)
        """
        if samples.alpha_channel_indices is None:
            return samples.alphas_prior

        alphas_prior_reduced = samples.alphas_prior
        epsilon = torch.finfo(alphas_prior_reduced.dtype).eps

        # strategy 1: distribute difference to 1 evenly among non-stored channels
        # n_rest = self.integrand.channel_count - self.max_stored_channel_weights
        # alphas_prior = torch.clamp(
        #    (1 - alphas_prior_reduced.sum(dim=1, keepdims=True)) / n_rest,
        #    min=epsilon,
        # ).repeat(1, self.integrand.channel_count)
        # alphas_prior.scatter_(1, samples.alpha_channel_indices, alphas_prior_reduced)
        # return alphas_prior

        # strategy 2: set non-stored channel alphas to epsilon, normalize again
        alphas_prior = alphas_prior_reduced.new_full(
            (alphas_prior_reduced.shape[0], self.integrand.channel_count), epsilon
        )
        alphas_prior.scatter_(1, samples.alpha_channel_indices, alphas_prior_reduced)
        return alphas_prior / alphas_prior.sum(dim=1, keepdims=True)

    def _get_channel_contributions(
        self,
        expect_full_history: bool,
        channel_weight_mode: Literal["variance", "mean"],
    ) -> torch.Tensor:
        """
        Uses the list of saved variances or means to compute the contribution of each channel for
        stratified sampling.

        Args:
            expect_full_history: If True, the integration history has to be full, otherwise uniform
                weights are returned.
            channel_weight_mode: specifies whether the channels are weighted by their mean or
                variance. Note that weighting by mean can lead to problems for non-positive functions
        Returns:
            weights for sampling the channels with shape (channels,)
        """
        min_len = self.integration_history.capacity if expect_full_history else 1
        if self.integration_history.size < min_len:
            return torch.ones(
                self.integration_channel_count,
                device=self.dummy.device,
                dtype=self.dummy.dtype,
            )
        mean_hist, var_hist, count_hist = self.integration_history
        contrib_hist = mean_hist.abs() if channel_weight_mode == "mean" else var_hist
        count_hist = torch.where(
            contrib_hist.isnan(), np.nan, count_hist.to(contrib_hist.dtype)
        )
        hist_weights = count_hist / count_hist.nansum(dim=0)
        return torch.nansum(hist_weights * contrib_hist, dim=0).sqrt()

    def _disable_unused_channels(self) -> int:
        """
        Determines channels with a total relative contribution below
        ``channel_dropping_threshold``, disables them and removes them from the buffer.

        Returns:
            Number of channels that were disabled
        """
        if (
            not self.multichannel
            or self.channel_dropping_threshold == 0.0
            or (self.step + 1) % self.channel_dropping_interval != 0
        ):
            return 0

        mean_hist, _, count_hist = self.integration_history
        count_hist = count_hist.to(mean_hist.dtype)
        mean_hist = torch.nan_to_num(mean_hist)
        hist_weights = count_hist / count_hist.sum(dim=0)
        channel_integrals = torch.nansum(hist_weights * mean_hist, dim=0)
        channel_rel_integrals = channel_integrals / channel_integrals.sum()
        cri_sort, cri_argsort = torch.sort(channel_rel_integrals)
        n_irrelevant = torch.count_nonzero(
            cri_sort.cumsum(dim=0) < self.channel_dropping_threshold
        )
        n_disabled = torch.count_nonzero(
            self.active_channels_mask[cri_argsort[:n_irrelevant]]
        )
        self.active_channels_mask[cri_argsort[:n_irrelevant]] = False
        self.integrand.update_active_channels_mask(
            self._active_channels_mask_ungrouped()
        )
        self.batch_size = (
            self.batch_size_offset
            + torch.count_nonzero(self.active_channels_mask).item()
            * self.batch_size_per_channel
        )
        if self.buffer is not None:
            self.buffer.clear(~self.active_channels_mask)
        return n_disabled

    def _store_samples(self, samples: SampleBatch):
        """
        Stores the generated samples and probabilites for reuse during buffered training. If
        ``max_stored_channel_weights`` is set, the largest channel weights are determined and only
        those and their weights are stored.

        Args:
            samples: Object containing a batch of samples
        """
        if self.buffer is None:
            return

        if self.buffer_unweighting_quantile is not None:
            samples = self._unweight_for_buffer(samples)
            if samples.x.shape[0] == 0:
                return
        if self.buffer_weight_limit is not None:
            samples = self._limit_buffer_weights(samples)
        if self._record is not None:
            self._record.buffer_stored = samples.x.shape[0]

        if (
            self.max_stored_channel_weights is not None
            and self.integrand.has_channel_weight_prior
        ):
            # ensure that the alpha for the channel that the sample was generated with
            # is always stored
            alphas_prior_mod = torch.scatter(
                samples.alphas_prior,
                dim=1,
                index=samples.channels[:, None],
                src=torch.tensor(
                    [[2.0]], device=self.dummy.device, dtype=self.dummy.dtype
                ).expand(*samples.alphas_prior.shape),
            )
            largest_alphas, alpha_indices = torch.sort(
                alphas_prior_mod, descending=True, dim=1
            )
            largest_alphas[:, 0] = torch.gather(
                samples.alphas_prior, dim=1, index=samples.channels[:, None]
            )[:, 0]
            samples.alphas_prior = largest_alphas[
                :, : self.max_stored_channel_weights
            ].clone()
            samples.alpha_channel_indices = alpha_indices[
                :, : self.max_stored_channel_weights
            ].clone()

        self.buffer.store(self._batch_channels(samples), *samples)

    def _get_channels(
        self,
        n: int,
        channel_weights: torch.Tensor,
        uniform_channel_ratio: float,
    ) -> torch.Tensor:
        """
        Determines the number of samples per channel in two steps:
        1. Split up n * uniform_channel_ratio equally among all the channels
        2. Sample the rest of the events from the distribution given by channel_weights
           after correcting for the uniformly distributed samples
        This allows stratified sampling by variance weighting while ensuring stable training
        because there are events in every channel.
        Args:
            n: Number of samples as scalar integer tensor
            channel_weights: Weights of the channels (not normalized) with shape (channels,)
            uniform_channel_ratio: Number between 0.0 and 1.0 to determine the ratio of samples
                that will be distributed uniformly first
        Returns:
            Tensor with number of samples per channel, shape (channels,)
        """
        assert channel_weights.shape == (self.integration_channel_count,)
        n_active_channels = torch.count_nonzero(self.active_channels_mask).item()
        uniform_per_channel = int(
            np.ceil(n * uniform_channel_ratio / n_active_channels)
        )
        n_per_channel = torch.full(
            (self.integration_channel_count,),
            uniform_per_channel,
            device=self.dummy.device,
        )
        n_per_channel[~self.active_channels_mask] = 0

        n_weighted = max(n - n_per_channel.sum(), 0)
        if n_weighted > 0:
            normed_weights = (
                channel_weights / channel_weights[self.active_channels_mask].sum()
            )
            normed_weights[~self.active_channels_mask] = 0.0
            probs = torch.clamp(
                normed_weights - uniform_channel_ratio / n_active_channels, min=0
            )
            n_per_channel += torch.ceil(probs * n_weighted / probs.sum()).int()

        # Remove the excess samples from rounding up by going through the non-empty channels in
        # a round-robin fashion. Every iteration of the loop removes one sample from each of the
        # first channels, so it runs only a few times.
        excess = int(n_per_channel.sum().item()) - int(n)
        while excess > 0:
            non_empty = n_per_channel > 0
            remove = non_empty & (torch.cumsum(non_empty, dim=0) <= excess)
            n_per_channel -= remove.long()
            excess -= int(remove.sum().item())
        return n_per_channel

    def _unweight_for_buffer(self, samples: SampleBatch) -> SampleBatch:
        """
        Partially unweights a batch of samples before it is stored in the buffer, following the
        ``BufferUnweighter`` of MadGraph7. In every channel, the maximum weight is chosen as the
        ``buffer_unweighting_quantile`` quantile of the absolute non-zero weights. Samples are
        accepted with probability ``min(1, |w| / w_max)``. The sampling probability of the
        accepted samples is multiplied by the acceptance probability and the channel-wise ratio
        of total to accepted samples. The weights computed from the accepted samples are then
        unbiased and approximately constant below the maximum weight.

        Args:
            samples: batch of samples
        Returns:
            accepted samples with rescaled sampling probabilities
        """
        with torch.no_grad():
            if self.multichannel:
                alphas = torch.gather(
                    self._get_alphas(samples), index=samples.channels[:, None], dim=1
                )[:, 0]
                abs_weights = (alphas * samples.func_vals).abs() / samples.q_sample
            else:
                abs_weights = samples.func_vals.abs() / samples.q_sample
            channels = self._batch_channels(samples)
            n_channels = self.integration_channel_count or 1

            # the quantile is computed from the non-zero weights only, such that it does not
            # depend on the fraction of zero-integrand samples in the batch
            nonzero = abs_weights > 0
            max_weights = torch.zeros(
                n_channels, device=abs_weights.device, dtype=abs_weights.dtype
            )
            for channel in torch.unique(channels[nonzero]).tolist():
                max_weights[channel] = torch.quantile(
                    abs_weights[nonzero & (channels == channel)],
                    self.buffer_unweighting_quantile,
                )
            sample_max_weights = max_weights[channels]
            accept_prob = torch.where(
                nonzero,
                abs_weights
                / sample_max_weights.clip(min=torch.finfo(abs_weights.dtype).tiny),
                torch.zeros_like(abs_weights),
            ).clip(max=1.0)
            accepted = torch.rand_like(accept_prob) < accept_prob

            total_counts = torch.bincount(channels, minlength=n_channels)
            accepted_counts = torch.bincount(channels[accepted], minlength=n_channels)
            norm = (total_counts / accepted_counts.clip(min=1)).to(abs_weights.dtype)
            q_rescaled = samples.q_sample * accept_prob * norm[channels]

        unweighted = samples.map(lambda t: t[accepted])
        unweighted.q_sample = q_rescaled[accepted]
        return unweighted

    def _limit_buffer_weights(self, samples: SampleBatch) -> SampleBatch:
        """
        Changes the sampling probabilities of a batch before it is stored in the buffer, such that
        the weights computed from them are limited to ``buffer_weight_limit`` times their mean and
        add up to the effective number of events on average.

        Args:
            samples: batch of samples
        Returns:
            batch with new sampling probabilities
        """
        func_vals = samples.func_vals.abs()
        weights = (func_vals / samples.q_sample).double()
        # The moments are averaged over the last batches. With the ones of a single batch, rare
        # samples with a large weight would reduce the weight of their own batch.
        moments = torch.stack((weights.mean(), weights.square().mean()))
        if self._weight_moments is None:
            self._weight_moments = moments
        else:
            self._weight_moments = 0.8 * self._weight_moments + 0.2 * moments
        mean, square = self._weight_moments
        if mean == 0:
            return samples
        weights = weights.clip(max=self.buffer_weight_limit * mean) * mean / square
        limited = samples.map(lambda t: t)
        limited.q_sample = torch.where(
            weights > 0, func_vals / weights.clip(min=1e-300), samples.q_sample
        ).to(samples.q_sample.dtype)
        self._cumulative_weights = None
        return limited

    def _sample_weighted_buffer(self) -> SampleBatch:
        """
        Draws a batch from the buffer with probabilities proportional to the weights, and sets the
        sampling probabilities such that all samples have the same weight.

        Returns:
            batch of unweighted samples
        """
        size = self.buffer.size
        fields = [
            None if field is None else field[0, :size]
            for field in self.buffer._buffer_fields()
        ]
        if self._cumulative_weights is None:
            samples = SampleBatch(*fields)
            weights = (samples.func_vals.abs() / samples.q_sample).double()
            self._cumulative_weights = torch.cumsum(weights, dim=0)
        total = self._cumulative_weights[-1]
        random = torch.rand((min(self.batch_size, size),), device=total.device) * total
        indices = torch.searchsorted(self._cumulative_weights, random).clip(
            max=size - 1
        )
        batch = SampleBatch(*(None if f is None else f[indices] for f in fields))
        batch.q_sample = batch.func_vals.abs()
        return batch

    def _refresh(self, samples: SampleBatch) -> SampleBatch:
        """
        Replaces auxiliary variables of buffered samples by new random numbers, for flows that
        have them. The integrand does not depend on them, so the weights stay correct.
        """
        if hasattr(self.flow, "refresh"):
            samples.x = self.flow.refresh(samples.x)
        return samples

    def _batch_channels(self, samples: SampleBatch) -> torch.Tensor:
        """
        Returns the integration channel index of every sample, or zeros in the single-channel
        case.

        Args:
            samples: batch of samples
        Returns:
            channel indices, shape (n, )
        """
        if samples.integration_channels is not None:
            return samples.integration_channels
        if samples.channels is not None:
            return samples.channels
        return torch.zeros_like(samples.q_sample, dtype=torch.int64)

    def _rescale_dropped(self, samples: SampleBatch) -> SampleBatch:
        """
        Multiplies the sampling probabilities of a batch without zero-integrand samples by the
        channel-wise ratio of generated to kept samples, if ``rescale_dropped_zeros`` is True.
        This corresponds to ``drop_cuts_and_rescale`` in MadGraph7. The kept samples are then
        distributed according to the rescaled probabilities, normalized to the region with
        non-zero integrand, and all Monte Carlo estimates computed from them are unbiased.

        Args:
            samples: batch of samples with non-zero integrand and zero_counts set
        Returns:
            batch with rescaled sampling probabilities
        """
        if not self.rescale_dropped_zeros or samples.zero_counts is None:
            return samples
        channels = self._batch_channels(samples)
        kept_counts = torch.bincount(channels, minlength=len(samples.zero_counts))
        factor = (kept_counts + samples.zero_counts) / kept_counts.clip(min=1)
        samples.q_sample = (
            samples.q_sample * factor.to(samples.q_sample.dtype)[channels]
        )
        return samples

    def _sample_batch(
        self, counts: torch.Tensor, evaluate_integrand: bool = True
    ) -> SampleBatch:
        """
        Draws samples from the flow and evaluates the integrand for a given number of samples in
        every channel.

        Args:
            counts: number of samples for every integration channel, shape (channels, )
            evaluate_integrand: If False, the integrand is not evaluated and weight, y and
                alphas_prior are set to dummy values.
        Returns:
            Object containing a batch of samples, ordered by channel
        """
        n = int(counts.sum().item())
        batch_channels = (
            torch.repeat_interleave(
                torch.arange(len(counts), device=self.dummy.device), counts
            )
            if self.multichannel
            else None
        )
        integration_channels = None
        weight_factor = None
        if self.integrand.function_includes_sampling:
            integration_channels = batch_channels
            with self._timed("integrand"):
                x, prob, weight, y, alphas_prior, channels = self.integrand.function(
                    batch_channels
                )
            self._statistics.integrand_calls += n
            weight, alphas_prior = self._check_integrand_output(x, weight, alphas_prior)
        else:
            if self.group_channels and self.group_channels_uniform:
                group_sizes = self.channel_group_sizes[batch_channels]
                chan_in_group = (
                    torch.rand((n,), device=self.dummy.device, dtype=self.dummy.dtype)
                    * group_sizes
                ).long()
                weight_factor = group_sizes
                integration_channels = batch_channels
                channels = self.channel_group_remap[batch_channels, chan_in_group]
            else:
                channels = batch_channels

            with torch.no_grad(), self._timed("sampling"):
                x, prob = self.flow.sample(
                    n,
                    channel=channels,
                    return_prob=True,
                    device=self.dummy.device,
                    dtype=self.dummy.dtype,
                )
            valid_channels = None
            if self.group_channels and not self.group_channels_uniform:
                integration_channels = batch_channels
                channels, valid_channels = self._learned_group_channels(
                    x, batch_channels
                )
            if evaluate_integrand:
                with self._timed("integrand"):
                    weight, y, alphas_prior = self.integrand(x, channels)
                self._statistics.integrand_calls += n
                weight, alphas_prior = self._check_integrand_output(
                    x, weight, alphas_prior
                )
                if valid_channels is not None:
                    weight = torch.where(
                        valid_channels, weight, torch.zeros_like(weight)
                    )
            else:
                weight = torch.zeros((x.shape[0]), device=x.device, dtype=x.dtype)
                y = None
                alphas_prior = None

        if weight_factor is not None:
            weight *= weight_factor
        return SampleBatch(
            x,
            y,
            prob,
            weight,
            channels,
            alphas_prior,
            integration_channels=integration_channels,
        )

    def _oversampled_counts(self, target_counts: torch.Tensor) -> torch.Tensor:
        """
        Determines the number of samples drawn in every channel during the training. In channels
        where the fraction of samples with non-zero integrand is below ``batch_size_threshold``,
        the number of samples is increased such that on average ``batch_size_threshold`` times
        the requested number of samples have a non-zero integrand, but at most by a factor
        ``max_oversampling``. The fraction is estimated from the previous training steps, so the
        number of samples does not depend on the samples of the current step. Otherwise, the
        channel-wise means would be biased. Without previous steps, the fraction is assumed to
        be one.

        Args:
            target_counts: requested number of samples per channel, shape (channels, )
        Returns:
            number of samples to draw per channel, shape (channels, )
        """
        efficiency = torch.where(
            self._generated_ema > 0,
            self._nonzero_ema / self._generated_ema.clip(min=1e-30),
            torch.ones_like(self._generated_ema),
        )
        factor = (self.batch_size_threshold / efficiency).clip(
            min=1.0, max=self.max_oversampling
        )
        return torch.ceil(target_counts * factor).long()

    def _update_efficiencies(self, channels: torch.Tensor, nonzero: torch.Tensor):
        """
        Updates the estimated fractions of samples with non-zero integrand in every channel.

        Args:
            channels: integration channel of every sample, shape (n, )
            nonzero: mask of the samples with non-zero integrand, shape (n, )
        """
        n_channels = len(self._generated_ema)
        dtype = self._generated_ema.dtype
        generated = torch.bincount(channels, minlength=n_channels).to(dtype)
        nonzero_counts = torch.bincount(channels[nonzero], minlength=n_channels).to(
            dtype
        )
        # only channels that were sampled in this step are updated
        decay = torch.where(generated > 0, EFFICIENCY_DECAY, 1.0).to(dtype)
        self._generated_ema.mul_(decay).add_(generated)
        self._nonzero_ema.mul_(decay).add_(nonzero_counts)

    def _get_samples(
        self,
        n: int,
        uniform_channel_ratio: float = 0.0,
        train: bool = False,
        channel_weight_mode: Literal["variance", "mean"] = "variance",
        channel: int | None = None,
        evaluate_integrand: bool = True,
    ) -> SampleBatch:
        """
        Draws samples from the flow and evaluates the integrand. In training mode, more samples
        are drawn in channels with a low fraction of non-zero integrand values, see
        ``_oversampled_counts``.

        Args:
            n: number of samples
            uniform_channel_ratio: Number between 0.0 and 1.0 to determine the ratio of samples
                that will be distributed uniformly first
            train: If True, the function is used in training mode, i.e. samples where the integrand
                is zero will be removed if drop_zero_integrands is True
            channel_weight_mode: specifies whether the channels are weighted by their mean or
                variance. Note that weighting by mean can lead to problems for non-positive functions
            channel: if different from None, samples are only generated for this channel
            evaluate_integrand: If False, the integrand is not evaluated and weight, y and
                alphas_prior are set to dummy values. This can be used when the integrand is
                expensive and one only needs the flow probabilities. Ignored if the integrand
                has ``function_includes_sampling=True``.
        Returns:
            Object containing a batch of samples
        """
        n_channels = self.integration_channel_count or 1
        if channel is not None:
            target_counts = torch.zeros(
                (n_channels,), dtype=torch.int64, device=self.dummy.device
            )
            target_counts[channel] = n
        elif self.multichannel:
            target_counts = self._get_channels(
                n,
                self._get_channel_contributions(train, channel_weight_mode),
                uniform_channel_ratio,
            )
        else:
            target_counts = torch.full((1,), n, device=self.dummy.device)

        if train and evaluate_integrand:
            target_counts = self._oversampled_counts(target_counts)
        samples = self._sample_batch(target_counts, evaluate_integrand)
        if not train or not evaluate_integrand:
            return samples

        channels = self._batch_channels(samples)
        nonzero = samples.func_vals != 0
        self._update_efficiencies(channels, nonzero)
        if self._record is not None:
            n_channels = self.integration_channel_count or 1
            self._record.sample_counts = torch.bincount(channels, minlength=n_channels)
            self._record.nonzero_counts = torch.bincount(
                channels[nonzero], minlength=n_channels
            )
        if self.drop_zero_integrands:
            zero_counts = torch.bincount(
                channels[~nonzero], minlength=self.integration_channel_count or 1
            )
            samples = samples.map(lambda t: t[nonzero])
            samples.zero_counts = zero_counts
            samples = self._rescale_dropped(samples)
        return samples

    def _buffered_counts(self) -> torch.Tensor:
        """
        Determines the number of samples per channel for a buffered training step. The batch is
        split up between the channels like in online training. If a channel does not contain
        enough buffered samples, the missing samples are taken from the other channels,
        proportional to their number of requested samples.

        Returns:
            number of samples per channel, shape (channels, )
        """
        if self.multichannel:
            requested = self._get_channels(
                self.batch_size,
                self._get_channel_contributions(True, "variance"),
                self.uniform_channel_ratio,
            )
        else:
            requested = torch.full((1,), self.batch_size, device=self.dummy.device)
        sizes = self.buffer.sizes
        counts = torch.minimum(requested, sizes)
        missing = min(self.batch_size, int(sizes.sum().item())) - int(
            counts.sum().item()
        )
        # Every iteration adds at least one sample, and usually the first one is sufficient.
        while missing > 0:
            spare = sizes - counts
            weights = torch.where(spare > 0, requested.clip(min=1), 0).to(
                self.dummy.dtype
            )
            extra = torch.minimum(
                spare, torch.ceil(missing * weights / weights.sum()).long()
            )
            # remove the excess from rounding up, starting with the last channels
            extra = torch.minimum(
                extra, (missing - (torch.cumsum(extra, dim=0) - extra)).clip(min=0)
            )
            counts += extra
            missing -= int(extra.sum().item())
        return counts

    def train_step(self) -> TrainingStatus:
        """
        Performs a single training step

        Returns:
            Training status
        """
        self._record = _StepRecord()
        if self.detailed_timing:
            synchronize(self.dummy.device)
        start = time.perf_counter()
        try:
            status, online_metrics = self._train_step()
            if self.detailed_timing:
                synchronize(self.dummy.device)
        finally:
            record = self._record
            self._record = None
        record.timing.total = time.perf_counter() - start
        self._complete_status(status, record, online_metrics)

        statistics = self._statistics
        if status.buffered:
            statistics.buffered_steps += 1
        else:
            statistics.online_steps += 1
        if status.skipped:
            statistics.skipped_steps += 1
        statistics.training_samples += status.sample_count
        statistics.nonzero_samples += status.nonzero_count
        statistics.timing.add(status.timing)
        return status

    def _train_step(
        self,
    ) -> tuple[TrainingStatus, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
        """
        Implementation of ``train_step``

        Returns:
            Training status with the basic information, and the channel-wise means, variances
            and counts of the online batch, or None for buffered steps
        """
        if self.step == self.freeze_cwnet_iteration and self.cwnet is not None:
            for param in self.cwnet.parameters():
                param.requires_grad = False

        if self.step_type_count == 0:
            buffered = False
            samples = self._get_samples(
                self.batch_size, self.uniform_channel_ratio, train=True
            )
            self._record.collect_weights = True
            if self.buffer_weight_limit is None:
                loss, means, variances, counts = self._optimization_step(samples)
                self._store_samples(samples)
            else:
                # all steps use unweighted batches, the new samples only enter the buffer
                self._store_samples(samples)
                _, means, variances, counts = self._compute_integral(samples)
                batch = self._refresh(self._sample_weighted_buffer())
                loss, _, _, _ = self._optimization_step(batch)
            self.integration_history.store(means[None], variances[None], counts[None])
            online_metrics = (means, variances, counts)

            if self.buffered_steps != 0 and self.buffer.size > self.minimum_buffer_size:
                self.step_type_count += 1
        else:
            buffered = True
            if self.buffer_weight_limit is None:
                samples = SampleBatch(*self.buffer.sample(self._buffered_counts()))
            else:
                samples = self._sample_weighted_buffer()
            samples = self._refresh(samples)
            loss, _, _, _ = self._optimization_step(samples)
            online_metrics = None
            self.step_type_count = (self.step_type_count + 1) % (
                self.buffered_steps + 1
            )

        dropped_channels = self._disable_unused_channels()
        status = TrainingStatus(
            step=self.step,
            loss=loss,
            buffered=buffered,
            learning_rate=(
                None if self.scheduler is None else self.scheduler.get_last_lr()[0]
            ),
            dropped_channels=dropped_channels,
        )

        if self.scheduler is not None:
            self.scheduler.step()
        self.step += 1
        return status, online_metrics

    def _complete_status(
        self,
        status: TrainingStatus,
        record: _StepRecord,
        online_metrics: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ):
        """
        Adds the information collected during a training step to the training status

        Args:
            status: training status to complete
            record: information collected during the training step
            online_metrics: channel-wise means, variances and counts of the online batch, or
                None for buffered steps
        """
        status.invalid_count = record.invalid_count
        status.grad_norm = record.grad_norm
        status.grad_clipped = record.grad_clipped
        status.skipped = record.skipped
        status.buffer_size = 0 if self.buffer is None else self.buffer.size
        status.buffer_stored = record.buffer_stored
        if self.multichannel:
            status.active_channels = int(self.active_channels_mask.sum().item())
        status.timing = record.timing
        if online_metrics is None:
            return

        status.integration = integration_metrics(*online_metrics)
        status.sample_count = int(record.sample_counts.sum().item())
        status.nonzero_count = int(record.nonzero_counts.sum().item())
        if self.multichannel:
            status.channel_sample_counts = record.sample_counts.tolist()
            status.channel_nonzero_counts = record.nonzero_counts.tolist()

        weights = record.weights
        nonzero_weights = int(torch.count_nonzero(weights).item())
        if nonzero_weights > 0:
            status.negative_weight_fraction = (
                int(torch.count_nonzero(weights < 0).item()) / nonzero_weights
            )

        if self.unweighting_status:
            channels = record.weight_channels
            if record.zero_counts is not None:
                # the dropped samples enter the unweighting metrics with zero weight
                zero_channels = torch.repeat_interleave(
                    torch.arange(len(record.zero_counts), device=channels.device),
                    record.zero_counts,
                )
                weights = torch.cat(
                    (weights, torch.zeros_like(zero_channels, dtype=weights.dtype))
                )
                channels = torch.cat((channels, zero_channels))
            if self.multichannel:
                status.unweighting, status.channel_unweighting = unweighting_metrics(
                    weights, channels, self.integration_channel_count
                )
            else:
                status.unweighting = unweighting_metrics(weights)

    def train(
        self,
        steps: int,
        callback: Callable[[TrainingStatus], None] | None = None,
        capture_keyboard_interrupt: bool = False,
    ):
        """
        Performs multiple training steps

        Args:
            steps: number of training steps
            callback: function that is called after each training step with the training status
                as argument
            capture_keyboard_interrupt: If True, a keyboard interrupt does not raise an exception.
                Instead, the current training step is finished and the training is aborted
                afterwards.
        """
        interrupted = False
        if capture_keyboard_interrupt:

            def handler(sig, frame):
                nonlocal interrupted
                interrupted = True

            old_handler = signal.signal(signal.SIGINT, handler)

        try:
            for _ in range(steps):
                status = self.train_step()
                if callback is not None:
                    callback(status)
                if interrupted:
                    break
        finally:
            if capture_keyboard_interrupt:
                signal.signal(signal.SIGINT, old_handler)

    def integrate(self, n: int, batch_size: int = 100000) -> tuple[float, float]:
        """
        Draws samples and computes the integral.

        Args:
            n: number of samples
            batch_size: batch size used for sampling and calling the integrand
        Returns:
            tuple with the value of the integral and the MC integration error
        """
        samples = []
        for n_batch in range(0, n, batch_size):
            samples.append(self._get_samples(min(n - n_batch, batch_size)))
        with torch.no_grad():
            _, means, variances, counts = self._compute_integral(
                SampleBatch.cat(samples)
            )
        self.integration_history.store(means[None], variances[None], counts[None])
        integral = means.sum().item()
        error = torch.nansum(variances / counts).sqrt().item()
        return integral, error

    def integration_metrics(
        self, n: int, batch_size: int = 100000
    ) -> IntegrationMetrics:
        """
        Draws samples and computes metrics for the total and channel-wise integration quality.

        Args:
            n: number of samples
            batch_size: batch size used for sampling and calling the integrand
        Returns:
            ``IntegrationMetrics`` object, see its documentation for details
        """
        samples = []
        for n_batch in range(0, n, batch_size):
            samples.append(self._get_samples(min(n - n_batch, batch_size)))
        with torch.no_grad():
            _, means, variances, counts = self._compute_integral(
                SampleBatch.cat(samples)
            )
        self.integration_history.store(means[None], variances[None], counts[None])
        return integration_metrics(means, variances, counts)

    def statistics(self) -> TrainingStatistics:
        """
        Returns totals since the integrator was created, for example the number of integrand
        evaluations, the cut efficiency and the accumulated timing of the training steps,
        together with the current estimate of the integral and of the channel-wise cut
        efficiencies.

        Returns:
            ``TrainingStatistics`` object, see its documentation for details
        """
        statistics = dataclasses.replace(
            self._statistics, timing=dataclasses.replace(self._statistics.timing)
        )
        if self.integration_history.size > 0:
            statistics.integral, statistics.error = self.integral()
        statistics.channel_cut_efficiencies = torch.where(
            self._generated_ema > 0,
            self._nonzero_ema / self._generated_ema.clip(min=1e-30),
            torch.nan,
        ).tolist()
        statistics.peak_memory = peak_memory(self.dummy.device)
        return statistics

    def integral(self) -> tuple[float, float]:
        """
        Returns the current estimate of the integral based on previous training iterations and calls
        to the ``integrate`` function.

        Returns:
            tuple with the value of the integral and the MC integration error
        """
        mean_hist, var_hist, count_hist = self.integration_history
        integrals = mean_hist.sum(dim=1)
        variances = torch.nansum(var_hist / count_hist, dim=1)
        weights = torch.nan_to_num(1 / variances)
        weight_sum = weights.sum()
        integral = torch.sum(weights / weight_sum * integrals).item()
        error = torch.sqrt(1 / weight_sum).item()
        return integral, error

    def unweighting_metrics(
        self,
        n: int,
        batch_size: int = 100000,
        channel_weight_mode: Literal["uniform", "mean", "variance"] = "mean",
        max_overweight_truncation: float = 0.01,
    ) -> UnweightingMetrics | tuple[UnweightingMetrics, list[UnweightingMetrics]]:
        """
        Draws samples and computes metrics for the total and channel-wise integration quality.
        This function is only suitable for functions that are non-negative everywhere.

        Args:
            n: number of samples
            batch_size: batch size used for sampling and calling the integrand
            channel_weight_mode: specifies whether the channels are weighted by their mean,
                variance or uniformly.
            max_overweight_truncation: tolerated fraction of over-weight events, used to
                determine the maximum weight as in MadGraph7
        Returns:
            ``UnweightingMetrics`` object, see its documentation for details. In the
            multi-channel case, a list of channel-wise ``UnweightingMetrics`` is returned in
            addition.
        """
        samples = self.sample(n, batch_size, channel_weight_mode)
        channels = (
            samples.channels
            if samples.integration_channels is None
            else samples.integration_channels
        )
        return unweighting_metrics(
            samples.weights,
            channels,
            self.integration_channel_count,
            max_overweight_truncation,
        )

    def sample(
        self,
        n: int,
        batch_size: int = 100000,
        channel_weight_mode: Literal["uniform", "mean", "variance"] = "variance",
        channel: int | None = None,
        evaluate_integrand: bool = True,
    ) -> SampleBatch:
        """
        Draws samples and computes their integration weight

        Args:
            n: number of samples
            batch_size: batch size used for sampling and calling the integrand
            channel_weight_mode: specifies whether the channels are weighted by their mean,
                variance or uniformly. Note that weighting by mean can lead to problems for
                non-positive functions
            channel: if different from None, samples are only generated for this channel
            evaluate_integrand: If False, the integrand is not evaluated and the integrand values
                and weights of the returned samples are zero. Ignored if the integrand has
                ``function_includes_sampling=True``, as the integrand is then always evaluated.
        Returns:
            ``SampleBatch`` object, see its documentation for details
        """
        if channel_weight_mode == "uniform":
            uniform_channel_ratio = 1.0
            channel_weight_mode = "variance"
        else:
            uniform_channel_ratio = 0.0

        samples = []
        for n_batch in range(0, n, batch_size):
            batch = self._get_samples(
                min(n - n_batch, batch_size),
                uniform_channel_ratio,
                False,
                channel_weight_mode,
                channel,
                evaluate_integrand=evaluate_integrand,
            )
            if self.multichannel:
                with torch.no_grad():
                    batch.alphas = self._get_alphas(batch)
                batch.weights = (
                    torch.gather(batch.alphas, index=batch.channels[:, None], dim=1)[
                        :, 0
                    ]
                    * batch.func_vals
                    / batch.q_sample
                )
            else:
                batch.weights = batch.func_vals / batch.q_sample
            samples.append(batch)
        cat_samples = SampleBatch.cat(samples)
        if self.multichannel:
            # the channels are sampled per integration channel (channel group), so the
            # weights are normalized with the integration channel counts
            channels = self._batch_channels(cat_samples)
            norm_factors = len(channels) / torch.bincount(
                channels, minlength=self.integration_channel_count
            )
            cat_samples.weights *= norm_factors[channels]
        return cat_samples
