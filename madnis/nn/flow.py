import math
import warnings
from collections.abc import Callable
from typing import Literal, Protocol

import numpy as np
import torch
import torch.nn as nn

from ..native import (
    cpu_library,
    cuda_available,
    flow_transform_cpu,
    flow_transform_cuda,
    spline_transform_cpu,
    spline_transform_cuda,
    supports_flow,
    supports_flow_cuda,
)
from .compile import compile_dynamic
from .mlp import MLP, StackedMLP, optimal_chunk_size, split_into_chunks
from .splines import (
    affine_spline,
    quadratic_spline,
    unconstrained_rational_quadratic_spline,
)

L2PI = -0.5 * math.log(2 * math.pi)

# number of parameters per transformed component as a function of the number of bins
# native kernels for all coupling blocks
FLOW_KERNELS = {"flow": flow_transform_cpu, "cuda_flow": flow_transform_cuda}
SPLINE_PARAMS = {
    "rqs": lambda bins: 3 * bins + 1,
    "quadratic": lambda bins: 2 * bins + 1,
    "affine": lambda bins: bins,
}

Mapping = Callable[[torch.Tensor, bool], tuple[torch.Tensor, torch.Tensor]]


class Distribution(Protocol):
    """
    Protocol for a (potentially learnable) distribution that can be used for sampling and
    density estimation, like a normalizing flow.
    """

    def sample(
        self,
        n: int,
        c: torch.Tensor | None = None,
        channel: torch.Tensor | list[int] | int | None = None,
        return_log_prob: bool = False,
        return_prob: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """
        Draws samples following the distribution

        Args:
            n: number of samples
            c: condition, shape (n, dims_c) or None for an unconditional flow
            channel: encodes the channel of the samples. It must have one of the following types:

                - ``Tensor``: integer tensor of shape (n, ), containing the channel index for every
                  input sample;
                - ``list``: list of integers, specifying the number of samples in each channel;
                - ``int``: integer specifying a single channel containing all the samples;
                - ``None``: used in the single-channel case or to indicate that all channels contain
                  the same number of samples in the multi-channel case.
            return_log_prob: if True, also return the log-probabilities
            return_prob: if True, also return the probabilities
            device: device of the returned tensor. Only required if no condition is given.
            dtype: dtype of the returned tensor. Only required if no condition is given.
        Returns:
            samples with shape (n, dims_in). Depending on the arguments ``return_log_prob``,
            ``return_prob``, this function should also return the log-probabilities with shape (n, ),
            the probabilities with shape (n, ).
        """
        ...

    def log_prob(
        self,
        x: torch.Tensor,
        c: torch.Tensor | None = None,
        channel: torch.Tensor | list[int] | int | None = None,
    ) -> torch.Tensor:
        """
        Computes the log-probabilities of the input data.

        Args:
            x: input data, shape (n, dims_in)
            c: condition, shape (n, dims_c) or None for an unconditional flow
            channel: encodes the channel of the samples. It must have one of the following types:

                - ``Tensor``: integer tensor of shape (n, ), containing the channel index for every
                  input sample;
                - ``list``: list of integers, specifying the number of samples in each channel;
                - ``int``: integer specifying a single channel containing all the samples;
                - ``None``: used in the single-channel case or to indicate that all channels contain
                  the same number of samples in the multi-channel case.
        Returns:
            log-probabilities with shape (n, )
        """
        return self.prob(x, c, channel).log()

    def prob(
        self,
        x: torch.Tensor,
        c: torch.Tensor | None = None,
        channel: torch.Tensor | list[int] | int | None = None,
    ) -> torch.Tensor:
        """
        Computes the probabilities of the input data.

        Args:
            x: input data, shape (n, dims_in)
            c: condition, shape (n, dims_c) or None for an unconditional flow
            channel: encodes the channel of the samples. It must have one of the following types:

                - ``Tensor``: integer tensor of shape (n, ), containing the channel index for every
                  input sample;
                - ``list``: list of integers, specifying the number of samples in each channel;
                - ``int``: integer specifying a single channel containing all the samples;
                - ``None``: used in the single-channel case or to indicate that all channels contain
                  the same number of samples in the multi-channel case.
        Returns:
            probabilities with shape (n, )
        """
        return self.log_prob(x, c, channel).exp()


def spline_transform(
    x_trafo: torch.Tensor,
    subnet_out: torch.Tensor,
    spline: str,
    bins: int,
    inverse: bool,
    low: float,
    high: float,
    min_bin_width: float,
    min_bin_height: float,
    min_bin_derivative: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Transforms the inputs with splines given by the output of a subnet.

    Args:
        x_trafo: components that are transformed, shape (..., n_trafo)
        subnet_out: subnet output, shape (..., n_trafo * n_params)
        spline: type of the spline, "rqs", "quadratic" or "affine"
        bins: number of spline bins
        inverse: if True, use inverted transformation (i.e. the sampling direction)
        low: lower bound of the splines
        high: upper bound of the splines
        min_bin_width: minimal width of the spline bins
        min_bin_height: minimal height of the spline bins
        min_bin_derivative: minimal derivative at the spline bin edges
    Returns:
        tuple containing the transformed components with shape (..., n_trafo), and log Jacobian
        determinants with shape (..., )
    """
    params = subnet_out.reshape((*x_trafo.shape, SPLINE_PARAMS[spline](bins)))
    if spline == "rqs":
        # split has a cheaper backward pass than slicing
        widths, heights, derivatives = params.split((bins, bins, bins + 1), dim=-1)
        x_out, jac = unconstrained_rational_quadratic_spline(
            *(x_trafo, widths, heights, derivatives, inverse, low, high, low, high),
            *(min_bin_width, min_bin_height, min_bin_derivative),
        )
        return x_out, jac.sum(dim=-1)

    # like for the RQ splines, points outside of the bounds are mapped onto themselves
    inside = torch.all((x_trafo >= low) & (x_trafo <= high), dim=-1, keepdim=True)
    args = (inverse, low, high)
    x = x_trafo.clamp(low, high)
    if spline == "quadratic":
        widths, densities = params.split((bins, bins + 1), dim=-1)
        mins = (min_bin_width, min_bin_height)
        x_out, jac = quadratic_spline(x, widths, densities, *args, *mins)
    else:
        x_out, jac = affine_spline(x, params, *args, min_bin_height)
    jac = torch.where(inside, jac, 0.0).sum(dim=-1)
    return torch.where(inside, x_out, x_trafo), jac


def coupling_block(
    x_trafo: torch.Tensor,
    x_cond: torch.Tensor,
    subnet: nn.Module,
    spline_function: Callable,
    *spline_args,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Evaluates the subnet and the splines of a coupling block. Doing this in one function allows
    ``torch.compile`` to optimize them together.

    Args:
        x_trafo: components that are transformed, shape (n, n_trafo)
        x_cond: inputs of the subnet, shape (n, n_cond)
        subnet: subnet
        spline_function: ``spline_transform`` or the same function with native kernels
        spline_args: remaining arguments of the spline function
    Returns:
        tuple containing the transformed components with shape (n, n_trafo), and log Jacobian
        determinants with shape (n, )
    """
    return spline_function(x_trafo, subnet(x_cond), *spline_args)


def chunked_coupling_block(
    x_trafo: torch.Tensor,
    x_cond: torch.Tensor,
    samples: torch.Tensor,
    slots: torch.Tensor,
    chunk_channels: torch.Tensor,
    subnet: StackedMLP,
    spline_function: Callable,
    *spline_args,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Same as ``coupling_block`` for multiple channels. All channels are evaluated at once by
    splitting them up into chunks, see ``split_into_chunks``. Only the number of samples, the number
    of chunks and the chunk size change between calls, but not the number of arguments.

    Args:
        x_trafo: components that are transformed, sorted by channel, shape (n, n_trafo)
        x_cond: inputs of the subnet, sorted by channel, shape (n, n_cond)
        samples: sample index for every position in the chunks, shape (n_chunks, chunk_size)
        slots: position of every sample in the flattened array of chunks, shape (n, )
        chunk_channels: channel index of every chunk, shape (n_chunks, )
        subnet: subnet
        spline_function: ``spline_transform`` or the same function with native kernels
        spline_args: remaining arguments of the spline function
    Returns:
        tuple containing the transformed components with shape (n, n_trafo), and log Jacobian
        determinants with shape (n, )
    """
    # index_select has a much faster backward pass than indexing with []
    samples_flat = samples.flatten()
    x_trafo = x_trafo.index_select(0, samples_flat).unflatten(0, samples.shape)
    x_cond = x_cond.index_select(0, samples_flat).unflatten(0, samples.shape)
    x_out, jac = spline_function(x_trafo, subnet(x_cond, chunk_channels), *spline_args)
    x_out = x_out.flatten(0, 1).index_select(0, slots)
    jac = jac.flatten(0, 1).index_select(0, slots)
    return x_out, jac


def _add(a: torch.Tensor | float, b: torch.Tensor | float) -> torch.Tensor | float:
    """Sum of two terms that skips the ones that are exactly zero, i.e. 0.0 instead of a tensor"""
    if isinstance(a, float) and a == 0.0:
        return b
    if isinstance(b, float) and b == 0.0:
        return a
    return a + b


class Flow(nn.Module, Distribution):
    """
    Coupling-block based normalizing flow (1605.08803) using rational quadratic spline
    transformations (1906.04032). Both conditional and non-conditional flows are supported. The
    class also allows to build multi-channel flows, i.e. an efficient implementation of multiple
    independent flows with the same hyperparameters.
    """

    def __init__(
        self,
        dims_in: int,
        dims_c: int = 0,
        uniform_latent: bool = True,
        permutations: Literal["log", "random", "exchange"] = "log",
        condition_masks: torch.Tensor | None = None,
        blocks: int | None = None,
        subnet_constructor: Callable[[int, int], nn.Module] | None = None,
        layers: int = 3,
        units: int = 32,
        activation: Callable[[], nn.Module] = nn.ReLU,
        layer_constructor: Callable[[int, int], nn.Module] = nn.Linear,
        channels: int | None = None,
        channel_remap_function: Callable[[torch.Tensor], torch.Tensor] | None = None,
        mapping: Mapping | list[Mapping] | None = None,
        bins: int = 10,
        spline_bounds: float = 10.0,
        min_bin_width: float = 1e-3,
        min_bin_height: float = 1e-3,
        min_bin_derivative: float = 1e-3,
        chunk_size: int | None = None,
        compile: bool = False,
        spline: Literal["rqs", "quadratic", "affine"] = "rqs",
        native: bool | None = None,
    ):
        """
        Args:
            dims_in: input dimension
            dims_c: condition dimension
            uniform_latent: If True, encode mapping from [0,1]^d to [0,1]^d and use a uniform
                latent space distribution. If False, encode mapping from R^d to R^d and use
                Gaussian latent space distribution.
            permutations: Defines the strategy to permute the input dimensions between coupling
                blocks. "log": logarithmic decomposition, so that every dimension is conditioned on
                every other dimension at least once. "random": randomly permute dimensions.
                "exchange": condition the first half of the input on the second half, then the
                other way around, repeatedly.
            condition_masks: Overwrites the permutation strategy with a custom conditioning mask
                with shape (blocks, dims_in). Components where the mask is True are used as
                condition, and components where it is False are transformed.
            blocks: number of coupling blocks. Only needed if permutations is "random" or
                "exchange"
            subnet_constructor: function used to construct the flow sub-networks, with the
                number of input features and output features of the subnet as arguments. If None,
                the MLP (single channel) or StackedMLP (multi-channel) classes are used.
            layers: number of subnet layers. Only relevant if subnet_constructor=None.
            units: number of subnet hidden nodes. Only relevant if subnet_constructor=None.
            activation: function that builds a nn.Module used as activation function. Only
                relevant if subnet_constructor=None.
            layer_constructor: function used to construct the subnet layers, given the number of
                input and output features. Only relevant if subnet_constructor=None.
            channels: If None, build single-channel flow. If integer, build multi-channel flow
                with this number of channels.
            channel_remap_function: function that maps the channel indices passed to the flow to
                the indices of the flow channels, for example to share one flow between all
                channels of a channel group. It is applied to channel index tensors and integers,
                but not to lists of channel sizes. If None, the channel indices are used directly.
            mapping: Specifies a single mapping function or a list of mapping functions (one per
                channel) that are applied to the input before it enters the flow (forward
                direction) or after drawing samples using the flow (inverse direction). The
                arguments of the function are the input data and a boolean whether the
                transformation is inverted. It must return the transformed value and the logarithm
                of the Jacobian determinant of the transformation.
            bins: number of spline bins
            spline_bounds: If uniform_latent=False, the splines are defined on the interval
                [-spline_bounds, spline_bounds].
            min_bin_width: minimal width of the spline bins
            min_bin_height: minimal height of the spline bins. For quadratic splines, minimal
                density relative to a uniform distribution.
            min_bin_derivative: minimal derivative at the spline bin edges
            chunk_size: For multi-channel flows with StackedMLP subnets, the samples of every
                channel are split up into chunks of this size to evaluate all channels at once. If
                None, it is chosen based on the channel sizes and the size of the subnets.
            compile: If True, use ``torch.compile`` for the coupling blocks. This makes the first
                training step slow. Afterwards, batch sizes and channel sizes can change without
                compiling again. For subnets other than MLP and StackedMLP, only the splines are
                compiled.
            spline: Type of the splines. "rqs": rational quadratic splines. "quadratic": quadratic
                splines, i.e. a continuous and piecewise linear density. "affine": affine splines
                with bins of equal width, i.e. a piecewise constant density. They have fewer
                parameters and are faster, but less flexible.
            native: If None, use C++ kernels on CPUs and CUDA kernels on GPUs, if they are available.
                They need subnets of type MLP or StackedMLP with (leaky) ReLU activation, and up to
                128 hidden nodes on GPUs (64 in double precision). For other subnets, only the splines
                are evaluated with them. If True, raise an error if there are no native kernels. If
                False, only use PyTorch. Native kernels do not support second derivatives.
        """
        super().__init__()

        self.dims_in = dims_in
        self.dims_c = dims_c
        self.channels = channels
        self.channel_remap_function = channel_remap_function
        self.bins = bins
        self.uniform_latent = uniform_latent
        self.mapping = mapping
        self.min_bin_width = min_bin_width
        self.min_bin_height = min_bin_height
        self.min_bin_derivative = min_bin_derivative
        self.chunk_size = chunk_size
        self.compile_blocks = compile
        if spline not in SPLINE_PARAMS:
            raise ValueError(f"Unknown spline type {spline}")
        if compile and native:
            raise ValueError("compile and native can not be used at the same time")
        self.spline = spline
        self.native = native

        # boundaries of the splines, and minimal width, height and derivative of the bins
        self.spline_bounds = (
            0.0 if uniform_latent else -float(spline_bounds),
            1.0 if uniform_latent else float(spline_bounds),
            min_bin_width,
            min_bin_height,
            min_bin_derivative,
        )

        if subnet_constructor is None:
            if channels is None:
                subnet_constructor = lambda features_in, features_out: MLP(
                    features_in,
                    features_out,
                    layers,
                    units,
                    activation,
                    layer_constructor,
                )
            else:
                subnet_constructor = lambda features_in, features_out: StackedMLP(
                    features_in,
                    features_out,
                    channels,
                    layers,
                    units,
                    activation,
                    layer_constructor,
                )

        if condition_masks is None:
            if permutations == "log":
                n_perms = int(np.ceil(np.log2(dims_in)))
                condition_masks = (
                    torch.tensor(
                        [
                            [int(i) for i in np.binary_repr(i, n_perms)]
                            for i in range(dims_in)
                        ]
                    )
                    .flip(dims=(1,))
                    .bool()
                    .t()
                    .repeat_interleave(2, dim=0)
                )
                condition_masks[1::2, :] ^= True
            elif permutations == "exchange":
                condition_masks = torch.cat(
                    (
                        torch.ones(dims_in // 2, dtype=torch.bool),
                        torch.zeros(dims_in - dims_in // 2, dtype=torch.bool),
                    )
                )[None, :].repeat((blocks, 1))
                condition_masks[1::2, :] ^= True
            elif permutations == "random":
                condition_masks = torch.cat(
                    (
                        torch.ones(dims_in // 2, dtype=torch.bool),
                        torch.zeros(dims_in - dims_in // 2, dtype=torch.bool),
                    )
                )[None, :].repeat((blocks, 1))
                for i in range(blocks):
                    condition_masks[i] = condition_masks[i][torch.randperm(dims_in)]
            else:
                raise ValueError(f"Unknown permutation type {permutations}")

        if dims_in == 1:
            if condition_masks.shape[1] == 1:
                condition_masks = torch.zeros_like(condition_masks, dtype=torch.bool)
            else:
                condition_masks = torch.zeros((1, 1), dtype=torch.bool)
        # registered as a buffer to move with the flow, but not part of the state dict to keep
        # it compatible with older checkpoints
        self.register_buffer("condition_masks", condition_masks, persistent=False)
        # indices of the transformed components of every block, followed by the condition components.
        # In contrast to indexing with the masks, their number is known without looking at the data
        self.register_buffer(
            "block_indices",
            torch.argsort(condition_masks.int(), dim=1, stable=True),
            persistent=False,
        )
        # the same as numbers, because copying them from a GPU is slow
        self.block_order = self.block_indices.flatten().tolist()
        self.trafo_dims = (~condition_masks).sum(dim=1).tolist()

        self.subnets = nn.ModuleList()
        # needed to get one fake dim when 1D only
        dim1 = 1 if self.dims_in == 1 else 0
        for mask in self.condition_masks:
            dims_cond = int(torch.count_nonzero(mask))
            self.subnets.append(
                subnet_constructor(
                    dims_cond + dims_c + dim1,
                    (dims_in - dims_cond) * SPLINE_PARAMS[spline](bins),
                )
            )

    def _apply_mappings(
        self, x: torch.Tensor, inverse: bool, channel: list[int] | int | None
    ) -> tuple[torch.Tensor, torch.Tensor | float]:
        """
        Applies the single mapping or channel-wise mappings to the input data

        Args:
            x: input data, shape (n, dims_in)
            inverse: if True, use inverted mapping (i.e. the sampling direction)
            channel: list of number of samples per channel, channel index, or None for no channels
                or equally sized channels
        Returns:
            tuple containing the transformed values with shape (n, dims_in), and log Jacobian
            determinants with shape (n, ) of the mapping
        """
        if self.mapping is None:
            return x, 0.0

        if not isinstance(self.mapping, list):
            return self.mapping(x, inverse)

        if isinstance(channel, int):
            return self.mapping[channel](x, inverse)
        if channel is None:
            channel = [x.shape[0] // len(self.mapping)] * len(self.mapping)
        map_x = []
        map_jac = []
        for xc, mapping in zip(x.split(channel, dim=0), self.mapping):
            xm, jm = mapping(xc, inverse)
            map_x.append(xm)
            map_jac.append(jm)
        return torch.cat(map_x, dim=0), torch.cat(map_jac, dim=0)

    def _native_kernels(self, x: torch.Tensor, c: torch.Tensor | None) -> str | None:
        """
        Selects the native kernels for the given input.

        Args:
            x: input data, shape (n, dims_in)
            c: condition, shape (n, dims_c) or None for an unconditional flow
        Returns:
            "flow" and "cuda_flow" to use the C++ or CUDA kernels for all blocks, "spline" and
            "cuda_spline" to use them only for the splines, or None to use PyTorch
        """
        if self.native is False or self.compile_blocks:
            return None
        if x.device.type == "cuda" and x.is_floating_point() and cuda_available():
            return "cuda_flow" if supports_flow_cuda(self, x, c) else "cuda_spline"
        if x.device.type == "cpu" and x.is_floating_point():
            if cpu_library() is not None:
                return "flow" if supports_flow(self, x, c) else "spline"
        if self.native:
            raise RuntimeError(
                f"No native kernels available for the device {x.device}. On CPUs, they are "
                "compiled when madnis is installed, which requires a C++ compiler. On GPUs, they "
                "require a CUDA version of torch 2.8 or later."
            )
        return None

    def _transform_blocks(
        self,
        x: torch.Tensor,
        c: torch.Tensor | None,
        channel: list[int] | int | None,
        inverse: bool,
        native: str | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluates all coupling blocks with PyTorch.

        Args:
            x: input data, sorted by channel, shape (n, dims_in)
            c: condition, sorted by channel, shape (n, dims_c) or None for an unconditional flow
            channel: channels of the samples, see ``transform``
            inverse: if True, use inverted transformation (i.e. the sampling direction)
            native: kernels used for the splines, see ``_native_kernels``
        Returns:
            tuple containing the transformed values with shape (n, dims_in), and log Jacobian
            determinants with shape (n, ) of the coupling blocks
        """
        if self.channels is None:
            channel_args = ()
        else:
            channel_args = (channel,)

        spline_function = {
            None: spline_transform,
            "spline": spline_transform_cpu,
            "cuda_spline": spline_transform_cuda,
        }[native]
        spline_args = (self.spline, self.bins, inverse, *self.spline_bounds)
        jac = None
        chunks = None
        if isinstance(channel, list) and type(self.subnets[0]) is StackedMLP:
            chunk_size = self.chunk_size
            if chunk_size is None:
                # timings on CPUs show that the overhead of a chunk grows with the size of the subnet
                units = self.subnets[0].weights[0].shape[1]
                chunk_size = optimal_chunk_size(channel, overhead=units / 4)
            chunks = split_into_chunks(channel, chunk_size, x.device)

        blocks = list(zip(self.block_indices, self.trafo_dims, self.subnets))
        for indices, trafo_dim, subnet in reversed(blocks) if inverse else blocks:
            trafo_indices = indices[:trafo_dim]
            x_trafo = x.index_select(1, trafo_indices)
            if self.dims_in > 1:
                x_cond = x.index_select(1, indices[trafo_dim:])
            else:
                x_cond = torch.ones_like(x_trafo)
            if c is not None:
                x_cond = torch.cat((x_cond, c), dim=1)

            if type(subnet) is MLP and self.channels is None:
                block = coupling_block
                tensors = (x_trafo, x_cond)
                args = (subnet, spline_function)
            elif type(subnet) is StackedMLP and chunks is not None:
                block = chunked_coupling_block
                tensors = (x_trafo, x_cond, *chunks)
                args = (subnet, spline_function)
            else:
                block = spline_function
                tensors = (x_trafo, subnet(x_cond, *channel_args))
                args = ()
            if self.compile_blocks:
                block = compile_dynamic(block, *tensors)
            x_out, block_jac = block(*tensors, *args, *spline_args)
            x = x.index_copy(1, trafo_indices, x_out)
            jac = block_jac if jac is None else jac + block_jac
        return x, jac

    def transform(
        self,
        x: torch.Tensor,
        c: torch.Tensor | None = None,
        channel: torch.Tensor | list[int] | int | None = None,
        inverse: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Transforms the input data into the latent space or back.

        Args:
            x: input data, shape (n, dims_in)
            c: condition, shape (n, dims_c) or None for an unconditional flow
            channel: encodes the channel of the samples. It must have one of the following types:

                - ``Tensor``: integer tensor of shape (n, ), containing the channel index for every
                  input sample;
                - ``list``: list of integers, specifying the number of samples in each channel;
                - ``int``: integer specifying a single channel containing all the samples;
                - ``None``: used in the single-channel case or to indicate that all channels contain
                  the same number of samples in the multi-channel case.
            inverse: if True, use inverted transformation (i.e. the sampling direction)
        Returns:
            tuple containing the transformed values with shape (n, dims_in), and log Jacobian
            determinants with shape (n, ) of the transformation
        """
        native = self._native_kernels(x, c)
        channel_perm = None
        if isinstance(channel, torch.Tensor):
            if self.channel_remap_function is not None:
                channel = self.channel_remap_function(channel)
            # the kernels for the whole flow do not need sorted samples
            sort_channels = native not in FLOW_KERNELS or isinstance(self.mapping, list)
        else:
            sort_channels = False
        if sort_channels:
            channel_perm = torch.argsort(channel)
            x = x[channel_perm]
            c = None if c is None else c[channel_perm]
            channel = channel.bincount(minlength=self.channels).tolist()
        elif not isinstance(channel, torch.Tensor):
            # the kernels for the whole flow do not modify their input
            if native not in FLOW_KERNELS or self.mapping is not None:
                x = x.clone()
            if self.channel_remap_function is not None:
                if isinstance(channel, int):
                    channel = self.channel_remap_function(channel)
                elif isinstance(channel, list):
                    raise ValueError(
                        "channel_remap_function not supported if called with list of channel sizes"
                    )

        if inverse:
            jac = 0.0
        else:
            x, jac = self._apply_mappings(x, True, channel)

        if native in FLOW_KERNELS:
            x, blocks_jac = FLOW_KERNELS[native](self, x, c, channel, inverse)
        else:
            x, blocks_jac = self._transform_blocks(x, c, channel, inverse, native)
        jac = _add(jac, blocks_jac)

        if inverse:
            x, map_jac = self._apply_mappings(x, False, channel)
            jac = _add(jac, map_jac)

        if channel_perm is not None:
            channel_perm_inv = torch.argsort(channel_perm)
            x = x.index_select(0, channel_perm_inv)
            jac = jac.index_select(0, channel_perm_inv)

        return x, jac

    def _latent_log_prob(self, z: torch.Tensor):
        """
        Computes the log-probability of a vector in latent space.

        Args:
            z: latent space vector, shape (n, dims_in)
        Returns:
            log-probabilities, shape (n, )
        """
        if self.uniform_latent:
            return 0.0
        else:
            return z.shape[1] * L2PI - z.square().sum(dim=1) / 2

    def log_prob(
        self,
        x: torch.Tensor,
        c: torch.Tensor | None = None,
        channel: torch.Tensor | list[int] | int | None = None,
        return_latent: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Computes the log-probabilities of the input data.

        Args:
            x: input data, shape (n, dims_in)
            c: condition, shape (n, dims_c) or None for an unconditional flow
            channel: encodes the channel of the samples. It must have one of the following types:

                - ``Tensor``: integer tensor of shape (n, ), containing the channel index for every
                  input sample;
                - ``list``: list of integers, specifying the number of samples in each channel;
                - ``int``: integer specifying a single channel containing all the samples;
                - ``None``: used in the single-channel case or to indicate that all channels contain
                  the same number of samples in the multi-channel case.
            return_latent: if True, also return the latent space vector
        Returns:
            log-probabilities with shape (n, ). If ``return_latent`` is True, it also returns the
            latent space vector with shape (n, dims_in).
        """
        z, jac = self.transform(x, c, channel, False)
        log_prob = _add(self._latent_log_prob(z), jac)
        if return_latent:
            return log_prob, z
        else:
            return log_prob

    def prob(
        self,
        x: torch.Tensor,
        c: torch.Tensor | None = None,
        channel: torch.Tensor | list[int] | int | None = None,
        return_latent: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Computes the probabilities of the input data.

        Args:
            x: input data, shape (n, dims_in)
            c: condition, shape (n, dims_c) or None for an unconditional flow
            channel: encodes the channel of the samples. It must have one of the following types:

                - ``Tensor``: integer tensor of shape (n, ), containing the channel index for every
                  input sample;
                - ``list``: list of integers, specifying the number of samples in each channel;
                - ``int``: integer specifying a single channel containing all the samples;
                - ``None``: used in the single-channel case or to indicate that all channels contain
                  the same number of samples in the multi-channel case.
            return_latent: if True, also return the latent space vector
        Returns:
            probabilities with shape (n, ). If ``return_latent`` is True, it also returns the
            latent space vector with shape (n, dims_in).
        """
        log_prob, z = self.log_prob(x, c, channel, True)
        if return_latent:
            return log_prob.exp(), z
        else:
            return log_prob.exp()

    def sample(
        self,
        n: int | None = None,
        c: torch.Tensor | None = None,
        channel: torch.Tensor | list[int] | int | None = None,
        return_log_prob: bool = False,
        return_prob: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        return_latent: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """
        Draws samples from the probability distribution encoded by the flow.

        Args:
            n: number of samples. Only required if no condition is given.
            c: condition, shape (n, dims_c) or None for an unconditional flow
            channel: encodes the channel of the samples. It must have one of the following types:

                - ``Tensor``: integer tensor of shape (n, ), containing the channel index for every
                  input sample;
                - ``list``: list of integers, specifying the number of samples in each channel;
                - ``int``: integer specifying a single channel containing all the samples;
                - ``None``: used in the single-channel case or to indicate that all channels contain
                  the same number of samples in the multi-channel case.
            return_log_prob: if True, also return the log-probabilities
            return_prob: if True, also return the probabilities
            device: device of the returned tensor. Only required if no condition is given.
            dtype: dtype of the returned tensor. Only required if no condition is given.
            return_latent: if True, also return the latent space vector
        Returns:
            samples with shape (n, dims_in). Depending on the arguments ``return_log_prob``,
            ``return_prob`` and ``return_latent``, this function will also return the log-probabilities
            with shape (n, ), the probabilities with shape (n, ) and the latent space vector with
            shape (n, dims_in).
        """
        if n is None:
            n = len(c)
        if c is None:
            options = {}
            if device is not None:
                options["device"] = device
            if dtype is not None:
                options["dtype"] = dtype
        else:
            options = {"device": c.device, "dtype": c.dtype}

        if self.uniform_latent:
            z = torch.rand((n, self.dims_in), **options)
        else:
            z = torch.randn((n, self.dims_in), **options)
        x, jac = self.transform(z, c, channel, True)
        if return_log_prob or return_prob:
            log_prob_latent = self._latent_log_prob(z)
            log_prob = log_prob_latent - jac

        extra_returns = []
        if return_log_prob:
            extra_returns.append(log_prob)
        if return_prob:
            extra_returns.append(log_prob.exp())
        if return_latent:
            extra_returns.append(z)
        if len(extra_returns) > 0:
            return x, *extra_returns
        else:
            return x

    def init_with_grid(self, grid: torch.Tensor):
        """
        Initializes the flow using a VEGAS grid, i.e. from bins with varying width and equal
        probability. The number of bins of this grid should be larger than the number of spline
        bins. This function then performs the bin reduction algorithm as described in [2311.01548].

        Args:
            grid: edges of the VEGAS grid bins with shape (dims_in, vegas_bins+1) for single-channel
                flows or (channels, dims_in, vegas_bins+1) for multi-channel flows
        """
        if self.spline == "affine":
            spline_grid = self._affine_grid(grid)
        else:
            spline_grid = self._reduced_grid(grid)

        # Initialize weights and biases of the last layer of the subnets such that every
        # dimension is mapped exactly once, by the first block that transforms it. For the
        # default masks these are the first two blocks. For other masks (random permutations,
        # one block per dimension) the first two blocks can overlap or miss dimensions.
        # Dimensions that an earlier block already maps get zero biases, i.e. the identity.
        covered = torch.zeros_like(self.condition_masks[0])
        for k, mask in enumerate(self.condition_masks):
            transformed = ~mask
            new = transformed & ~covered
            if not torch.any(new):
                continue
            if len(grid.shape) == 3:
                weights = self.subnets[k].weights[-1]
                biases = self.subnets[k].biases[-1]
            else:
                weights = self.subnets[k].layers[-1].weight
                biases = self.subnets[k].layers[-1].bias
            block_grid = spline_grid[..., transformed, :].clone()
            block_grid[..., ~new[transformed], :] = 0.0
            nn.init.zeros_(weights)
            with torch.no_grad():
                biases.copy_(block_grid.flatten(start_dim=-2))
            covered |= new
            if torch.all(covered):
                break

    def _affine_grid(self, grid: torch.Tensor) -> torch.Tensor:
        """
        Computes the parameters of affine splines from a VEGAS grid. The height of a spline bin is
        the probability of this bin for the grid.

        Args:
            grid: edges of the VEGAS grid bins with shape (..., dims_in, vegas_bins+1)
        Returns:
            unnormalized heights with shape (..., dims_in, bins)
        """
        n_grid = grid.shape[-1] - 1
        edges = torch.arange(1, self.bins, dtype=grid.dtype, device=grid.device)
        edges = (edges / self.bins).expand((*grid.shape[:-1], self.bins - 1))
        index = torch.searchsorted(grid.contiguous(), edges.contiguous(), right=True)
        index = (index - 1).clamp(0, n_grid - 1)
        left, right = grid.gather(-1, index), grid.gather(-1, index + 1)
        cdf = (index + (edges - left) / (right - left)) / n_grid
        zero = torch.zeros_like(grid[..., :1])
        h = torch.cat((zero, cdf, zero + 1), dim=-1).diff(dim=-1)
        return torch.log(
            torch.clip(h - self.min_bin_height, min=1e-3 * self.min_bin_height)
        )

    def _reduced_grid(self, grid: torch.Tensor) -> torch.Tensor:
        """
        Computes the parameters of RQ splines or quadratic splines from a VEGAS grid, using the bin
        reduction algorithm.

        Args:
            grid: edges of the VEGAS grid bins with shape (..., dims_in, vegas_bins+1)
        Returns:
            unnormalized parameters of the splines with shape (..., dims_in, n_params)
        """
        # Initialize width, heights and derivatives from VEGAS grid
        w = grid.diff(dim=-1)
        h = grid.new_full(w.shape, 1 / w.shape[-1])
        d = (
            torch.cat((w[..., :1], (w[..., :-1] + w[..., 1:]) / 2, w[..., -1:]), dim=-1)
            * w.shape[-1]
        )

        # Run bin reduction algorithm
        while w.shape[-1] > self.bins:
            mask = (w[..., :-1] + w[..., 1:] < 2 / self.bins) & (
                h[..., :-1] + h[..., 1:] < 2 / self.bins
            )
            mask = mask | ~torch.any(mask, dim=-1, keepdim=True)
            diff = torch.abs(
                w[..., 1:] / h[..., 1:] - w[..., :-1] / h[..., :-1],
            ) + 1e9 * (~mask)
            mindiff = torch.argmin(diff, dim=-1, keepdim=True)
            delete_mask = torch.ones(
                w.shape, dtype=torch.bool, device=w.device
            ).scatter_(-1, mindiff, 0)
            next_shape = (*w.shape[:-1], w.shape[-1] - 1)
            w_col = w.gather(-1, mindiff)
            h_col = h.gather(-1, mindiff)
            w = w[delete_mask].reshape(next_shape)
            w.scatter_add_(-1, mindiff, w_col)
            h = h[delete_mask].reshape(next_shape)
            h.scatter_add_(-1, mindiff, h_col)
            d = torch.cat(
                (d[..., :1], d[..., 1:][delete_mask].reshape(next_shape)), dim=-1
            )

        # Invert softmax and softplus functions applied to subnet outputs.
        # Bins narrower than min_bin_width (or lower than min_bin_height) cannot be represented
        # by the spline. Without clipping, the logarithm of a negative number gives NaN.
        if torch.any(w <= self.min_bin_width):
            warnings.warn(
                "VEGAS grid has bins narrower than min_bin_width. They are widened to "
                "min_bin_width. Consider a smaller min_bin_width."
            )
        w_unnorm = torch.log(
            torch.clip(w - self.min_bin_width, min=1e-3 * self.min_bin_width)
            / (1 - self.bins * self.min_bin_width)
        )
        w_unnorm -= torch.mean(w_unnorm, dim=-1, keepdim=True)
        if self.spline == "quadratic":
            # The density at an edge is the geometric mean of the average densities in the bins next
            # to it. The value for a single edge from the grid can be too large close to a peak,
            # and then the density in all other bins would be too small because of the normalization
            mean_density = h / w
            density = torch.cat(
                (
                    mean_density[..., :1],
                    torch.sqrt(mean_density[..., :-1] * mean_density[..., 1:]),
                    mean_density[..., -1:],
                ),
                dim=-1,
            )
            density = torch.clip(
                density - self.min_bin_height, min=1e-3 * self.min_bin_height
            )
            return torch.cat((w_unnorm, torch.log(density)), dim=-1)
        h_unnorm = torch.log(
            torch.clip(h - self.min_bin_height, min=1e-3 * self.min_bin_height)
            / (1 - self.bins * self.min_bin_height)
        )
        h_unnorm -= torch.mean(h_unnorm, dim=-1, keepdim=True)
        # Inverse softplus log(exp(y) - 1). For narrow VEGAS bins, d is small and y is large,
        # so exp(y) overflows (y > 88.7 in float32) and the bias becomes inf. For y > 20,
        # log(exp(y) - 1) = y up to corrections of order exp(-y).
        y = (self.min_bin_derivative + math.log(2)) / d - self.min_bin_derivative
        d_unnorm = torch.where(
            y > 20.0,
            y,
            torch.log(
                torch.clip(
                    torch.expm1(torch.clamp(y, max=20.0)),
                    min=self.min_bin_derivative * 1e-5,
                )
            ),
        )
        return torch.cat((w_unnorm, h_unnorm, d_unnorm), dim=-1)
