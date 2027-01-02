"""Implementation of multi-channel loss functions"""

from collections.abc import Callable
from functools import wraps

import torch


def dtype_epsilon(tensor: torch.Tensor) -> float:
    """Returns the machine epsilon of the dtype of the given tensor"""
    return torch.finfo(tensor.dtype).eps


def softclip(x: torch.Tensor, threshold: torch.Tensor = 30.0):
    """
    Soft clipping function ``threshold * arcsinh(x / threshold)``, which is approximately linear
    for ``|x| << threshold`` and logarithmic for ``|x| >> threshold``.
    """
    return threshold * torch.arcsinh(x / threshold)


SingleChannelLoss = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
MultiChannelLoss = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None], torch.Tensor
]


def multi_channel_loss(loss: SingleChannelLoss) -> MultiChannelLoss:
    """
    Turns a single-channel loss function into a multi-channel loss function by evaluating it for
    each channel separately and then adding them.

    Args:
        loss: single-channel loss function, that expects the integrand value, test probability and
            sampling probability as arguments
    Returns:
        multi-channel loss function, that expects the integrand value, test probability and,
        optionally, sampling probability and channel indices as arguments.
    """

    # TODO: this unfortunately does not yield the correct signature (with the extra channels argument),
    # so it does not show up in the documentation
    @wraps(loss)
    def wrapped_multi(
        f_true: torch.Tensor,
        q_test: torch.Tensor,
        q_sample: torch.Tensor | None = None,
        channels: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if q_sample is None:
            q_sample = q_test
        if channels is None:
            return loss(f_true, q_test, q_sample, **kwargs)

        # sorting the samples once is much faster than selecting them for every channel
        order = torch.argsort(channels, stable=True)
        counts = [count for count in torch.bincount(channels).tolist() if count > 0]
        split = [
            t.index_select(0, order).split(counts) for t in (f_true, q_test, q_sample)
        ]
        return sum(loss(*tensors, **kwargs) for tensors in zip(*split))

    return wrapped_multi


def _channel_mean(
    values: torch.Tensor, channels: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    """
    Computes the mean of the given values for all channels.

    Args:
        values: tensor with shape (n, )
        channels: channel indices, shape (n, )
        counts: number of samples per channel
    Returns:
        mean for every channel up to the largest index, or zero for channels without samples
    """
    sums = values.new_zeros(counts.shape).index_add(0, channels, values)
    return sums / counts.clamp(min=1)


def _stratified_variance_channels(
    f_true: torch.Tensor,
    q_test: torch.Tensor,
    q_sample: torch.Tensor,
    channels: torch.Tensor,
) -> torch.Tensor:
    """
    Computes the stratified variance for multiple channels, see ``stratified_variance``. All
    channels are evaluated at once.

    Args:
        f_true: normalized integrand values
        q_test: estimated function/probability
        q_sample: sampling probability
        channels: channel indices
    Returns:
        computed stratified variance
    """
    counts = torch.bincount(channels)
    # normalize the integrand first, so that the result does not depend on its units
    abs_weights = f_true.detach().abs() / q_sample
    f_true = f_true / _channel_mean(abs_weights, channels, counts).sum()
    mean = _channel_mean(f_true / q_sample, channels, counts)
    sq = (f_true / q_test - mean.index_select(0, channels)) ** 2
    variance = _channel_mean(sq * q_test / q_sample, channels, counts)
    stddev = torch.sqrt(variance + dtype_epsilon(f_true))
    # only sum over the channels that contain samples
    return torch.where(counts > 0, stddev, 0.0).sum() ** 2


def stratified_variance(
    f_true: torch.Tensor,
    q_test: torch.Tensor,
    q_sample: torch.Tensor | None = None,
    channels: torch.Tensor | None = None,
):
    """
    Computes the stratified variance as introduced in [2311.01548] for two given sets of
    probabilities, ``f_true`` and ``q_test``. It uses importance sampling with a sampling
    probability specified by ``q_sample``.

    Args:
        f_true: normalized integrand values
        q_test: estimated function/probability
        q_sample: sampling probability
        channels: channel indices or None in the single-channel case
    Returns:
        computed stratified variance
    """
    if q_sample is None:
        q_sample = q_test
    if channels is None:
        abs_integral = torch.mean(f_true.detach().abs() / q_sample)
        return _variance(f_true / abs_integral, q_test, q_sample)

    return _stratified_variance_channels(f_true, q_test, q_sample, channels)


def stratified_variance_softclip(
    f_true: torch.Tensor,
    q_test: torch.Tensor,
    q_sample: torch.Tensor | None = None,
    channels: torch.Tensor | None = None,
    threshold: torch.Tensor = 30.0,
):
    """
    Computes the stratified variance as introduced in [2311.01548] for two given sets of
    probabilities, ``f_true`` and ``q_test``. It uses importance sampling with a sampling
    probability specified by ``q_sample``. A soft clipping function is applied to the
    sample weights.

    Args:
        f_true: normalized integrand values
        q_test: estimated function/probability
        q_sample: sampling probability
        channels: channel indices or None in the single-channel case
        threshold: approximate point of transition between linear and logarithmic behavior
    Returns:
        computed stratified variance
    """
    if q_sample is None:
        q_sample = q_test
    if channels is None:
        norm = torch.mean(f_true.detach().abs() / q_sample)
        f_true = softclip(f_true / q_sample / norm, threshold) * q_sample
        abs_integral = torch.mean(f_true.detach().abs() / q_sample)
        return _variance(f_true / abs_integral, q_test, q_sample)

    abs_weights = f_true.detach().abs() / q_sample
    norm = _channel_mean(abs_weights, channels, torch.bincount(channels))[channels]
    f_true = softclip(f_true / q_sample / norm, threshold) * q_sample * norm
    return _stratified_variance_channels(f_true, q_test, q_sample, channels)


@multi_channel_loss
def variance(
    f_true: torch.Tensor, q_test: torch.Tensor, q_sample: torch.Tensor
) -> torch.Tensor:
    """
    Computes the variance for two given sets of probabilities, ``f_true`` and ``q_test``,
    normalized by the squared absolute integral. It uses importance sampling with a sampling
    probability specified by ``q_sample``.

    Args:
        f_true: normalized integrand values
        q_test: estimated function/probability
        q_sample: sampling probability
        channels: channel indices or None in the single-channel case
    Returns:
        computed variance
    """
    abs_integral = torch.mean(f_true.detach().abs() / q_sample)
    # the variance is zero for channels without contributions
    abs_integral = abs_integral.clamp(min=torch.finfo(f_true.dtype).tiny)
    return _variance(f_true / abs_integral, q_test, q_sample)


def _variance(
    f_true: torch.Tensor,
    q_test: torch.Tensor,
    q_sample: torch.Tensor,
) -> torch.Tensor:
    """
    Computes the variance for two given sets of probabilities, ``f_true`` and ``q_test``. It uses
    importance sampling with a sampling probability specified by ``q_sample``.

    Args:
        f_true: normalized integrand values
        q_test: estimated function/probability
        q_sample: sampling probability
    Returns:
        computed variance
    """
    ratio = q_test / q_sample
    mean = torch.mean(f_true / q_sample)
    sq = (f_true / q_test - mean) ** 2
    return (
        torch.mean(sq * ratio)
        if len(f_true) > 0
        else torch.tensor(0.0, device=f_true.device, dtype=f_true.dtype)
    )


@multi_channel_loss
def kl_divergence(
    f_true: torch.Tensor, q_test: torch.Tensor, q_sample: torch.Tensor
) -> torch.Tensor:
    """
    Computes the Kullback-Leibler divergence for two given sets of probabilities, ``f_true`` and
    ``q_test``. It uses importance sampling, i.e. the estimator is divided by an additional factor
    of ``q_sample``.

    Args:
        f_true: normalized integrand values
        q_test: estimated function/probability
        q_sample: sampling probability
        channels: channel indices or None in the single-channel case
    Returns:
        computed KL divergence
    """
    f_true = f_true.detach().abs()
    f_true /= (f_true / q_sample).abs().mean()
    log_q = torch.log(q_test)
    log_f = torch.log(f_true + dtype_epsilon(f_true))
    return torch.mean(f_true / q_sample * (log_f - log_q))


@multi_channel_loss
def kl_divergence_softclip(
    f_true: torch.Tensor,
    q_test: torch.Tensor,
    q_sample: torch.Tensor,
    threshold: torch.Tensor = 30.0,
) -> torch.Tensor:
    """
    Computes the Kullback-Leibler divergence for two given sets of probabilities, ``f_true`` and
    ``q_test``. It uses importance sampling, i.e. the estimator is divided by an additional factor
    of ``q_sample``. A soft clipping function is applied to the sample weights.

    Args:
        f_true: normalized integrand values
        q_test: estimated function/probability
        q_sample: sampling probability
        channels: channel indices or None in the single-channel case
        threshold: approximate point of transition between linear and logarithmic behavior
    Returns:
        computed KL divergence
    """
    f_true = f_true.detach().abs()
    weight = f_true / q_sample
    weight /= weight.abs().mean()
    clipped_weight = softclip(weight, threshold)
    log_q = torch.log(q_test)
    log_f = torch.log(clipped_weight * q_sample + dtype_epsilon(f_true))
    return torch.mean(clipped_weight * (log_f - log_q))


@multi_channel_loss
def rkl_divergence(
    f_true: torch.Tensor, q_test: torch.Tensor, q_sample: torch.Tensor
) -> torch.Tensor:
    """
    Computes the reverse Kullback-Leibler divergence for two given sets of probabilities, ``f_true``
    and ``q_test``. It uses importance sampling, i.e. the estimator is divided by an additional
    factor of ``q_sample``.

    Args:
        f_true: normalized integrand values
        q_test: estimated function/probability
        q_sample: sampling probability
        channels: channel indices or None in the single-channel case
    Returns:
        computed KL divergence
    """
    f_true = f_true.detach().abs()
    f_true /= torch.mean(f_true / q_sample)
    ratio = q_test / q_sample
    log_q = torch.log(q_test)
    log_f = torch.log(f_true + dtype_epsilon(f_true))
    return torch.mean(ratio * (log_q - log_f))
