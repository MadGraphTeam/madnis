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


def _softclip_integrand(
    f_true: torch.Tensor, q_sample: torch.Tensor, threshold: float
) -> torch.Tensor:
    """
    Applies the soft clipping function to the sample weights ``f_true / q_sample``, normalized
    to a mean absolute value of one, and returns the corresponding clipped integrand values.
    The normalization is detached, gradients with respect to ``f_true`` are kept.
    """
    norm = torch.mean(f_true.detach().abs() / q_sample)
    return softclip(f_true / q_sample / norm, threshold) * q_sample * norm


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

        loss_tot = 0
        for channel in channels.unique():
            mask = channels == channel
            fi, qti, qsi = f_true[mask], q_test[mask], q_sample[mask]
            ni = mask.count_nonzero()
            # loss_tot += ni / q_sample.shape[0] * loss(fi, qti, qsi) if ni > 0 else 0.0
            loss_tot += loss(fi, qti, qsi, **kwargs) if ni > 0 else 0.0
        return loss_tot

    return wrapped_multi


def log_loss(loss: MultiChannelLoss, offset: float = 0.0) -> MultiChannelLoss:
    """
    Wraps a loss function such that the logarithm of its value, ``log(offset + loss)``, is used
    for the training. The minimum is unchanged, but the gradient is divided by
    ``offset + loss``. The gradient of the variance is proportional to the remaining standard
    deviation, so it shrinks during the training, while the second-moment estimate of the Adam
    optimizer keeps the large gradients of the first steps and the step size becomes small.
    The logarithm removes this effect. Use it only for losses that are positive and vanish for
    a perfect density, for example the (stratified) variance and the alpha-divergence with
    ``alpha > 1``.
      - ``offset = 0``: ``log(loss)``, the gradient is divided by the loss at every step
      - ``offset = 1`` with ``variance`` or ``stratified_variance``, which are normalized to the
        squared integral: ``log(1 + loss)``, the Rényi divergence of order 2 for a single
        channel. It behaves like ``log(loss)`` while the relative standard deviation is above
        one and like the loss itself once it is below one.

    Args:
        loss: loss function with the signature of a multi-channel loss
        offset: non-negative constant added to the loss before taking the logarithm
    Returns:
        loss function that returns ``log(offset + loss)``
    """

    @wraps(loss)
    def wrapped_log(*args, **kwargs) -> torch.Tensor:
        value = loss(*args, **kwargs) + offset
        return torch.log(value.clamp(min=torch.finfo(value.dtype).tiny))

    return wrapped_log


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
        return _variance(f_true, q_test, q_sample) / abs_integral.square()

    stddev_sum = 0
    abs_integral = 0
    for i in channels.unique():
        mask = channels == i
        fi, qti, qsi = f_true[mask], q_test[mask], q_sample[mask]
        stddev_sum += torch.sqrt(_variance(fi, qti, qsi) + dtype_epsilon(f_true))
        abs_integral += torch.mean(fi.detach().abs() / qsi)
    return (stddev_sum / abs_integral) ** 2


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
        f_true = _softclip_integrand(f_true, q_sample, threshold)
        abs_integral = torch.mean(f_true.detach().abs() / q_sample)
        return _variance(f_true, q_test, q_sample) / abs_integral.square()

    stddev_sum = 0
    abs_integral = 0
    for i in channels.unique():
        mask = channels == i
        fi, qti, qsi = f_true[mask], q_test[mask], q_sample[mask]
        fi = _softclip_integrand(fi, qsi, threshold)
        stddev_sum += torch.sqrt(_variance(fi, qti, qsi) + dtype_epsilon(f_true))
        abs_integral += torch.mean(fi.detach().abs() / qsi)
    return (stddev_sum / abs_integral) ** 2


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
    abs_integral = torch.mean(f_true.detach().abs() / q_sample) + dtype_epsilon(f_true)
    return _variance(f_true, q_test, q_sample) / abs_integral.square()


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
    f_true /= (f_true / q_sample).abs().mean()
    # the clipped weights are not normalized again, which shifts the loss by a small constant
    f_true = _softclip_integrand(f_true, q_sample, threshold)
    log_q = torch.log(q_test)
    log_f = torch.log(f_true + dtype_epsilon(f_true))
    return torch.mean(f_true / q_sample * (log_f - log_q))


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


@multi_channel_loss
def alpha_divergence(
    f_true: torch.Tensor,
    q_test: torch.Tensor,
    q_sample: torch.Tensor,
    alpha: float = 2.0,
) -> torch.Tensor:
    """
    Computes the alpha-divergence (Amari / Cressie-Read power divergence) between the normalized
    integrand ``p`` and the density ``q_test``,

        D_alpha(p || q_test) = E_{q_test}[w^alpha - 1 - alpha * (w - 1)] / (alpha * (alpha - 1)),

    with ``w = p / q_test``, using importance sampling with the sampling probability
    ``q_sample``. The gradient is a likelihood gradient with per-sample weights
    ``-(q_test / q_sample) * (w^alpha - 1) / alpha``, which vanish for a perfect density.

      - ``alpha = 0``: reverse KL divergence, same value as ``rkl_divergence`` for
        ``q_test = q_sample``
      - ``alpha = 1``: KL divergence, same value as ``kl_divergence`` for ``q_test = q_sample``
      - ``alpha = 2``: half of ``variance``, with identical gradients up to the factor 1/2

    Larger ``alpha`` puts more emphasis on large weights. For large ``alpha`` and float32, the
    power ``w^alpha`` can overflow early in the training, in that case use ``renyi_divergence``
    or ``alpha_divergence_softclip``. Use ``functools.partial(alpha_divergence, alpha=...)`` to
    pass it to the integrator. As in ``kl_divergence``, ``f_true`` is detached, so trainable
    channel weights receive no gradient.

    Args:
        f_true: normalized integrand values
        q_test: estimated function/probability
        q_sample: sampling probability
        channels: channel indices or None in the single-channel case
        alpha: order of the divergence
    Returns:
        computed alpha-divergence
    """
    return _alpha_divergence(f_true.detach().abs(), q_test, q_sample, alpha)


@multi_channel_loss
def alpha_divergence_softclip(
    f_true: torch.Tensor,
    q_test: torch.Tensor,
    q_sample: torch.Tensor,
    alpha: float = 2.0,
    threshold: float = 30.0,
) -> torch.Tensor:
    """
    Computes the alpha-divergence as in ``alpha_divergence``, after applying a soft clipping
    function to the sample weights ``f_true / q_sample``, normalized to mean one. This limits
    the gradient contribution of single samples with very large weights. Weights well below
    the threshold are not affected, so the minimum is unchanged once the weights are small.

    Args:
        f_true: normalized integrand values
        q_test: estimated function/probability
        q_sample: sampling probability
        channels: channel indices or None in the single-channel case
        alpha: order of the divergence
        threshold: approximate point of transition between linear and logarithmic behavior
    Returns:
        computed alpha-divergence
    """
    f_true = _softclip_integrand(f_true.detach().abs(), q_sample, threshold)
    return _alpha_divergence(f_true, q_test, q_sample, alpha)


def _alpha_divergence(
    f_true: torch.Tensor, q_test: torch.Tensor, q_sample: torch.Tensor, alpha: float
) -> torch.Tensor:
    """Implementation of ``alpha_divergence`` for detached, non-negative ``f_true``"""
    f_true = f_true / torch.mean(f_true / q_sample)
    ratio = q_test / q_sample
    w = f_true / q_test
    if abs(alpha) < 1e-6:
        log_w = torch.log(f_true + dtype_epsilon(f_true)) - torch.log(q_test)
        phi = w - 1.0 - log_w
    elif abs(alpha - 1.0) < 1e-6:
        log_w = torch.log(f_true + dtype_epsilon(f_true)) - torch.log(q_test)
        phi = w * log_w - w + 1.0
    else:
        phi = (w**alpha - 1.0 - alpha * (w - 1.0)) / (alpha * (alpha - 1.0))
    return torch.mean(ratio * phi)


@multi_channel_loss
def renyi_divergence(
    f_true: torch.Tensor,
    q_test: torch.Tensor,
    q_sample: torch.Tensor,
    alpha: float = 2.0,
) -> torch.Tensor:
    """
    Computes the Rényi divergence of order ``alpha`` between the normalized integrand ``p`` and
    the density ``q_test``,

        D_alpha(p || q_test) = 1 / (alpha - 1) * log E_{q_test}[w^alpha],  w = p / q_test,

    using importance sampling with the sampling probability ``q_sample`` and self-normalized
    weights. The gradient is a likelihood gradient with per-sample weights proportional to
    ``(p / q_sample) * w^(alpha - 1)``, so larger ``alpha`` puts more emphasis on large weights.

      - ``alpha = 1``: KL divergence, identical to ``kl_divergence``
      - ``alpha = 2``: ``log(1 + variance)``, same stationary points as ``variance``
      - ``alpha -> inf``: ``log`` of the maximum weight, i.e. ``-log`` of the unweighting
        efficiency

    It has the same stationary points as ``alpha_divergence`` of the same order. The log
    normalizes the gradient by ``E[w^alpha]``, which keeps it finite for large ``alpha``.

    Use ``functools.partial(renyi_divergence, alpha=...)`` to pass it to the integrator. As in
    ``kl_divergence``, ``f_true`` is detached, so trainable channel weights receive no gradient.
    A soft-clipped version is available as ``renyi_divergence_softclip``.

    Args:
        f_true: normalized integrand values
        q_test: estimated function/probability
        q_sample: sampling probability
        channels: channel indices or None in the single-channel case
        alpha: order of the divergence, must be positive
    Returns:
        computed Rényi divergence
    """
    return _renyi_divergence(f_true.detach().abs(), q_test, q_sample, alpha)


@multi_channel_loss
def renyi_divergence_softclip(
    f_true: torch.Tensor,
    q_test: torch.Tensor,
    q_sample: torch.Tensor,
    alpha: float = 2.0,
    threshold: float = 30.0,
) -> torch.Tensor:
    """
    Computes the Rényi divergence as in ``renyi_divergence``, after applying a soft clipping
    function to the sample weights ``f_true / q_sample``, normalized to mean one. This limits
    the gradient contribution of single samples with very large weights. Weights well below
    the threshold are not affected, so the minimum is unchanged once the weights are small.

    Args:
        f_true: normalized integrand values
        q_test: estimated function/probability
        q_sample: sampling probability
        channels: channel indices or None in the single-channel case
        alpha: order of the divergence, must be positive
        threshold: approximate point of transition between linear and logarithmic behavior
    Returns:
        computed Rényi divergence
    """
    f_true = _softclip_integrand(f_true.detach().abs(), q_sample, threshold)
    return _renyi_divergence(f_true, q_test, q_sample, alpha)


def _renyi_divergence(
    f_true: torch.Tensor, q_test: torch.Tensor, q_sample: torch.Tensor, alpha: float
) -> torch.Tensor:
    """Implementation of ``renyi_divergence`` for detached, non-negative ``f_true``"""
    f_true = f_true / torch.mean(f_true / q_sample)
    log_f = torch.log(f_true + dtype_epsilon(f_true))
    # measure change from the sampling density to p
    log_is = log_f - torch.log(q_sample)
    # weight of the current density, carries the gradient
    log_w = log_f - torch.log(q_test)
    if abs(alpha - 1.0) < 1e-6:
        return torch.sum(torch.softmax(log_is, dim=0) * log_w)
    return (
        torch.logsumexp(log_is + (alpha - 1.0) * log_w, dim=0)
        - torch.logsumexp(log_is, dim=0)
    ) / (alpha - 1.0)
