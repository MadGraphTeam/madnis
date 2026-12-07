"""Tests for the loss functions"""

from functools import partial

import pytest
import torch

from madnis.integrator import (
    alpha_divergence,
    alpha_divergence_softclip,
    kl_divergence,
    kl_divergence_softclip,
    log_loss,
    multi_channel_loss,
    renyi_divergence,
    renyi_divergence_softclip,
    rkl_divergence,
    stratified_variance,
    stratified_variance_softclip,
    variance,
)

ALL_LOSSES = [
    variance,
    stratified_variance,
    stratified_variance_softclip,
    kl_divergence,
    kl_divergence_softclip,
    rkl_divergence,
    renyi_divergence,
    renyi_divergence_softclip,
    alpha_divergence,
    alpha_divergence_softclip,
]


def samples(n: int = 10000, seed: int = 0):
    """integrand values and sampling probabilities for a non-trivial importance sampling"""
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(n, generator=gen, dtype=torch.float64)
    f = 3 * x**2 + 0.5  # integral 1.5 on [0, 1]
    q = (
        0.5 + x
    )  # normalized density on [0, 1], sampled with x as importance weight below
    return f, q


@pytest.mark.parametrize("loss", ALL_LOSSES, ids=lambda loss: loss.__name__)
def test_loss_minimal_for_perfect_density(loss):
    """all losses vanish if the density is proportional to the integrand"""
    f, _ = samples()
    q = f / 1.5
    # the soft-clipped KL weights are not renormalized after clipping, which shifts the
    # loss by a small constant of order 1 / threshold^2
    atol = 1e-3 if loss is kl_divergence_softclip else 1e-12
    torch.testing.assert_close(
        loss(f, q, q), torch.tensor(0.0, dtype=torch.float64), atol=atol, rtol=0
    )


@pytest.mark.parametrize("loss", ALL_LOSSES, ids=lambda loss: loss.__name__)
def test_loss_positive_and_differentiable(loss):
    f, q = samples()
    q_test = q.clone().requires_grad_()
    value = loss(f, q_test, q)
    value.backward()
    assert value.item() > 0
    assert torch.isfinite(q_test.grad).all()
    assert q_test.grad.abs().sum() > 0


def test_variance_is_relative_variance_of_weights():
    f, q = samples()
    weights = f / q
    expected = weights.var(unbiased=False) / weights.mean() ** 2
    torch.testing.assert_close(variance(f, q, q), expected, rtol=1e-6, atol=0)
    torch.testing.assert_close(
        stratified_variance(f, q, q), expected, rtol=1e-6, atol=0
    )


def test_kl_divergence_value():
    """for q_test = q_sample, the loss is the KL divergence of the normalized integrand"""
    f, q = samples()
    p = f / (f / q).mean()
    expected = (p / q * (p / q).log()).mean()
    torch.testing.assert_close(kl_divergence(f, q, q), expected)


def test_kl_softclip_threshold():
    f, q = samples()
    torch.testing.assert_close(
        kl_divergence_softclip(f, q, q, threshold=1e6), kl_divergence(f, q, q)
    )
    assert kl_divergence_softclip(f, q, q, threshold=0.1) != kl_divergence(f, q, q)


@pytest.mark.parametrize("multichannel", [False, True])
def test_stratified_variance_softclip_threshold(multichannel):
    f, q = samples()
    channels = torch.arange(len(f)) % 3 if multichannel else None
    torch.testing.assert_close(
        stratified_variance_softclip(f, q, q, channels, threshold=1e6),
        stratified_variance(f, q, q, channels),
    )


@pytest.mark.parametrize(
    "loss",
    [variance, kl_divergence, rkl_divergence, renyi_divergence, alpha_divergence],
)
def test_multi_channel_loss_sums_channels(loss):
    f, q = samples()
    channels = torch.arange(len(f)) % 3
    expected = sum(loss(f[channels == c], q[channels == c]) for c in range(3))
    torch.testing.assert_close(loss(f, q, q, channels), expected)


def test_multi_channel_loss_decorator_passes_kwargs():
    @multi_channel_loss
    def scaled_mean(f, q_test, q_sample, scale=1.0):
        return scale * (f / q_sample).mean()

    f, q = samples()
    channels = torch.arange(len(f)) % 2
    torch.testing.assert_close(
        scaled_mean(f, q, None, channels, scale=2.0),
        2.0 * sum((f / q)[channels == c].mean() for c in range(2)),
    )


def test_stratified_variance_multichannel():
    """(sum_c sigma_c / sum_c |I_c|)^2 with channel-wise standard deviations and integrals"""
    f, q = samples()
    channels = torch.arange(len(f)) % 3
    f = f * (1 + channels)  # different integrals per channel
    stddevs = torch.stack(
        [(f / q)[channels == c].var(unbiased=False).sqrt() for c in range(3)]
    )
    integrals = torch.stack([(f / q)[channels == c].mean() for c in range(3)])
    expected = (stddevs.sum() / integrals.sum()) ** 2
    torch.testing.assert_close(
        stratified_variance(f, q, q, channels), expected, rtol=1e-6, atol=0
    )


@pytest.mark.parametrize("loss", [stratified_variance, stratified_variance_softclip])
def test_stratified_losses_default_sampling_probability(loss):
    """without q_sample, the samples are assumed to follow q_test"""
    f, q = samples()
    channels = torch.arange(len(f)) % 2
    torch.testing.assert_close(loss(f, q), loss(f, q, q))
    torch.testing.assert_close(loss(f, q, None, channels), loss(f, q, q, channels))


def test_renyi_alpha_one_is_kl():
    f, q = samples()
    torch.testing.assert_close(
        renyi_divergence(f, q, q, alpha=1.0), kl_divergence(f, q, q)
    )
    torch.testing.assert_close(
        renyi_divergence(f, q, q, alpha=1.0 + 1e-4),
        kl_divergence(f, q, q),
        rtol=1e-3,
        atol=0,
    )


def test_renyi_alpha_two_is_log_variance():
    """for q_test = q_sample, D_2 = log(1 + relative variance of the weights)"""
    f, q = samples()
    torch.testing.assert_close(
        renyi_divergence(f, q, q, alpha=2.0), torch.log1p(variance(f, q, q))
    )


def test_renyi_large_alpha_is_log_max_weight():
    f, q = samples()
    weights = f / q
    expected = (weights.max() / weights.mean()).log()
    torch.testing.assert_close(
        renyi_divergence(f, q, q, alpha=1e4), expected, atol=2e-3, rtol=0
    )


def test_renyi_monotonic_in_alpha():
    f, q = samples()
    values = torch.stack(
        [renyi_divergence(f, q, q, alpha=a) for a in [0.5, 1.0, 1.5, 2.0, 4.0, 8.0]]
    )
    assert (values.diff() > 0).all()


@pytest.mark.parametrize("alpha", [1.0, 2.0, 4.0])
def test_renyi_gradient_is_weighted_likelihood_gradient(alpha):
    """d D_alpha / d log q_test = -(p / q_sample) w^(alpha - 1), self-normalized"""
    f, q = samples()
    q_sample = q
    q_test = (q * (1 + 0.1 * torch.linspace(-1, 1, len(q), dtype=q.dtype))).detach()
    log_q_test = q_test.log().requires_grad_()
    renyi_divergence(f, log_q_test.exp(), q_sample, alpha=alpha).backward()
    p = f / (f / q_sample).mean()
    weights = p / q_sample * (p / q_test) ** (alpha - 1)
    torch.testing.assert_close(log_q_test.grad, -weights / weights.sum())


def test_alpha_divergence_limits():
    """alpha = 0, 1, 2 give the reverse KL, KL and half the variance"""
    f, q = samples()
    torch.testing.assert_close(
        alpha_divergence(f, q, q, alpha=0.0), rkl_divergence(f, q, q)
    )
    torch.testing.assert_close(
        alpha_divergence(f, q, q, alpha=1.0), kl_divergence(f, q, q)
    )
    torch.testing.assert_close(
        alpha_divergence(f, q, q, alpha=2.0), variance(f, q, q) / 2
    )
    for alpha in [0.0, 1.0]:
        torch.testing.assert_close(
            alpha_divergence(f, q, q, alpha=alpha + 1e-4),
            alpha_divergence(f, q, q, alpha=alpha),
            rtol=1e-3,
            atol=0,
        )


def _shifted_test_density(q):
    return (q * (1 + 0.1 * torch.linspace(-1, 1, len(q), dtype=q.dtype))).detach()


def test_alpha_two_matches_variance_off_policy():
    """value and gradient equal half the variance loss, also for q_test != q_sample"""
    f, q = samples()
    q_test = _shifted_test_density(q)
    qa, qv = q_test.clone().requires_grad_(), q_test.clone().requires_grad_()
    loss_a, loss_v = alpha_divergence(f, qa, q, alpha=2.0), variance(f, qv, q)
    torch.testing.assert_close(loss_a, loss_v / 2)
    loss_a.backward()
    loss_v.backward()
    torch.testing.assert_close(qa.grad, qv.grad / 2)


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0, 2.0, 3.0])
def test_alpha_divergence_gradient(alpha):
    """d D_alpha / d log q_test = -(q_test / q_sample) (w^alpha - 1) / (alpha N)"""
    f, q = samples()
    q_test = _shifted_test_density(q)
    log_q_test = q_test.log().requires_grad_()
    alpha_divergence(f, log_q_test.exp(), q, alpha=alpha).backward()
    p = f / (f / q).mean()
    w = p / q_test
    if alpha == 0.0:
        expected = -(q_test / q) * w.log()
    else:
        expected = -(q_test / q) * (w**alpha - 1) / alpha
    torch.testing.assert_close(log_q_test.grad, expected / len(f))


@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.0, 3.0])
def test_alpha_divergence_gradient_vanishes_for_perfect_density(alpha):
    f, _ = samples()
    q = (f / 1.5).requires_grad_()
    alpha_divergence(f, q, q.detach(), alpha=alpha).backward()
    torch.testing.assert_close(q.grad, torch.zeros_like(q), atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    "loss",
    [alpha_divergence_softclip, renyi_divergence_softclip],
    ids=lambda l: l.__name__,
)
@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.0, 3.0])
@pytest.mark.parametrize("multichannel", [False, True])
def test_alpha_renyi_softclip_threshold(loss, alpha, multichannel):
    """a large threshold reproduces the unclipped loss, a small one changes it"""
    unclipped = {
        alpha_divergence_softclip: alpha_divergence,
        renyi_divergence_softclip: renyi_divergence,
    }[loss]
    f, q = samples()
    channels = torch.arange(len(f)) % 3 if multichannel else None
    torch.testing.assert_close(
        loss(f, q, q, channels, alpha=alpha, threshold=1e6),
        unclipped(f, q, q, channels, alpha=alpha),
    )
    assert loss(f, q, q, channels, alpha=alpha, threshold=0.1) != unclipped(
        f, q, q, channels, alpha=alpha
    )


def _outlier_gradient(loss, alpha, **kwargs):
    """gradient with respect to q_test for samples where the first weight is very large"""
    f, q = samples()
    f = f.clone()
    f[0] *= 1000
    q_test = q.clone().requires_grad_()
    loss(f, q_test, q, alpha=alpha, **kwargs).backward()
    return q_test.grad


@pytest.mark.parametrize(
    "loss, clipped_loss",
    [
        (alpha_divergence, alpha_divergence_softclip),
        (renyi_divergence, renyi_divergence_softclip),
    ],
    ids=["alpha_divergence", "renyi_divergence"],
)
@pytest.mark.parametrize("alpha", [2.0, 3.0])
def test_softclip_reduces_outlier_share(loss, clipped_loss, alpha):
    """soft clipping reduces the share of the gradient from a sample with a very large weight"""

    def share(grad):
        return grad[0].abs() / grad.abs().sum()

    share_unclipped = share(_outlier_gradient(loss, alpha))
    share_default = share(_outlier_gradient(clipped_loss, alpha))
    share_low = share(_outlier_gradient(clipped_loss, alpha, threshold=5.0))
    assert share_low < share_default < share_unclipped


@pytest.mark.parametrize("alpha", [2.0, 3.0])
def test_alpha_divergence_softclip_limits_gradient_norm(alpha):
    norm_unclipped = _outlier_gradient(alpha_divergence, alpha).norm()
    norm_clipped = _outlier_gradient(alpha_divergence_softclip, alpha).norm()
    assert norm_clipped < 0.1 * norm_unclipped


@pytest.mark.parametrize("multichannel", [False, True])
@pytest.mark.parametrize(
    "loss",
    [stratified_variance, partial(stratified_variance_softclip, threshold=5.0)],
    ids=["stratified_variance", "stratified_variance_softclip"],
)
def test_log_loss_value_and_gradient(loss, multichannel):
    """log_loss returns log(L) and its gradient is the gradient of L divided by L"""
    f, q = samples()
    channels = torch.arange(len(f)) % 3 if multichannel else None
    q_test = (q * (1 + 0.1 * torch.sin(7 * q))).requires_grad_()
    q_ref = q_test.detach().clone().requires_grad_()
    value = log_loss(loss)(f, q_test, q, channels)
    ref = loss(f, q_ref, q, channels)
    torch.testing.assert_close(value, torch.log(ref))
    value.backward()
    (ref / ref.detach()).backward()
    torch.testing.assert_close(q_test.grad, q_ref.grad)


def test_log_loss_passes_kwargs():
    """keyword arguments like alpha are passed on to the wrapped loss"""
    f, q = samples()
    q_test = q * (1 + 0.1 * torch.sin(7 * q))
    torch.testing.assert_close(
        log_loss(alpha_divergence)(f, q_test, q, alpha=3.0),
        torch.log(alpha_divergence(f, q_test, q, alpha=3.0)),
    )


@pytest.mark.parametrize("multichannel", [False, True])
def test_log_loss_offset_value_and_gradient(multichannel):
    """with an offset, log_loss returns log(offset + L) and divides the gradient by offset + L"""
    f, q = samples()
    channels = torch.arange(len(f)) % 3 if multichannel else None
    q_test = (q * (1 + 0.1 * torch.sin(7 * q))).requires_grad_()
    q_ref = q_test.detach().clone().requires_grad_()
    value = log_loss(stratified_variance, offset=1.0)(f, q_test, q, channels)
    ref = stratified_variance(f, q_ref, q, channels)
    torch.testing.assert_close(value, torch.log1p(ref))
    value.backward()
    (ref / (1.0 + ref.detach())).backward()
    torch.testing.assert_close(q_test.grad, q_ref.grad)


def test_log_loss_offset_one_is_renyi2():
    """log(1 + variance) equals the Rényi divergence of order 2 for one channel"""
    f, q = samples()
    q_test = q * (1 + 0.1 * torch.sin(7 * q))
    torch.testing.assert_close(
        log_loss(variance, offset=1.0)(f, q_test, q_test),
        renyi_divergence(f, q_test, q_test, alpha=2.0),
    )
