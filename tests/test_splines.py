"""Tests for the rational quadratic spline transformations"""

import pytest
import torch

from madnis.nn import (
    Flow,
    affine_spline,
    quadratic_spline,
    rational_quadratic_spline,
    unconstrained_rational_quadratic_spline,
)
from madnis.nn.splines import softmax

BINS = 8


def random_spline_params(n: int, bins: int = BINS):
    gen = torch.Generator().manual_seed(42)
    widths = torch.randn((n, bins), generator=gen, dtype=torch.float64)
    heights = torch.randn((n, bins), generator=gen, dtype=torch.float64)
    derivatives = torch.randn((n, bins + 1), generator=gen, dtype=torch.float64)
    return widths, heights, derivatives


@pytest.mark.parametrize(
    "spline", [rational_quadratic_spline, unconstrained_rational_quadratic_spline]
)
def test_spline_inverse(spline):
    """the inverse spline undoes the spline and the log Jacobians add up to zero"""
    x = torch.rand(1000, dtype=torch.float64)
    params = random_spline_params(1000)
    y, log_jac = spline(x, *params)
    x_rec, log_jac_inv = spline(y, *params, inverse=True)
    torch.testing.assert_close(x_rec, x)
    torch.testing.assert_close(log_jac + log_jac_inv, torch.zeros_like(x))


@pytest.mark.parametrize(
    "spline", [rational_quadratic_spline, unconstrained_rational_quadratic_spline]
)
def test_spline_jacobian(spline):
    """the log Jacobian agrees with the derivative computed with autograd"""
    x = torch.rand(1000, dtype=torch.float64, requires_grad=True)
    params = random_spline_params(1000)
    y, log_jac = spline(x, *params)
    (grad,) = torch.autograd.grad(y.sum(), x)
    torch.testing.assert_close(log_jac, grad.log())


@pytest.mark.parametrize(
    "bounds", [(0.0, 1.0, 0.0, 1.0), (-2.0, 3.0, -1.0, 5.0)], ids=["unit", "shifted"]
)
def test_spline_maps_interval_monotonically(bounds):
    """the spline maps [left, right] monotonically onto [bottom, top]"""
    left, right, bottom, top = bounds
    n = 1001
    x = torch.linspace(left, right, n, dtype=torch.float64)
    # same spline parameters for all points to check monotonicity along x
    widths, heights, derivatives = (
        p[:1].expand(n, -1) for p in random_spline_params(1)
    )
    y, _ = rational_quadratic_spline(
        x, widths, heights, derivatives, left=left, right=right, bottom=bottom, top=top
    )
    torch.testing.assert_close(y[0], torch.tensor(bottom, dtype=torch.float64))
    torch.testing.assert_close(y[-1], torch.tensor(top, dtype=torch.float64))
    assert (y.diff() > 0).all()


def test_unconstrained_spline_outside_bounds():
    """points outside the bounds are mapped onto themselves with zero log Jacobian"""
    x = torch.tensor([-3.0, -0.5, 1.5, 7.0], dtype=torch.float64)
    params = random_spline_params(4)
    y, log_jac = unconstrained_rational_quadratic_spline(x, *params)
    torch.testing.assert_close(y, x)
    torch.testing.assert_close(log_jac, torch.zeros_like(x))


def test_softmax():
    """same result and gradient as in torch, without an overflow for large inputs"""
    gen = torch.Generator().manual_seed(42)
    x = 1000 * torch.randn((100, BINS), generator=gen)
    x[:50] /= 1000
    weight = torch.randn((100, BINS), generator=gen)
    results = []
    for function in (softmax, lambda x: torch.softmax(x, dim=-1)):
        x_grad = x.clone().requires_grad_()
        y = function(x_grad)
        (y * weight).sum().backward()
        results.append((y.detach(), x_grad.grad))
    torch.testing.assert_close(*results)
    # other devices use the implementation in torch
    assert softmax(x.to("meta")).shape == x.shape


SPLINES = {"quadratic": 2 * BINS + 1, "affine": BINS}


def evaluate_spline(spline, x, params, inverse=False, bounds=(0.0, 1.0)):
    if spline == "quadratic":
        params = params.split((BINS, BINS + 1), dim=-1)
        return quadratic_spline(x, *params, inverse, *bounds)
    return affine_spline(x, params, inverse, *bounds)


@pytest.mark.parametrize("bounds", [(0.0, 1.0), (-3.0, 5.0)])
@pytest.mark.parametrize("spline", SPLINES)
def test_other_splines(spline, bounds):
    """inverse, Jacobian and boundaries of the quadratic and affine splines"""
    gen = torch.Generator().manual_seed(42)
    params = torch.randn((1000, SPLINES[spline]), generator=gen, dtype=torch.float64)
    x = torch.rand(1000, generator=gen, dtype=torch.float64)
    x = bounds[0] + (bounds[1] - bounds[0]) * x
    x[:2] = torch.tensor(bounds)
    x.requires_grad_()
    y, log_jac = evaluate_spline(spline, x, params, False, bounds)
    x_inv, log_jac_inv = evaluate_spline(spline, y, params, True, bounds)
    torch.testing.assert_close(x_inv, x)
    torch.testing.assert_close(log_jac_inv, -log_jac)
    torch.testing.assert_close(y[:2], x[:2])
    (grad,) = torch.autograd.grad(y.sum(), x)
    # the gradient is zero for points on the boundary because they are clamped
    torch.testing.assert_close(grad[2:].log(), log_jac[2:])


def test_density_of_other_splines():
    """
    The density is linear and continuous for quadratic splines, and constant in bins of equal width
    for affine splines
    """
    gen = torch.Generator().manual_seed(42)
    x = torch.linspace(0, 1, 100 * BINS + 1, dtype=torch.float64)
    params = torch.randn(2 * BINS + 1, generator=gen, dtype=torch.float64)
    params = params.expand((len(x), -1))
    density = evaluate_spline("quadratic", x, params)[1].exp()
    assert density.diff().abs().max() < 0.1
    # the second derivative is zero, except around the bin edges
    assert (density.diff(n=2).abs() > 1e-10).sum() <= 2 * BINS
    density = evaluate_spline("affine", x, params[:, :BINS])[1].exp()
    in_bins = density[:-1].reshape((BINS, 100))
    torch.testing.assert_close(in_bins, in_bins[:, :1].expand((-1, 100)))


@pytest.mark.parametrize("spline", ["rqs", "quadratic", "affine"])
def test_init_with_grid(spline):
    """the density of the initialized flow is similar to the one of the VEGAS grid"""
    flow = Flow(2, spline=spline, bins=12).double()
    probability = torch.linspace(0, 1, 65, dtype=torch.float64)
    # density proportional to x^(-1/2) for the first and uniform for the second component
    flow.init_with_grid(torch.stack((probability**2, probability)))
    x = torch.rand((20000, 2), dtype=torch.float64)
    ratio = 0.5 * x[:, 0] ** (-0.5) / flow.prob(x).detach()
    assert ratio[x[:, 0] > 0.1].log().abs().max() < 0.3
    samples = flow.sample(20000, dtype=torch.float64).detach()
    assert abs(samples[:, 0].mean() - 1 / 3) < 0.02
    assert abs(samples[:, 1].mean() - 1 / 2) < 0.02


def test_rqs_inverse_precision():
    """steep splines have finite results in single precision, and the inverse is accurate"""
    torch.manual_seed(0)
    n, bins = 20000, 10
    params = 100 * torch.randn((n, 1, 3 * bins + 1))
    x = torch.rand((n, 1))
    results = []
    for dtype in (torch.float32, torch.float64):
        widths, heights, derivatives = params.to(dtype).split((bins, bins, bins + 1), dim=-1)
        y, logdet = unconstrained_rational_quadratic_spline(
            x.to(dtype), widths, heights, derivatives, inverse=True
        )
        assert y.isfinite().all() and logdet.isfinite().all()
        assert ((y >= 0) & (y <= 1)).all()
        results.append(y.double())
    assert (results[0] - results[1]).abs().mean() < 1e-7
