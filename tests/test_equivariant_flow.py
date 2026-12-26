"""Tests for the coupling flows with exact symmetry"""

import pytest
import torch

from madnis.integrator import Integrator
from madnis.nn import EquivariantFlow
from madnis.nn.equivariant import cube_to_normal

KINDS = [(a, b) for a in ("affine", "spline") for b in ("operators", "network")]


@pytest.fixture(autouse=True)
def double_precision():
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(1)
    yield
    torch.set_default_dtype(torch.float32)


def make(kind, particles=3, blocks=4):
    size = 0.05 if kind[1] == "network" else 0.01
    flow = EquivariantFlow(
        particles, blocks=blocks, transform=kind[0], conditioner=kind[1], units=16
    )
    with torch.no_grad():
        for p in flow.parameters():
            p.add_(size * torch.randn_like(p))
    return flow


def moved(x, particles, kind):
    """Applies a permutation, a rotation or a reflection to the variables and their partners"""
    halves = []
    for half in x.chunk(2, dim=1):
        g, s = half[:, :-1].reshape(len(x), particles, 3).clone(), half[:, -1:]
        if kind == "permutation":
            g = g.roll(1, dims=1)
        elif kind == "rotation":
            g[..., 1] = torch.remainder(g[..., 1] + 0.3, 1.0)
        else:
            g[..., 1] = torch.remainder(0.4 - g[..., 1], 1.0)
        halves += [g.flatten(1), s]
    return torch.cat(halves, dim=1)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("particles", [1, 2, 4])
def test_inverse(kind, particles):
    flow = make(kind, particles)
    x = 0.01 + 0.98 * torch.rand(200, flow.dims_in)
    z, jac = flow.transform(x)
    back, inverse_jac = flow.transform(z, inverse=True)
    assert torch.allclose(back, x, atol=1e-6)
    assert torch.allclose(jac, -inverse_jac, atol=1e-5)
    assert ((z >= 0) & (z <= 1)).all()


@pytest.mark.parametrize("kind", KINDS)
def test_jacobian(kind):
    flow = make(kind, 2)
    x = 0.05 + 0.9 * torch.rand(5, flow.dims_in)
    for point in x:
        matrix = torch.autograd.functional.jacobian(
            lambda y: flow.transform(y[None])[0][0], point
        )
        jac = flow.transform(point[None])[1][0]
        assert torch.isclose(torch.linalg.slogdet(matrix)[1], jac, atol=1e-7)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("symmetry", ["permutation", "rotation", "reflection"])
def test_symmetry(kind, symmetry):
    flow = make(kind)
    x = 0.01 + 0.98 * torch.rand(200, flow.dims_in)
    z, jac = flow.transform(x)
    z_moved, jac_moved = flow.transform(moved(x, 3, symmetry))
    assert torch.allclose(jac, jac_moved, atol=1e-8)
    difference = (z_moved - moved(z, 3, symmetry)).abs()
    assert torch.minimum(difference, 1 - difference).max() < 1e-8  # angles are periodic


@pytest.mark.parametrize("kind", KINDS)
def test_starts_uniform(kind):
    flow = EquivariantFlow(3, transform=kind[0], conditioner=kind[1])
    x = 0.01 + 0.98 * torch.rand(100, flow.dims_in)
    assert torch.allclose(flow.log_prob(x), torch.zeros(100), atol=1e-6)


@pytest.mark.parametrize("kind", KINDS)
def test_normalization(kind):
    flow, n = make(kind, 2), 20_000
    with torch.no_grad():
        x, prob = flow.sample(n, return_prob=True)
        # points at the border of the hypercube are rounded
        close = torch.isclose(flow.prob(x), prob, rtol=1e-3).double().mean()
    assert close > 0.999
    assert abs((1 / prob).mean() - 1) < 5 * (1 / prob).std() / n**0.5


@pytest.mark.parametrize("kind", KINDS)
def test_parameters_for_other_number_of_particles(kind):
    flow, other = (
        make(kind, 3),
        EquivariantFlow(4, blocks=4, transform=kind[0], conditioner=kind[1], units=16),
    )
    other.load_state_dict(flow.state_dict())
    assert torch.isfinite(other.log_prob(torch.rand(10, other.dims_in))).all()


def correlated(x):
    """Symmetric function of two particles with a correlation of their directions and scalars"""
    normal = cube_to_normal(x[:, :7], 2)
    a, b = normal[:, :3], normal[:, 3:6]
    return torch.exp(
        -0.6 * (a[:, :2] * b[:, :2]).sum(1) - 0.4 * (a[:, 2] - b[:, 2]) ** 2
    )


def test_training():
    """Affine layers learn the correlation, with unweighted batches from the buffer"""
    flow = EquivariantFlow(2, blocks=6)
    integrator = Integrator(
        correlated,
        dims=flow.dims_in,
        flow=flow,
        batch_size=512,
        buffer_capacity=20_000,
        buffered_steps=10,
        buffer_weight_limit=25,
        learning_rate=3e-3,
        grad_clip_threshold=0.01,
    )
    before = integrator.integration_metrics(20_000).rel_stddev
    integrator.train(330)
    metrics = integrator.integration_metrics(50_000)
    exact = correlated(torch.rand(1_000_000, flow.dims_in)).mean().item()
    assert metrics.rel_stddev < 0.4 * before
    assert abs(metrics.integral - exact) < 5 * metrics.error + 0.01 * exact


def test_refresh_keeps_variables():
    flow = make(KINDS[-1])
    x = torch.rand(10, flow.dims_in)
    new = flow.refresh(x)
    assert torch.equal(new[:, :10], x[:, :10]) and not torch.equal(
        new[:, 10:], x[:, 10:]
    )
