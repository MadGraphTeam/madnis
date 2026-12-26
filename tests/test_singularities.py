"""Tests for the mappings for integrable singularities and the functions to find them"""

import math

import pytest
import torch

from madnis.integrator import (
    Integrand,
    Integrator,
    VegasPreTraining,
    find_singularities,
    implicit_center,
    point_integrand,
    refine_center,
    stratified_variance,
    surfaces_integrand,
)
from madnis.nn import EndpointMap, Flow, SingularityMap

DTYPE = torch.float64


@pytest.fixture(autouse=True)
def double_precision():
    torch.manual_seed(0)
    torch.set_default_dtype(DTYPE)
    yield
    torch.set_default_dtype(torch.float32)


def numerical_log_det(mapping, z):
    z = z.clone().requires_grad_()
    x = mapping(z)
    rows = [
        torch.autograd.grad(x[:, i].sum(), z, retain_graph=True)[0]
        for i in range(x.shape[1])
    ]
    return torch.linalg.slogdet(torch.stack(rows, dim=1))[1]


def curve(x):
    return 0.5 + 0.7 * torch.sin(2 * math.pi * x[:, 0])


def assert_integral(weights, expected, sigmas=4):
    assert torch.all(weights.isfinite())
    error = weights.std() / math.sqrt(len(weights))
    # the additional tolerance is for constant weights
    assert abs(weights.mean() - expected) < sigmas * error + 1e-10


# ------------------------------------- EndpointMap -------------------------------------


@pytest.mark.parametrize("p", [0.3, 0.9, [[0.0, 0.3], [0.7, 0.0]]])
def test_endpoint_map_inverse(p):
    mapping = EndpointMap(2, p, trainable=False)
    # stay away from the upper edge, where 1-x is limited by the machine precision
    z = 0.01 + 0.8 * torch.rand((1000, 2))
    x, log_det = mapping(z, False)
    z_rec, log_det_inv = mapping(x, True)
    torch.testing.assert_close(z_rec, z)
    torch.testing.assert_close(log_det_inv, -log_det)
    expected = numerical_log_det(lambda z: mapping(z, False)[0], z)
    torch.testing.assert_close(log_det, expected)


def test_endpoint_map_edges():
    """tiny distances to the lower edge are resolved, and there are no infinite values"""
    mapping = EndpointMap(1, 0.95, trainable=False)
    z = torch.tensor([[0.0], [1e-300], [1e-2], [0.5], [1.0]])
    x, log_det = mapping(z, False)
    assert torch.all(x > 0) and torch.all(x < 1)
    assert x[2] < 1e-30
    assert torch.all(log_det.isfinite())
    for edge in (0.0, 1.0):
        z, log_det = mapping(torch.tensor([[edge]]), True)
        assert torch.all(z.isfinite()) and torch.all(log_det.isfinite())


def test_endpoint_map_density():
    """the identity flow with the mapping has the density of the exponents"""
    p = [[0.6, 0.0], [0.0, 0.3]]
    flow = Flow(2, mapping=EndpointMap(2, p, trainable=False))
    with torch.no_grad():
        x, prob = flow.sample(10000, return_prob=True)
        torch.testing.assert_close(prob, flow.prob(x), rtol=1e-4, atol=0)
    expected = 0.4 * x[:, 0] ** -0.6 * 0.7 * (1 - x[:, 1]) ** -0.3
    torch.testing.assert_close(prob, expected, rtol=1e-4, atol=0)


def test_endpoint_map_invalid_exponents():
    for p, trainable in ((1.0, False), (-0.1, False), (0.0, True)):
        with pytest.raises(ValueError, match="exponents"):
            EndpointMap(2, p, trainable=trainable)


def test_endpoint_map_training():
    """the exponents are trained with the flow, without information about the singularities"""

    def integrand(x):
        return 0.2 * x[:, 0] ** -0.8 * 0.5 * (1 - x[:, 1]) ** -0.5

    mapping = EndpointMap(2)
    torch.testing.assert_close(mapping.exponents(), torch.full((2, 2), 0.5))
    integrator = Integrator(integrand, dims=2, flow_kwargs={"mapping": mapping})
    integrator.train(300)
    p = mapping.exponents()
    assert abs(p[0, 0] - 0.8) < 0.1
    assert abs(p[1, 1] - 0.5) < 0.1
    assert p[0, 1] < 0.35 and p[1, 0] < 0.35
    assert_integral(integrator.sample(100000).weights, 1.0)


# ------------------------------------ SingularityMap -----------------------------------


@pytest.mark.parametrize("kind", ["power", "log"])
@pytest.mark.parametrize(
    "centers",
    [{0: 0.0}, {0: 1.0}, {0: 0.3, 1: 0.6}, {1: curve}, {0: 0.0, 1: curve}],
    ids=["lower", "upper", "point", "curve", "chain"],
)
def test_singularity_map(kind, centers):
    mapping = SingularityMap(centers, p=0.6, kind=kind)
    z = torch.rand((2000, 2))
    x, distances, log_det = mapping.generate(z)
    assert torch.all((x >= 0) & (x <= 1))
    assert distances.shape == (2000, len(centers))
    torch.testing.assert_close(mapping.log_prob(x, distances), -log_det)
    # points close to the singularity are affected by the precision of x
    away = distances.abs().min(dim=1).values > 1e-3
    assert away.sum() > 500
    x, z, log_det = x[away], z[away], log_det[away]
    torch.testing.assert_close(mapping.log_prob(x), -log_det)
    expected = numerical_log_det(lambda z: mapping.generate(z)[0], z)
    torch.testing.assert_close(log_det, expected)


def test_singularity_map_invalid_kind():
    with pytest.raises(ValueError, match="kind"):
        SingularityMap({0: 0.5}, kind="linear")


@pytest.mark.parametrize("kind", ["power", "log"])
def test_wrap(kind):
    """bounded weights and the correct integral with and without the distances"""
    a, c = 0.7, 0.3
    expected = (c ** (1 - a) + (1 - c) ** (1 - a)) / (1 - a)
    mapping = SingularityMap({1: c}, p=a, kind=kind)
    z = torch.rand((200000, 2))
    weights = mapping.wrap(lambda x, u: u[:, 0].abs() ** -a)(z)
    assert_integral(weights, expected)
    assert weights.max() < 10 * weights.mean()
    extrapolated = mapping.wrap(lambda x: (x[:, 1] - c).abs() ** -a, exponents=[a])(z)
    torch.testing.assert_close(extrapolated, weights, rtol=1e-6, atol=0)


# --------------------------------- several singularities --------------------------------


def test_surfaces_integrand():
    def integrand(x, u):
        return (u.abs() ** -0.7).sum(dim=1)

    mappings = [
        SingularityMap({1: lambda x: x[:, 0]}, p=0.7),
        SingularityMap({1: lambda x: 1 - x[:, 0]}, p=0.7),
    ]
    integrand = surfaces_integrand(integrand, mappings, dims=2)
    z = torch.rand((200000, 2))
    channels = torch.arange(2).repeat(100000)
    f, x, alphas = integrand(z, channels)
    torch.testing.assert_close(alphas.sum(dim=1), torch.ones(200000))
    weights = 2 * f * alphas.gather(1, channels[:, None])[:, 0]
    assert_integral(weights, 4 / (0.3 * 1.3))
    assert weights.max() < 10 * weights.mean()
    # the channel weights are compatible with the multi-channel training
    integrator = Integrator(integrand, loss=stratified_variance)
    integrator.train(2)


@pytest.mark.parametrize("exponent", [1.0, 2.0, 2.6])
def test_point_integrand(exponent):
    position = [0.5, 0.5, 0.5]

    def integrand(x, u):
        assert torch.all((x >= 0) & (x <= 1))
        return u.square().sum(dim=1) ** (-exponent / 2)

    n = 120000
    f, x, alphas = point_integrand(integrand, position, exponent)(
        torch.rand((n, 3)), torch.arange(6).repeat(n // 6)
    )
    assert torch.all(f.isfinite())
    # The integral is the one over a face in polar coordinates, 3 / (3 - a) * int |y|^-a with
    # y = (1/2, y_2, y_3), computed with a midpoint rule
    grid = (torch.arange(400) + 0.5) / 400 - 0.5
    r = (0.25 + grid[:, None] ** 2 + grid[None, :] ** 2).sqrt()
    expected = 3 / (3 - exponent) * (r**-exponent).mean()
    assert_integral(6 * f, expected)
    assert f.max() < 10 * f.mean()


# --------------------------------- finding singularities --------------------------------


def test_find_singularities():
    c = 1 / math.sqrt(7)

    def integrand(x):
        f = x[:, 0] ** -0.9 * (1 - x[:, 0]) ** -0.5 * (x[:, 1] - c).abs() ** -0.7
        return f * torch.exp(-x[:, 2]) * (x[:, 2] < 0.9)

    result = find_singularities(integrand, dims=3)
    assert [s.dim for s in result] == [0, 0, 1]
    assert result[0].position == 0.0 and abs(result[0].exponent - 0.9) < 1e-3
    assert result[1].position == 1.0 and abs(result[1].exponent - 0.5) < 1e-3
    assert abs(result[2].position - c) < 1e-14
    assert abs(result[2].exponent - 0.7) < 1e-3
    assert all(s.fixed for s in result)


def test_find_singular_surface():
    def center(x):
        return 0.5 + 0.3 * x[:, 0]

    def integrand(x):
        return (x[:, 1] - center(x)).abs() ** -0.7

    (result,) = find_singularities(integrand, dims=2, lines=50, search_dims=[1])
    assert result.dim == 1 and not result.fixed
    assert abs(result.exponent - 0.7) < 1e-3
    torch.testing.assert_close(result.points[:, 1], center(result.points))


def test_find_singularities_regular():
    assert find_singularities(lambda x: 1 + x.sum(dim=1), dims=2) == []
    with pytest.raises(ValueError, match="zero"):
        find_singularities(lambda x: torch.zeros(len(x)), dims=2)


def test_implicit_center():
    # quarter circle, which is only crossed for x_0 < 0.8
    center = implicit_center(lambda x: x.square().sum(dim=1) - 0.64, dim=1)
    x = torch.rand((1000, 2))
    crossing = x[:, 0] < 0.8
    expected = (0.64 - x[:, 0] ** 2).clamp(min=0).sqrt()
    torch.testing.assert_close(center(x)[crossing], expected[crossing])
    assert torch.all(center(x)[~crossing] == 0)


def test_refine_center():
    def exact(x):
        return 0.5 + 0.3 * torch.sin(2 * math.pi * x[:, 0])

    def integrand(x):
        distance = (x[:, 1] - exact(x)).abs()
        return distance**-0.7 * torch.exp(-x[:, 0] + x[:, 1])

    def approximate(x):
        return exact(x) + 5e-2 * torch.cos(7 * x[:, 0])

    x = torch.rand((1000, 2))
    center = refine_center(integrand, approximate, dim=1, exponent=0.7)
    assert (center(x) - exact(x)).abs().max() < 1e-8
    # the position only depends on the other variables
    other = torch.stack((x[:, 0], torch.rand(1000)), dim=1)
    assert torch.equal(center(x), center(other))
    # constant integrands do not change the position
    center = refine_center(lambda x: torch.ones(len(x)), approximate, 1, 0.7)
    torch.testing.assert_close(center(x), approximate(x))
    # an integrand without a value keeps the position
    center = refine_center(lambda x: torch.zeros(len(x)), approximate, 1, 0.7)
    assert torch.equal(center(x), approximate(x))


@pytest.mark.parametrize("multichannel", [False, True])
def test_vegas_initialization(multichannel):
    """VEGAS bins have the correct probability after the initialization with an EndpointMap"""
    if multichannel:
        integrand = Integrand(
            lambda x, c: 0.2 * x[:, 0] ** -0.8, input_dim=2, channel_count=2
        )
    else:
        integrand = Integrand(lambda x: 0.2 * x[:, 0] ** -0.8, input_dim=2)
    mapping = EndpointMap(2, 0.8, trainable=False)
    integrator = Integrator(integrand, flow_kwargs={"mapping": mapping, "bins": 16})
    vegas = VegasPreTraining(integrator, bins=16)
    vegas.train([20000] * 5)
    vegas.initialize_integrator()
    channel = 1 if multichannel else None
    with torch.no_grad():
        x = integrator.flow.sample(100000, channel=channel)
    edges = vegas.grids.grid[-1, 0]
    fraction = torch.histogram(x[:, 0], edges).hist / len(x)
    torch.testing.assert_close(fraction, torch.full((16,), 1 / 16), rtol=0.1, atol=0)


def test_channel_wise_endpoint_maps():
    """every channel has its own singularity, and the trained exponents follow it"""
    exponents = torch.tensor([0.0, 0.8])

    def function(x, c):
        a = exponents[c]
        return (1 - a) * x[:, 0] ** -a, torch.full((len(x), 2), 0.5)

    integrand = Integrand(
        function, input_dim=2, channel_count=2, has_channel_weight_prior=True
    )
    integrator = Integrator(
        integrand,
        flow_kwargs={"mapping": [EndpointMap(2, 0.5) for _ in range(2)], "bins": 16},
        # the channels have different integrands, so their weights must be fixed
        train_channel_weights=False,
    )
    vegas = VegasPreTraining(integrator, bins=16)
    vegas.train([20000] * 5)
    vegas.initialize_integrator()
    with torch.no_grad():
        for channel in range(2):
            x = integrator.flow.sample(100000, channel=channel)
            fraction = torch.histogram(
                x[:, 0], vegas.grids.grid[channel, 0]
            ).hist / len(x)
            torch.testing.assert_close(
                fraction, torch.full((16,), 1 / 16), rtol=0.1, atol=0
            )
    integrator.train(200)
    regular, singular = [
        mapping.exponents()[0, 0].item() for mapping in integrator.flow.mapping
    ]
    assert regular < 0.6 < singular
    metrics = integrator.integration_metrics(10000)
    assert abs(metrics.integral - 1) < 5 * metrics.error


def test_vegas_initialization_warning():
    integrator = Integrator(
        lambda x: x[:, 0], dims=2, flow_kwargs={"mapping": lambda x, inverse: (x, 0.0)}
    )
    vegas = VegasPreTraining(integrator, bins=16)
    vegas.train([1000])
    with pytest.warns(UserWarning, match="mapping"):
        vegas.initialize_integrator()
