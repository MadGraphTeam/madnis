"""Tests for the Integrand wrapper and the channel grouping"""

import warnings

import numpy as np
import pytest
import torch

from madnis.integrator import ChannelGrouping, Integrand, Integrator


def test_channel_grouping():
    # channels 2 and 3 are mapped onto channel 0, channel 4 onto channel 1
    grouping = ChannelGrouping([None, None, 0, 0, 1])
    assert [group.channel_indices for group in grouping.groups] == [[0, 2, 3], [1, 4]]
    assert [group.target_index for group in grouping.groups] == [0, 1]
    assert [channel.group.group_index for channel in grouping.channels] == [
        0,
        1,
        0,
        0,
        1,
    ]
    assert [channel.remapped for channel in grouping.channels] == [
        False,
        False,
        True,
        True,
        True,
    ]
    assert [channel.position_in_group for channel in grouping.channels] == [
        0,
        0,
        1,
        2,
        1,
    ]


def test_integrand_remap_channels():
    integrand = Integrand(
        lambda x, c: x[:, 0],
        input_dim=2,
        channel_count=5,
        channel_grouping=ChannelGrouping([None, None, 0, 0, 1]),
    )
    assert integrand.unique_channel_count() == 2
    assert integrand.remap_channels(3) == 0
    torch.testing.assert_close(
        integrand.remap_channels(torch.arange(5)), torch.tensor([0, 1, 0, 0, 1])
    )
    ungrouped = Integrand(lambda x, c: x[:, 0], input_dim=2, channel_count=5)
    assert ungrouped.unique_channel_count() == 5
    assert ungrouped.remap_channels(3) == 3


@pytest.mark.parametrize("remapped", [False, True])
@pytest.mark.parametrize("prior", [False, True])
def test_integrand_signatures(remapped, prior):
    """all supported function signatures are wrapped into (f, y, alpha)"""
    x = torch.rand((10, 2))
    channels = torch.randint(3, (10,))
    f = x.sum(dim=1)
    y = 2 * x
    alpha = torch.full((10, 3), 1 / 3)
    outputs = (f,) + ((y,) if remapped else ()) + ((alpha,) if prior else ())

    def function(x_in, c_in):
        return outputs[0] if len(outputs) == 1 else outputs

    integrand = Integrand(
        function,
        input_dim=2,
        channel_count=3,
        remapped_dim=2 if remapped else None,
        has_channel_weight_prior=prior,
    )
    f_out, y_out, alpha_out = integrand(x, channels)
    torch.testing.assert_close(f_out, f)
    assert (y_out is y) if remapped else (y_out is None)
    assert (alpha_out is alpha) if prior else (alpha_out is None)


def test_single_channel_integrand():
    integrand = Integrand(lambda x: x.prod(dim=1), input_dim=3)
    x = torch.rand((10, 3))
    f, y, alpha = integrand(x, None)
    torch.testing.assert_close(f, x.prod(dim=1))
    assert y is None and alpha is None


def test_integrand_bounds():
    """the integrand is mapped from the given bounds onto the unit hypercube"""
    integrand = Integrand(
        lambda x: x[:, 0] * x[:, 1], input_dim=2, bounds=[[1.0, 3.0], [-1.0, 0.0]]
    )
    torch.manual_seed(0)
    x = torch.rand((400000, 2), dtype=torch.float64)
    f, _, _ = integrand(x, None)
    # integral of x0 * x1 over [1, 3] x [-1, 0] = 4 * (-1/2) = -2
    assert f.mean().item() == pytest.approx(-2.0, rel=5e-3)


def test_update_active_channels_mask_passthrough():
    """the per-channel mask is passed to the callback unchanged"""
    received = []
    integrand = Integrand(
        lambda x, c: x[:, 0],
        input_dim=2,
        channel_count=5,
        channel_grouping=ChannelGrouping([None, None, 0, 0, 1]),
        update_active_channels_mask=received.append,
    )
    mask = torch.tensor([True, False, True, True, False])
    integrand.update_active_channels_mask(mask)
    torch.testing.assert_close(received[0], mask)


def test_integrand_bounds_with_discrete_dims():
    """bounds only apply to the continuous dimensions, discrete indices stay unchanged"""
    received = []

    def function(x):
        received.append(x)
        return x[:, 1]

    integrand = Integrand(
        function,
        input_dim=2,
        bounds=[[1.0, 3.0]],
        discrete_dims=[4],
        discrete_dims_position="first",
    )
    x = torch.tensor([[3.0, 0.5], [1.0, 0.0]])
    f, _, _ = integrand(x, None)
    torch.testing.assert_close(received[0], torch.tensor([[3.0, 2.0], [1.0, 1.0]]))
    torch.testing.assert_close(f, torch.tensor([4.0, 2.0]))


def test_integrand_bounds_wrong_length():
    with pytest.raises(ValueError, match="continuous dimensions"):
        Integrand(
            lambda x: x[:, 0], input_dim=2, bounds=[[0.0, 1.0]] * 2, discrete_dims=[3]
        )


def test_integrand_bounds_with_sampling_function():
    with pytest.raises(ValueError, match="function_includes_sampling"):
        Integrand(
            lambda c: None,
            input_dim=1,
            bounds=[[0.0, 2.0]],
            function_includes_sampling=True,
        )


def test_update_active_channels_mask_without_grouping():
    received = []
    integrand = Integrand(
        lambda x, c: x[:, 0],
        input_dim=2,
        channel_count=3,
        update_active_channels_mask=received.append,
    )
    mask = torch.tensor([True, False, True])
    integrand.update_active_channels_mask(mask)
    torch.testing.assert_close(received[0], mask)


def numpy_peak(x):
    assert isinstance(x, np.ndarray) and x.dtype == np.float64
    return np.exp(-10 * np.square(x - 0.4).sum(axis=1))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_numpy_function(dtype):
    """functions that need numpy arrays give the same results as functions in PyTorch"""

    def torch_peak(x):
        return torch.exp(-10 * (x - 0.4).square().sum(dim=1))

    integrals = []
    for function in (torch_peak, numpy_peak):
        torch.manual_seed(0)
        integrator = Integrator(function, dims=2, batch_size=100, dtype=dtype)
        integrator.train(20)
        integrals.append(integrator.integrate(1000))
    assert integrals[1] == pytest.approx(integrals[0], rel=1e-3)
    samples = integrator.sample(100)
    assert samples.func_vals.dtype == dtype
    torch.testing.assert_close(samples.func_vals, torch_peak(samples.x))


def test_numpy_function_with_all_features():
    calls, values = [], np.empty(10)

    def function(x, channel):
        calls.append(type(x))
        x, channel = np.asarray(x), np.asarray(channel)
        values[:] = x[:, 0] * (1 + channel)
        return values, x[:, :1], np.stack([x[:, 0], 1 - x[:, 0]], axis=1)

    integrand = Integrand(
        function,
        input_dim=2,
        channel_count=2,
        remapped_dim=1,
        has_channel_weight_prior=True,
        bounds=[[1, 3], [0, 1]],
    )
    channel = torch.randint(2, (10,))
    results = []
    for _ in range(3):
        x = torch.rand((10, 2), requires_grad=True)
        f, y, alpha = integrand(x, channel)
        x = 1 + 2 * x.detach()[:, 0]
        torch.testing.assert_close(f, 2 * x * (1 + channel))
        torch.testing.assert_close(y, x[:, None])
        torch.testing.assert_close(alpha, torch.stack([x, 1 - x], dim=1))
        results.append((f, f.clone()))
    # the function returns the same array in every call
    for f, copy in results:
        torch.testing.assert_close(f, copy)
    # it supports tensors, but returns arrays
    assert calls == [torch.Tensor] + 3 * [np.ndarray]


def test_numpy_function_that_accepts_tensors():
    """there are no warnings if numpy functions are used, also if they could be called with tensors"""
    integrand = Integrand(lambda x: np.exp(-x[:, 0]), input_dim=2)
    x = torch.rand((10, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(2):
            torch.testing.assert_close(integrand(x, None)[0], torch.exp(-x[:, 0]))


def test_error_in_torch_function():
    """an error is not hidden by the attempt to use numpy, and only happens in the first call"""
    calls = []

    def function(x):
        calls.append(type(x))
        if len(calls) != 3:
            raise ValueError(f"call {len(calls)}")
        return x[:, 0]

    integrand = Integrand(function, input_dim=2)
    x = torch.rand((10, 2))
    with pytest.raises(ValueError, match="call 1"):
        integrand(x, None)
    torch.testing.assert_close(integrand(x, None)[0], x[:, 0])
    with pytest.raises(ValueError, match="call 4"):
        integrand(x, None)
    assert calls == [torch.Tensor, np.ndarray, torch.Tensor, torch.Tensor]
