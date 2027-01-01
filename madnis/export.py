"""
Saves trained flows in a file for the interface in ``native/madnis.h``, which allows to sample from them
without python, and for the ``Sampler`` class.
"""

import os
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn

from .native.cpu import SPLINES, subnet_parameters, subnet_slope, subnet_units
from .nn.mlp import MLP

if TYPE_CHECKING:
    from .nn.flow import Flow


def export_sampler(
    path: str | os.PathLike,
    flow: "Flow",
    channel_probs: torch.Tensor | None = None,
    flow_channel: torch.Tensor | None = None,
    cwnet: nn.Module | None = None,
    active_channels: torch.Tensor | None = None,
):
    """
    Saves everything that is needed to sample from a trained flow.

    Args:
        path: name of the file
        flow: trained flow. It must have a uniform latent space, no mapping, and subnets of the type
            MLP or StackedMLP with (leaky) ReLU activation
        channel_probs: probabilities to select the channels, shape (channels, ). If None, they are
            uniform
        flow_channel: index of the flow channel for every channel, shape (channels, ). If None, every
            channel has its own flow
        cwnet: channel weight network of the type MLP with (leaky) ReLU activation, or None
        active_channels: mask of the channels that are used in the channel weights, shape
            (channels, ). If None, all channels are used
    """
    if type(flow).__name__ != "Flow":
        raise ValueError(f"{type(flow).__name__} is not supported, only Flow")
    slopes = {subnet_slope(subnet) for subnet in flow.subnets}
    if len(slopes) != 1 or None in slopes:
        raise ValueError("Only subnets with the default type and (leaky) ReLU are supported")
    if not flow.uniform_latent or flow.mapping is not None:
        raise ValueError("Flows with a Gaussian latent space or a mapping are not supported")
    cwnet_slope = 0.0
    if cwnet is not None:
        cwnet_slope = subnet_slope(cwnet) if type(cwnet) is MLP else None
        if cwnet_slope is None:
            raise ValueError("The channel weight network must be an MLP with (leaky) ReLU")

    flow_channels = flow.channels or 1
    n_channels = flow_channels if channel_probs is None else len(channel_probs)
    if channel_probs is None:
        channel_probs = torch.ones(n_channels)
    if flow_channel is None:
        flow_channel = torch.arange(n_channels)
    parameters = subnet_parameters(flow)
    half = len(parameters) // 2
    blocks, layers = len(flow.subnets), half // len(flow.subnets)
    cwnet_layers = [] if cwnet is None else list(cwnet.layers)[::2]

    with open(path, "wb") as file:

        def write(*arrays, dtype="<i8"):
            for array in arrays:
                if isinstance(array, torch.Tensor):
                    array = array.detach().cpu().numpy()
                file.write(np.asarray(array).astype(dtype).tobytes())

        file.write(b"MADNIS01")
        write([SPLINES[flow.spline], flow.bins, flow.dims_in, flow.dims_c, blocks, layers])
        write([flow_channels, n_channels, len(cwnet_layers)])
        write([*flow.spline_bounds, slopes.pop(), cwnet_slope], dtype="<f8")
        write(flow.block_order, flow.trafo_dims, subnet_units(flow, parameters))
        write(flow_channel)
        write(channel_probs, dtype="<f8")
        for weight, bias in zip(parameters[:half], parameters[half:]):
            write(weight, bias, dtype="<f8")
        if cwnet is not None:
            units = [layer.weight.shape[0] for layer in cwnet_layers]
            write([cwnet_layers[0].weight.shape[1], *units])
            write([1.0] * n_channels if active_channels is None else active_channels, dtype="<f8")
            for layer in cwnet_layers:
                write(layer.weight, layer.bias, dtype="<f8")
