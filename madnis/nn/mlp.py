import math
from collections.abc import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """
    Class implementing a standard fully-connected network.
    """

    def __init__(
        self,
        features_in: int,
        features_out: int,
        layers: int = 3,
        units: int = 32,
        activation: Callable[[], nn.Module] = nn.ReLU,
        layer_constructor: Callable[[int, int], nn.Module] = nn.Linear,
    ):
        """
        Args:
            features_in: number of input features
            features_out: number of output features
            layers: number of layers
            units: number of hidden nodes
            activation: function that builds a nn.Module used as activation function
            layer_constructor: function used to construct the network layers, given the number of
                input and output features
        """
        super().__init__()
        input_dim = features_in
        layer_list = []
        for i in range(layers - 1):
            layer_list.append(layer_constructor(input_dim, units))
            layer_list.append(activation())
            input_dim = units
        layer_list.append(layer_constructor(input_dim, features_out))
        nn.init.zeros_(layer_list[-1].weight)
        nn.init.zeros_(layer_list[-1].bias)
        self.layers = nn.Sequential(*layer_list)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Evaluates the network.

        Args:
            x: network input, shape (n, features_in)
        Returns:
            network output, shape (n, features_out)
        """
        return self.layers(x)


def optimal_chunk_size(channel_sizes: list[int], overhead: float) -> int:
    """
    Chooses the chunk size for ``split_into_chunks``. Small chunks require many copies of the network
    parameters, large chunks contain more padding.

    Args:
        channel_sizes: number of samples in each channel
        overhead: cost of an additional chunk, relative to the cost of an additional sample
    Returns:
        chunk size with the lowest cost, which is a power of two between 8 and 4096
    """
    chunk_sizes = 2 ** np.arange(3, 13)
    n_chunks = np.ceil(np.array(channel_sizes)[:, None] / chunk_sizes).sum(axis=0)
    return int(chunk_sizes[np.argmin(n_chunks * (chunk_sizes + overhead))])


def split_into_chunks(
    channel_sizes: list[int], chunk_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Splits up samples that are sorted by channel into chunks of equal size. Each chunk only contains
    samples from one channel, and the last chunk of every channel is padded.

    Args:
        channel_sizes: number of samples in each channel
        chunk_size: number of samples per chunk
        device: device of the returned tensors
    Returns:
        A tuple containing

          - sample index for every position in the chunks, shape (n_chunks, chunk_size). It is zero
            for the padding
          - position of every sample in the flattened array of chunks, shape (n, )
          - channel index of every chunk, shape (n_chunks, )
    """
    chunk_counts = [(size + chunk_size - 1) // chunk_size for size in channel_sizes]
    n, n_chunks = sum(channel_sizes), sum(chunk_counts)
    sizes = torch.tensor(channel_sizes, device=device)
    counts = torch.tensor(chunk_counts, device=device)
    padding = counts * chunk_size - sizes
    padding_before = torch.cumsum(padding, dim=0) - padding
    indices = torch.arange(n, device=device)
    slots = indices + torch.repeat_interleave(padding_before, sizes, output_size=n)
    samples = slots.new_zeros(n_chunks * chunk_size).index_copy(0, slots, indices)
    chunk_channels = torch.repeat_interleave(
        torch.arange(len(channel_sizes), device=device), counts, output_size=n_chunks
    )
    return samples.reshape((n_chunks, chunk_size)), slots, chunk_channels


class StackedMLP(nn.Module):
    """
    Builds multiple independent MLPs that can be efficiently evaluated in parallel.
    """

    def __init__(
        self,
        features_in: int,
        features_out: int,
        channels: int,
        layers: int,
        units: int,
        activation: Callable[[], nn.Module] = nn.ReLU,
        layer_constructor: Callable[[int, int], nn.Module] = nn.Linear,
    ):
        """
        Args:
            features_in: number of input features
            features_out: number of output features
            channels: number of channels
            layers: number of layers
            units: number of hidden nodes
            activation: function that builds a nn.Module used as activation function
            layer_constructor: function used to construct the network layers, given the number of
                input and output features
        """
        super().__init__()
        self.channels = channels
        self.activation = activation()
        self.features_out = features_out

        input_dim = features_in
        layer_dims = []
        for i in range(layers - 1):
            layer_dims.append((input_dim, units))
            input_dim = units
        layer_dims.append((input_dim, features_out))

        self.weights = nn.ParameterList(
            [torch.empty((channels, n_out, n_in)) for n_in, n_out in layer_dims]
        )
        self.biases = nn.ParameterList(
            [torch.empty((channels, n_out)) for n_in, n_out in layer_dims]
        )
        self.reset_parameters()

    def reset_parameters(self):
        """
        Initializes the network parameters. The parameters of the last layer are initialized to
        zero. Kaiming uniform initializiation is used for the other layers.
        """
        for ws, bs in zip(self.weights[:-1], self.biases[:-1]):
            for w, b in zip(ws, bs):
                nn.init.kaiming_uniform_(w, a=math.sqrt(5))
                fan_in, _ = nn.init._calculate_fan_in_and_fan_out(w)
                bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
                nn.init.uniform_(b, -bound, bound)
        nn.init.zeros_(self.weights[-1])
        nn.init.zeros_(self.biases[-1])

    def _forward_single(self, x: torch.Tensor, channel: int) -> torch.Tensor:
        """
        Evaluates the network for a single channel.

        Args:
            x: network input, shape (n, features_in)
            channel: channel index
        Returns:
            network output, shape (n, features_out)
        """
        if x.shape[0] == 0:
            return x.new_zeros((x.shape[0], self.features_out))
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            x = self.activation(F.linear(x, w[channel], b[channel]))
        return F.linear(x, self.weights[-1][channel], self.biases[-1][channel])

    def _forward_uniform(self, x: torch.Tensor) -> torch.Tensor:
        """
        Evaluates the network for equal numbers of samples in every channel.

        Args:
            x: network input, shape (n, features_in)
        Returns:
            network output, shape (n, features_out)
        """
        batch_size = x.shape[0]
        x = x.reshape(self.channels, batch_size // self.channels, x.shape[1])
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            x = self.activation(torch.baddbmm(b[:, None, :], x, w.transpose(1, 2)))
        w, b = self.weights[-1], self.biases[-1]
        return torch.baddbmm(b[:, None, :], x, w.transpose(1, 2)).reshape(
            batch_size, -1
        )

    def _forward_chunks(
        self, x: torch.Tensor, chunk_channels: torch.Tensor
    ) -> torch.Tensor:
        """
        Evaluates the network for chunks of samples, see ``split_into_chunks``.

        Args:
            x: network input, shape (n_chunks, chunk_size, features_in)
            chunk_channels: channel index of every chunk, shape (n_chunks, )
        Returns:
            network output, shape (n_chunks, chunk_size, features_out)
        """
        # older torch versions can not compile loops over a ParameterList
        for i in range(len(self.weights)):
            if i > 0:
                x = self.activation(x)
            w = self.weights[i].index_select(0, chunk_channels)
            b = self.biases[i].index_select(0, chunk_channels)
            x = torch.baddbmm(b[:, None, :], x, w.transpose(1, 2))
        return x

    def forward(
        self,
        x: torch.Tensor,
        channel: torch.Tensor | list[int] | int | None = None,
    ) -> torch.Tensor:
        """
        Evaluates the network.

        Args:
            x: network input, shape (n, features_in), or (n_chunks, chunk_size, features_in) if
                the channels are given as a tensor
            channel: encodes the channel of the samples. It must have one of the following types:

                - `Tensor`: integer tensor of shape (n_chunks, ), containing the channel index for
                  every chunk of samples;
                - `list`: list of integers, specifying the number of samples in each channel;
                - `int`: integer specifying a single channel containing all the samples;
                - `None`: all channels contain the same number of samples.
        Returns:
            network output, same shape as x except for the last dimension
        """
        if isinstance(channel, torch.Tensor):
            return self._forward_chunks(x, channel)
        elif isinstance(channel, list):
            return torch.cat(
                [
                    self._forward_single(xi, i)
                    for i, xi in enumerate(x.split(channel, dim=0))
                ],
                dim=0,
            )
        elif isinstance(channel, int):
            return self._forward_single(x, channel)
        else:
            return self._forward_uniform(x)
