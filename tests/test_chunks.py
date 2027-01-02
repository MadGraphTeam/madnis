import pytest
import torch

from madnis.nn import Flow, StackedMLP
from madnis.nn.mlp import optimal_chunk_size, split_into_chunks

CHANNELS = 5

# unequal, single-sample and empty channels, nearly empty and empty batches
CHANNEL_SIZES = [
    [20, 30, 40, 50, 60],
    [40, 40, 40, 40, 40],
    [300, 3, 17, 90, 41],
    [50, 1, 20, 1, 9],
    [70, 0, 1, 33, 0],
    [0, 0, 500, 0, 0],
    [0, 1, 0, 0, 0],
    [0, 0, 0, 0, 0],
]


def evaluate(sizes, **kwargs):
    """Evaluates the same flow in both directions and returns results and gradients"""
    torch.manual_seed(0)
    flow = Flow(3, channels=CHANNELS, units=8, layers=2, bins=4, **kwargs).double()
    with torch.no_grad():
        for param in flow.parameters():
            param.add_(0.2 * torch.randn_like(param))
    n = sum(sizes)
    x = torch.rand(n, 3, dtype=torch.float64)
    channel = torch.repeat_interleave(torch.arange(CHANNELS), torch.tensor(sizes))
    channel = channel[torch.randperm(n)]
    with torch.no_grad():
        y, jac = flow.transform(x, channel=channel, inverse=True)
    log_prob = flow.log_prob(y, channel=channel)
    log_prob.square().sum().backward()
    return y, jac, log_prob.detach(), *[param.grad for param in flow.parameters()]


@pytest.mark.parametrize("sizes", CHANNEL_SIZES)
@pytest.mark.parametrize("chunk_size", [None, 1, 8, 1024])
def test_chunk_size(sizes, chunk_size):
    # the result of PyTorch does not depend on the chunk size, and the C++ kernels do not use it
    results = evaluate(sizes, native=False, chunk_size=chunk_size)
    for result, expected in zip(results, evaluate(sizes)):
        torch.testing.assert_close(result, expected, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("sizes", CHANNEL_SIZES)
def test_stacked_mlp_chunks(sizes):
    subnet = StackedMLP(3, 4, CHANNELS, layers=3, units=8).double()
    with torch.no_grad():
        subnet.weights[-1].normal_()
    x = torch.randn(sum(sizes), 3, dtype=torch.float64)
    samples, slots, chunk_channels = split_into_chunks(sizes, 16, x.device)
    y_chunks = subnet(x[samples], chunk_channels)
    assert y_chunks.shape == (len(chunk_channels), 16, 4)
    torch.testing.assert_close(y_chunks.flatten(0, 1)[slots], subnet(x, sizes))


@pytest.mark.parametrize(
    "sizes, overhead, expected",
    [
        ([4] * 100, 8, 8),
        ([64] * 32, 8, 64),
        ([70] * 32, 8, 16),
        ([70] * 32, 64, 128),
        ([1000] * 6, 64, 1024),
        ([8000] * 6, 8, 4096),
        ([0, 0, 0], 8, 8),
    ],
)
def test_optimal_chunk_size(sizes, overhead, expected):
    assert optimal_chunk_size(sizes, overhead) == expected
