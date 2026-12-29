from functools import partial

import pytest
import torch
import torch.nn as nn
from torch._dynamo.utils import counters

import madnis.nn.compile
from madnis.nn import Flow, StackedMLP
from madnis.nn.compile import _compiled
from madnis.nn.mlp import optimal_chunk_size, split_into_chunks

CHANNELS = 5
DIMS_C = 2


class Subnet(nn.Linear):
    """Custom subnet that does not depend on the channel"""

    def forward(self, x, channel=None):
        return super().forward(x)


FLOWS = {
    "single_channel": dict(channels=None),
    "multi_channel": dict(channels=CHANNELS),
    "conditional": dict(channels=CHANNELS, dims_c=DIMS_C),
    "gaussian": dict(channels=CHANNELS, uniform_latent=False),
    "one_dim": dict(channels=CHANNELS, dims_in=1),
    "custom_subnet": dict(channels=CHANNELS, subnet_constructor=Subnet),
}

# first two entries: static and dynamic shapes. Then changing batch size, unequal, single-sample and
# empty channels, nearly empty and empty batches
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


def make_flows(**kwargs):
    kwargs = dict(dims_in=3, units=8, layers=2, bins=4) | kwargs
    torch.manual_seed(0)
    flow = Flow(**kwargs).double()
    with torch.no_grad():
        for param in flow.parameters():
            param.add_(0.2 * torch.randn_like(param))
    compiled = Flow(**kwargs, compile=True).double()
    compiled.load_state_dict(flow.state_dict())
    return flow, compiled


def evaluate(flow, sizes, seed):
    """Evaluates the flow in both directions and returns results and gradients"""
    torch.manual_seed(seed)
    n = sum(sizes)
    x = torch.rand(n, flow.dims_in, dtype=torch.float64)
    c = torch.randn(n, flow.dims_c, dtype=torch.float64) if flow.dims_c > 0 else None
    channel = None
    if flow.channels is not None:
        channel = torch.repeat_interleave(torch.arange(CHANNELS), torch.tensor(sizes))
        channel = channel[torch.randperm(n)]
    flow.zero_grad()
    with torch.no_grad():
        y, jac = flow.transform(x, c=c, channel=channel, inverse=True)
    log_prob = flow.log_prob(y, c=c, channel=channel)
    log_prob.square().sum().backward()
    return y, jac, log_prob.detach(), *[p.grad.clone() for p in flow.parameters()]


def assert_same(flow, compiled, sizes, seed):
    for a, b in zip(evaluate(flow, sizes, seed), evaluate(compiled, sizes, seed)):
        torch.testing.assert_close(a, b, rtol=1e-8, atol=1e-10)


@pytest.fixture
def fast_compile(monkeypatch):
    """
    Use a backend with the same graphs and guards as the default one, but without the slow code
    generation, and start without previously compiled functions.
    """

    def setup(**kwargs):
        compile = partial(torch.compile, backend="aot_eager", **kwargs)
        monkeypatch.setattr(torch, "compile", compile)

    torch._dynamo.reset()
    _compiled.cache_clear()
    yield setup
    torch._dynamo.reset()
    _compiled.cache_clear()


@pytest.mark.parametrize("name", FLOWS)
def test_no_recompilation(name, fast_compile):
    # fullgraph=True raises an error if a block can not be compiled as a whole
    fast_compile(fullgraph=True)
    flow, compiled = make_flows(**FLOWS[name])
    assert_same(flow, compiled, CHANNEL_SIZES[0], 0)
    graphs = counters["stats"]["unique_graphs"]
    assert graphs > 0
    for i, sizes in enumerate(CHANNEL_SIZES[1:], start=1):
        assert_same(flow, compiled, sizes, i)
    assert counters["stats"]["unique_graphs"] == graphs


def test_recompile_limit(fast_compile, monkeypatch):
    # many different flows in one process can reach the limit. The results have to stay correct
    monkeypatch.setattr(madnis.nn.compile, "RECOMPILE_LIMIT", 2)
    fast_compile()
    with torch._dynamo.config.patch(cache_size_limit=2):
        for channels in range(CHANNELS, CHANNELS + 3):
            flow, compiled = make_flows(channels=channels)
            assert_same(flow, compiled, CHANNEL_SIZES[0], 0)


def test_older_torch_version(fast_compile, monkeypatch):
    # older versions do not have the argument recompile_limit
    fast_compile()
    compile_new = torch.compile

    def compile_old(func, **kwargs):
        if "recompile_limit" in kwargs:
            raise TypeError("unexpected keyword argument")
        return compile_new(func, **kwargs)

    monkeypatch.setattr(torch, "compile", compile_old)
    config = torch._dynamo.config
    with config.patch(cache_size_limit=8):
        flow, compiled = make_flows(channels=CHANNELS)
        assert_same(flow, compiled, CHANNEL_SIZES[0], 0)
        assert config.cache_size_limit == madnis.nn.compile.RECOMPILE_LIMIT


@pytest.mark.parametrize("sizes", CHANNEL_SIZES)
@pytest.mark.parametrize("chunk_size", [1, 8, 1024])
def test_chunk_size(sizes, chunk_size):
    # the result does not depend on the chunk size
    flow, _ = make_flows(channels=CHANNELS)
    flow_chunks, _ = make_flows(channels=CHANNELS, chunk_size=chunk_size)
    assert_same(flow, flow_chunks, sizes, 0)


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
