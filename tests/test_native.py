"""Tests that the native kernels give the same results as the PyTorch code"""

import ctypes
import itertools
import re
import shutil
import subprocess
import sys
from functools import cache
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import madnis.native.cpu
import madnis.native.cuda
from madnis.native import cpu_library, spline_transform_cpu, spline_transform_cuda
from madnis.native.cpu import _gemm
from madnis.native.cuda import compile_kernel, kernel_name, kernel_source
from madnis.nn import Flow
from madnis.nn.flow import SPLINE_PARAMS, spline_transform

CHANNELS = 5
# unequal, single-sample and empty channels, samples from only one channel, and an empty batch.
# Large channels are split up between threads
CHANNEL_SIZES = [
    [40, 40, 40, 40, 40],
    [2000, 3, 17, 90, 41],
    [70, 0, 1, 33, 0],
    [0, 0, 500, 0, 0],
    [0, 0, 0, 0, 0],
]
BOUNDS = [(0.0, 1.0, 1e-3, 1e-3, 1e-3), (-10.0, 10.0, 1e-3, 1e-3, 1e-3)]

needs_library = pytest.mark.skipif(
    cpu_library() is None, reason="madnis was installed without C++ kernels"
)


class Subnet(nn.Linear):
    """Custom subnet that does not depend on the channel"""

    def forward(self, x, channel=None):
        return super().forward(x)


class PowerMap(nn.Module):
    """Mapping with a trainable exponent"""

    def __init__(self, exponent):
        super().__init__()
        self.exponent = nn.Parameter(torch.tensor(exponent, dtype=torch.float64))

    def forward(self, x, inverse):
        power = self.exponent if inverse else 1 / self.exponent
        return x**power, (torch.log(power) + (power - 1) * torch.log(x)).sum(dim=1)


def make_flows(dtype=torch.float64, **kwargs):
    """Returns the same flow with and without native kernels"""
    kwargs = dict(dims_in=3, units=12, layers=3, bins=6) | kwargs
    flows = []
    for native in (False, True):
        torch.manual_seed(0)
        flow = Flow(**kwargs, native=native).to(dtype)
        with torch.no_grad():
            for param in flow.subnets.parameters():
                param.add_(0.3 * torch.randn_like(param))
        flows.append(flow)
    return flows


def random_input(flow, n, dtype=torch.float64):
    x = torch.rand((n, flow.dims_in), dtype=dtype)
    if not flow.uniform_latent:
        x = 24 * x - 12  # including points outside of the spline boundaries
    c = torch.randn((n, flow.dims_c), dtype=dtype) if flow.dims_c > 0 else None
    return x, c


def evaluate(flow, x, c, channel, inverse):
    """Evaluates the flow and returns results and all gradients"""
    inputs = [t.clone().requires_grad_() for t in (x, c) if t is not None]
    x, c = inputs if len(inputs) == 2 else (inputs[0], None)
    y, jac = flow.transform(x, c=c, channel=channel, inverse=inverse)
    generator = torch.Generator().manual_seed(1)
    weights = [
        torch.randn(t.shape, generator=generator, dtype=t.dtype) for t in (y, jac)
    ]
    loss = (y * weights[0]).sum() + (jac * weights[1]).sum()
    return y, jac, *torch.autograd.grad(loss, [*inputs, *flow.parameters()])


def assert_same_results(flows, x, c, channel, rtol=1e-7):
    for inverse in (False, True):
        results = [evaluate(flow, x, c, channel, inverse) for flow in flows]
        for expected, result in zip(*results):
            atol = rtol * max(1.0, expected.abs().max().item() if len(x) > 0 else 0.0)
            torch.testing.assert_close(result, expected, rtol=0.0, atol=atol)


FLOWS = {
    "one_dim": dict(dims_in=1),
    "two_dims": dict(dims_in=2),
    "conditional": dict(dims_c=2),
    "one_dim_conditional": dict(dims_in=1, dims_c=3),
    "gaussian": dict(uniform_latent=False),
    "large_subnet": dict(dims_in=5, units=70, bins=11),
    "one_layer": dict(layers=1),
    "leaky_relu": dict(activation=nn.LeakyReLU),
    # only the splines are evaluated with C++
    "elu": dict(activation=nn.ELU),
    "custom_subnet": dict(subnet_constructor=Subnet),
    "random_masks": dict(dims_in=6, permutations="random", blocks=4),
}


@needs_library
@pytest.mark.parametrize("spline", SPLINE_PARAMS)
@pytest.mark.parametrize("channels", [None, CHANNELS])
@pytest.mark.parametrize("name", FLOWS)
def test_flow(name, channels, spline):
    flows = make_flows(channels=channels, spline=spline, **FLOWS[name])
    x, c = random_input(flows[0], 700)
    channel = None if channels is None else torch.randint(0, CHANNELS, (700,))
    expected = "spline" if name in ("elu", "custom_subnet") else "flow"
    assert flows[0]._native_kernels(x, c) is None
    assert flows[1]._native_kernels(x, c) == expected
    assert_same_results(flows, x, c, channel)


@needs_library
@pytest.mark.parametrize("sizes", CHANNEL_SIZES)
def test_channel_sizes(sizes):
    flows = make_flows(channels=CHANNELS, dims_c=1)
    x, c = random_input(flows[0], sum(sizes))
    channel = torch.repeat_interleave(torch.arange(CHANNELS), torch.tensor(sizes))
    channel = channel[torch.randperm(len(channel))]
    assert_same_results(flows, x, c, channel)
    assert_same_results(flows, x, c, sizes)
    if len(x) > 0:
        assert_same_results(flows, x, c, 2)
    if len(x) > 0 and sizes[0] == sizes[-1]:
        assert_same_results(flows, x, c, None)


@needs_library
@pytest.mark.parametrize(
    "mapping", [lambda: PowerMap(1.5), lambda: [PowerMap(1.0 + i) for i in range(5)]]
)
def test_mapping(mapping):
    flows = make_flows(channels=CHANNELS, mapping=mapping())
    flows[1].mapping = flows[0].mapping
    x, c = random_input(flows[0], 300)
    assert_same_results(flows, x, c, torch.randint(0, CHANNELS, (300,)))


@needs_library
def test_channel_remap_function():
    flows = make_flows(channels=2, channel_remap_function=lambda channel: channel % 2)
    x, c = random_input(flows[0], 300)
    assert_same_results(flows, x, c, torch.randint(0, CHANNELS, (300,)))


@needs_library
@pytest.mark.parametrize("version", ["base", "avx2", "avx512"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("spline", SPLINE_PARAMS)
def test_instruction_sets(version, dtype, spline, monkeypatch):
    library = cpu_library((version,))
    if library is None:
        pytest.skip(f"no kernels for {version}")
    monkeypatch.setattr(madnis.native.cpu, "cpu_library", lambda: library)
    flows = make_flows(dtype, channels=CHANNELS, spline=spline, units=17)
    x, c = random_input(flows[0], 400, dtype)
    channel = torch.randint(0, CHANNELS, (400,))
    assert_same_results(flows, x, c, channel, 1e-7 if dtype == torch.float64 else 2e-3)


@needs_library
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("gemm_min", [1, 1 << 62])
def test_gemm(dtype, gemm_min, monkeypatch):
    """the matrix products from BLAS and from the kernels agree with PyTorch"""
    monkeypatch.setattr(madnis.native.cpu, "GEMM_MIN", gemm_min)
    flows = make_flows(dtype, channels=CHANNELS, units=40, dims_c=2)
    x, c = random_input(flows[0], 700, dtype)
    channel = torch.randint(0, CHANNELS, (700,))
    assert_same_results(flows, x, c, channel, 1e-7 if dtype == torch.float64 else 2e-3)


def test_gemm_library(monkeypatch):
    if sys.platform == "darwin" or torch.backends.mkl.is_available():
        assert _gemm(torch.float32) and _gemm(torch.float64)

    def no_library(path):
        raise OSError(path)

    monkeypatch.setattr(ctypes, "CDLL", no_library)
    monkeypatch.setattr(sys, "platform", "darwin")
    assert _gemm.__wrapped__(torch.float64) is None
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(torch.backends.mkl, "is_available", lambda: False)
    assert _gemm.__wrapped__(torch.float64) is None


@needs_library
@pytest.mark.parametrize("openmp", [True, False])
def test_threads(openmp, monkeypatch):
    """the gradients agree for a different number of threads and are reproducible"""
    if not openmp:
        monkeypatch.setattr(madnis.native.cpu, "_gomp_parallel", lambda: None)
    _, flow = make_flows(units=40)
    x, c = random_input(flow, 5000)
    threads = torch.get_num_threads()
    try:
        results = []
        for n in (1, 3, 3):
            torch.set_num_threads(n)
            results.append(evaluate(flow, x, c, None, False))
    finally:
        torch.set_num_threads(threads)
    for one, three, repeated in zip(*results):
        torch.testing.assert_close(one, three)
        assert torch.equal(three, repeated)


@needs_library
@pytest.mark.parametrize("spline", SPLINE_PARAMS)
@pytest.mark.parametrize("inverse", [False, True])
def test_gradcheck(spline, inverse):
    x = torch.rand((20, 2), dtype=torch.float64, requires_grad=True)
    features = 2 * SPLINE_PARAMS[spline](5)
    params = torch.randn((20, features), dtype=torch.float64, requires_grad=True)
    args = (spline, 5, inverse, *BOUNDS[0])
    assert torch.autograd.gradcheck(
        lambda x, params: spline_transform_cpu(x, params, *args), (x, params)
    )


@needs_library
def test_no_unnecessary_gradients():
    """parameters without gradients do not get one, and the data does not need one"""
    _, flow = make_flows()
    flow.subnets[0].requires_grad_(False)
    x, _ = random_input(flow, 100)
    flow.log_prob(x).sum().backward()
    assert all(p.grad is None for p in flow.subnets[0].parameters())
    assert all(p.grad.abs().sum() > 0 for p in flow.subnets[1].parameters())


@needs_library
def test_nan_is_not_hidden():
    _, flow = make_flows()
    with torch.no_grad():
        flow.subnets[0].layers[-1].bias[0] = torch.nan
    assert flow.log_prob(random_input(flow, 10)[0]).isnan().all()


@needs_library
def test_invalid_channel():
    _, flow = make_flows(channels=CHANNELS)
    x, _ = random_input(flow, 2)
    for index in (-1, CHANNELS):
        with pytest.raises(IndexError):
            flow.transform(x, channel=torch.tensor([0, index]))


@needs_library
def test_invalid_shapes():
    """the C++ code relies on correct shapes, so all of them have to be checked"""
    _, flow = make_flows(channels=CHANNELS, dims_c=2)
    x, c = random_input(flow, 10)
    channel = torch.zeros(10, dtype=torch.int64)
    flow.transform(x, c, channel)
    for args in (
        (x[:, :2], c, channel),
        (x, c[:, :1], channel),
        (x, c[:5], channel),
        (x, None, channel),
        (x, c, channel[:5]),
        (x, c, [2] * 4),
        (x, c, [5] * 5),
        (x[:9], c[:9], None),
    ):
        with pytest.raises(ValueError):
            flow.transform(*args)


def test_options(monkeypatch):
    with pytest.raises(ValueError, match="same time"):
        Flow(2, compile=True, native=True)
    with pytest.raises(ValueError, match="Unknown spline"):
        Flow(2, spline="cubic")
    x = torch.rand((10, 2))
    cuda_input = SimpleNamespace(device=torch.device("cuda"))
    assert Flow(2, native=True)._native_kernels(cuda_input, None) == "cuda"
    # without the library, PyTorch is used by default
    assert cpu_library(versions=()) is None
    monkeypatch.setattr("madnis.nn.flow.cpu_library", lambda: None)
    assert Flow(2)._native_kernels(x, None) is None
    with pytest.raises(RuntimeError, match="No native kernels"):
        Flow(2, native=True).log_prob(x)


@needs_library
def test_mixed_types():
    """for parameters and data with different types, the subnets are evaluated with PyTorch"""
    _, flow = make_flows(dims_c=1)
    x, c = random_input(flow, 10)
    assert flow._native_kernels(x, c.float()) == "spline"
    # flow for one channel with subnets for multiple channels
    flow.channels = 1
    assert flow._native_kernels(x, c) == "spline"


HOST_CODE = """
#include <cmath>
#define __device__
#define __global__
struct Index { int x; };
static thread_local Index blockIdx{0}, blockDim{1}, threadIdx{0};
%s
extern "C" void kernel(int n, int dims, %s) {
    for (threadIdx.x = 0; threadIdx.x < n + 3; ++threadIdx.x) %s(n, dims, %s);
}
"""


@pytest.fixture
def cuda_on_cpu(tmp_path, monkeypatch):
    """Compiles the CUDA kernels as C++ code, so that they can be tested without a GPU"""
    if shutil.which("g++") is None:
        pytest.skip("no C++ compiler")
    count = itertools.count()

    @cache
    def load_kernel(name, bounds, device):
        n_args = 4 if "forward" in name else 6
        scalar = re.search("<(float|double),", name).group(1)
        parameters = ", ".join(f"{scalar}* p{i}" for i in range(n_args))
        args = ", ".join(f"p{i}" for i in range(n_args))
        path = tmp_path / f"kernel{next(count)}"
        path.with_suffix(".cpp").write_text(
            HOST_CODE % (kernel_source(bounds), parameters, name, args)
        )
        command = ["g++", "-std=c++17", "-O1", "-shared", "-fPIC", "-o"]
        command += [f"{path}.so", f"{path}.cpp"]
        subprocess.run(command, check=True)
        kernel = ctypes.CDLL(f"{path}.so").kernel

        def launch(n, dims, *tensors):
            assert all(tensor.is_contiguous() for tensor in tensors)
            kernel(n, dims, *(ctypes.c_void_p(t.data_ptr()) for t in tensors))

        return launch

    monkeypatch.setattr(madnis.native.cuda, "load_kernel", load_kernel)


@pytest.mark.parametrize("spline", SPLINE_PARAMS)
@pytest.mark.parametrize("bounds", BOUNDS)
def test_cuda_kernels(spline, bounds, cuda_on_cpu):
    torch.manual_seed(0)
    x = 1.04 * torch.rand((4, 50, 3), dtype=torch.float64) - 0.02
    x = x * (bounds[1] - bounds[0]) + bounds[0]
    params = torch.randn((4, 50, 3 * SPLINE_PARAMS[spline](6)), dtype=torch.float64)
    for inverse in (False, True):
        results = []
        for function in (spline_transform, spline_transform_cuda):
            inputs = [x.clone().requires_grad_(), params.clone().requires_grad_()]
            y, jac = function(*inputs, spline, 6, inverse, *bounds)
            grads = torch.autograd.grad(y.sin().sum() + jac.square().sum(), inputs)
            results.append((y, jac, *grads))
        torch.testing.assert_close(*results, rtol=1e-8, atol=1e-10)


def test_cuda_flow(cuda_on_cpu, monkeypatch):
    flows = make_flows(channels=CHANNELS)
    monkeypatch.setattr(flows[1], "_native_kernels", lambda x, c: "cuda")
    for n in (0, 200):
        x, c = random_input(flows[0], n)
        assert_same_results(flows, x, c, torch.randint(0, CHANNELS, (n,)))


def test_cuda_compilation():
    """the kernels can be compiled for GPUs. This does not need a GPU, but the NVRTC library"""
    try:
        torch.cuda._utils._get_nvrtc_library()
    except (AttributeError, OSError):
        pytest.skip("no NVRTC library")
    source = kernel_source(BOUNDS[0])
    for spline, function in itertools.product(
        SPLINE_PARAMS, ("spline_forward", "spline_backward")
    ):
        name = kernel_name(function, torch.float32, spline, 10, True)
        binary, lowered_name = compile_kernel(source, name, "sm_80")
        assert lowered_name.encode() in binary
    with pytest.raises(RuntimeError, match="Compilation of unknown failed"):
        compile_kernel(source, "unknown", "sm_80")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("spline", SPLINE_PARAMS)
def test_gpu(spline):
    flows = [f.cuda() for f in make_flows(channels=CHANNELS, spline=spline)]
    x = torch.rand((1000, 3), dtype=torch.float64, device="cuda")
    channel = torch.randint(0, CHANNELS, (1000,), device="cuda")
    for inverse in (False, True):
        results = []
        for flow in flows:
            y, jac = flow.transform(x, channel=channel, inverse=inverse)
            grads = torch.autograd.grad(y.sum() + jac.sum(), list(flow.parameters()))
            results.append((y, jac, *grads))
        torch.testing.assert_close(*results, rtol=1e-7, atol=1e-8)
