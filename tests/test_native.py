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
from madnis.native.cuda import (
    GPU,
    compile_kernel,
    compiler_library,
    cuda_available,
    flow_code,
    gpu_properties,
    kernel_name,
    kernel_source,
    supports_flow_cuda,
)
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


def make_flows(dtype=torch.float64, noise=0.3, **kwargs):
    """Returns the same flow with and without native kernels, with random numbers added to all weights"""
    kwargs = dict(dims_in=3, units=12, layers=3, bins=6) | kwargs
    flows = []
    for native in (False, True):
        torch.manual_seed(0)
        flow = Flow(**kwargs, native=native).to(dtype)
        with torch.no_grad():
            for param in flow.subnets.parameters():
                param.add_(noise * torch.randn_like(param))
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
        torch.randn(t.shape, generator=generator, dtype=t.dtype).to(t.device)
        for t in (y, jac)
    ]
    loss = (y * weights[0]).sum() + (jac * weights[1]).sum()
    return y, jac, *torch.autograd.grad(loss, [*inputs, *flow.parameters()])


def assert_same_results(flows, x, c, channel, rtol=1e-7, average=False):
    """
    Compares the results and gradients of two flows. With average, only the mean deviation of the gradients
    is tested. They are not continuous where a node is activated or at the edges of the bins, so for many
    samples, there are always some with large deviations because of rounding errors.
    """
    for inverse in (False, True):
        results = [evaluate(flow, x, c, channel, inverse) for flow in flows]
        for i, (expected, result) in enumerate(zip(*results)):
            if average and i >= 2:
                deviation = (result - expected).abs().mean()
                assert deviation <= 10 * rtol * expected.abs().mean()
            else:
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
    with pytest.raises(ValueError, match="Unknown spline"):
        Flow(2, spline="cubic")
    x = torch.rand((10, 2))
    cuda_input = SimpleNamespace(
        device=torch.device("cuda"),
        dtype=torch.float32,
        is_floating_point=lambda: True,
    )
    monkeypatch.setattr(torch.version, "hip", None)
    for available, supported, expected in (
        (True, True, "cuda_flow"),
        (True, False, "cuda_spline"),
        (False, True, None),
    ):
        monkeypatch.setattr("madnis.nn.flow.cuda_available", lambda: available)
        monkeypatch.setattr("madnis.nn.flow.supports_flow_cuda", lambda *_: supported)
        assert Flow(2)._native_kernels(cuda_input, None) == expected
        assert Flow(2, native=False)._native_kernels(cuda_input, None) is None
    with pytest.raises(RuntimeError, match="No native kernels"):
        Flow(2, native=True)._native_kernels(cuda_input, None)
    # on AMD GPUs, the kernels are only used if native is True
    with monkeypatch.context() as context:
        context.setattr(torch.version, "hip", "6.4")
        context.setattr("madnis.nn.flow.cuda_available", lambda: True)
        assert Flow(2)._native_kernels(cuda_input, None) is None
        assert Flow(2, native=True)._native_kernels(cuda_input, None) == "cuda_flow"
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


# Every thread of a thread block is a real thread. The blocks are evaluated one after the other
HOST_CODE = """
#include <atomic>
#include <barrier>
#include <cmath>
#include <thread>
#include <vector>
#define __device__
#define __global__
#define __constant__ static
#define __shared__
#define __noinline__
#define __launch_bounds__(threads)
struct Index {{ int x; }};
static thread_local Index blockIdx, blockDim, threadIdx;
static std::barrier<>* barrier;
static void __syncthreads() {{ barrier->arrive_and_wait(); }}
template <class T> void atomicAdd(T* sum, T x) {{ std::atomic_ref<T>(*sum) += x; }}
struct Pointer {{
    void* data;
    template <class T> operator T*() const {{ return (T*)data; }}
}};
{scalar} shared[1 << 16];
{source}
extern "C" void kernel(int blocks, int threads, {parameters}) {{
    std::barrier<> sync(threads);
    barrier = &sync;
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back([=, &sync] {{
        blockDim.x = threads;
        threadIdx.x = t;
        for (blockIdx.x = 0; blockIdx.x < blocks; ++blockIdx.x) {{
            {name}({args});
            sync.arrive_and_wait();
        }}
    }});
    for (auto& thread : pool) thread.join();
}}
"""


@pytest.fixture
def cuda_on_cpu(tmp_path, monkeypatch):
    """Compiles the CUDA kernels as C++ code, so that they can be tested without a GPU"""
    if shutil.which("g++") is None:
        pytest.skip("no C++ compiler")
    count = itertools.count()

    @cache
    def load_kernel(source, name, device, shared_memory=0):
        path = tmp_path / f"kernel{next(count)}"
        function = None

        def launch(blocks, threads, *args):
            nonlocal function
            if function is None:
                types = ["int" if type(arg) is int else "Pointer" for arg in args]
                code = HOST_CODE.format(
                    scalar=re.search("<(float|double)", name).group(1),
                    source=source,
                    parameters=", ".join(f"{t} p{i}" for i, t in enumerate(types)),
                    name=name,
                    args=", ".join(f"p{i}" for i in range(len(args))),
                )
                path.with_suffix(".cpp").write_text(code)
                command = ["g++", "-std=c++20", "-O1", "-shared", "-fPIC", "-pthread"]
                command += ["-o", f"{path}.so", f"{path}.cpp"]
                subprocess.run(command, check=True)
                function = ctypes.CDLL(f"{path}.so").kernel
            assert all(isinstance(arg, int) or arg.is_contiguous() for arg in args)
            function(
                *(blocks, threads),
                *(
                    (
                        ctypes.c_int(arg)
                        if isinstance(arg, int)
                        else ctypes.c_void_p(arg.data_ptr())
                    )
                    for arg in args
                ),
            )

        return launch

    monkeypatch.setattr(madnis.native.cuda, "load_kernel", load_kernel)
    # small thread blocks and tiles, because switching between threads is slow. With two processors, every
    # thread block evaluates several chunks in the backward pass
    gpu = GPU("sm_80", 2, 1 << 16, 1 << 17, 128)
    monkeypatch.setattr(madnis.native.cuda, "gpu_properties", lambda device: gpu)
    for name, value in dict(THREADS=6, SAMPLES=16, TILE_ROWS=16, TILE_STEPS=8).items():
        monkeypatch.setattr(madnis.native.cuda, name, value)
    madnis.native.cuda.flow_code.cache_clear()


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


def test_cuda_splines(cuda_on_cpu, monkeypatch):
    flows = make_flows(channels=CHANNELS)
    monkeypatch.setattr(flows[1], "_native_kernels", lambda x, c: "cuda_spline")
    for n in (0, 200):
        x, c = random_input(flows[0], n)
        assert_same_results(flows, x, c, torch.randint(0, CHANNELS, (n,)))


CUDA_FLOWS = {
    "one_dim": dict(dims_in=1),
    "conditional": dict(dims_c=2),
    "one_dim_conditional": dict(dims_in=1, dims_c=3),
    "gaussian": dict(uniform_latent=False),
    "large_subnet": dict(dims_in=5, units=40, bins=11),
    "one_layer": dict(layers=1),
    "two_layers": dict(layers=2, units=16),
    "leaky_relu": dict(activation=nn.LeakyReLU, dims_in=4),
    "quadratic": dict(spline="quadratic"),
    "affine": dict(spline="affine", dims_in=2),
    "random_masks": dict(dims_in=6, permutations="random", blocks=4),
}


@pytest.mark.parametrize("name", CUDA_FLOWS)
def test_cuda_flow(name, cuda_on_cpu, monkeypatch):
    for channels, n in ((None, 150), (CHANNELS, 200)):
        flows = make_flows(**CUDA_FLOWS[name], channels=channels)
        monkeypatch.setattr(flows[1], "_native_kernels", lambda x, c: "cuda_flow")
        x, c = random_input(flows[0], n)
        channel = None if channels is None else torch.randint(0, CHANNELS, (n,))
        assert_same_results(flows, x, c, channel)

    x, c = random_input(flows[0], 0)
    channel = None if channels is None else [0] * CHANNELS
    assert_same_results(flows, x, c, channel)


def test_supports_flow_cuda():
    x = torch.rand((10, 2))
    assert supports_flow_cuda(Flow(2), x, None)
    assert supports_flow_cuda(Flow(2, units=128), x, None)
    assert not supports_flow_cuda(Flow(2, units=200), x, None)
    assert not supports_flow_cuda(Flow(2, units=128).double(), x.double(), None)
    assert not supports_flow_cuda(Flow(2, activation=nn.ELU), x, None)


@pytest.mark.parametrize("units", [16, 32, 100, 300, 1024])
def test_flow_code(units):
    """the arrays of all samples fit into the shared memory"""
    indices, trafo_dims = (0, 1, 2, 2, 0, 1), (2, 1)
    all_units = (1, units, units, 62, 2, units, units, 31)
    code = flow_code(3, 0, 0.0, indices, trafo_dims, all_units, 4, 100_000)
    assert code.samples % 4 == 0
    assert code.forward < code.backward <= 100_000
    assert code.params == sum((n + 1) * m for n, m in zip(all_units, all_units[1:])) - 63 * 2


def test_hip_flow(cuda_on_cpu, monkeypatch):
    """the variant of the code for AMD GPUs"""
    source = lambda *args: "#define __HIP__\n" + kernel_source(*args)  # noqa: E731
    monkeypatch.setattr(madnis.native.cuda, "kernel_source", source)
    for kernels in ("cuda_flow", "cuda_spline"):
        flows = make_flows(dims_c=2, channels=CHANNELS)
        monkeypatch.setattr(flows[1], "_native_kernels", lambda x, c: kernels)
        x, c = random_input(flows[0], 100)
        assert_same_results(flows, x, c, torch.randint(0, CHANNELS, (100,)))


def test_gpu_properties(monkeypatch):
    properties = SimpleNamespace(
        major=8,
        minor=0,
        multi_processor_count=100,
        shared_memory_per_block_optin=1 << 17,
        gcnArchName="gfx90a:sramecc+:xnack-",
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: properties)
    monkeypatch.setattr(torch.version, "hip", None)
    gpu = gpu_properties("cuda")
    assert (gpu.architecture, gpu.processors, gpu.block_memory) == ("sm_80", 100, 1 << 17)
    # these properties are not available for AMD GPUs
    del properties.major, properties.minor, properties.shared_memory_per_block_optin
    monkeypatch.setattr(torch.version, "hip", "6.4")
    gpu = gpu_properties("cuda")
    assert (gpu.architecture, gpu.block_memory) == (properties.gcnArchName, 1 << 16)


def test_cuda_available(monkeypatch):
    def no_library(hip):
        raise OSError

    monkeypatch.setattr(madnis.native.cuda, "compiler_library", no_library)
    assert not cuda_available.__wrapped__()
    monkeypatch.setattr(madnis.native.cuda, "compiler_library", lambda hip: None)
    for hip, function in ((None, "_cuda_load_module"), ("6.4", "_get_gpu_runtime_library")):
        monkeypatch.setattr(torch.version, "hip", hip)
        assert cuda_available.__wrapped__() == hasattr(torch.cuda._utils, function)


def test_compiler_library(monkeypatch, tmp_path):
    def no_library(name):
        raise OSError

    monkeypatch.setattr(torch, "__file__", str(tmp_path / "torch" / "__init__.py"))
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(ctypes, "CDLL", no_library)
    for hip, name in ((False, "NVRTC"), (True, "hipRTC")):
        with pytest.raises(OSError, match=f"Could not find the {name} library"):
            compiler_library.__wrapped__(hip)
    # torch searches for NVRTC if it is not installed as a python package
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    function = "_get_nvrtc_library"
    monkeypatch.setattr(torch.cuda._utils, function, lambda: "NVRTC", raising=False)
    assert compiler_library.__wrapped__(False) == "NVRTC"


@pytest.mark.parametrize("architecture", ["sm_80", "gfx90a", "gfx942", "gfx1100"])
def test_gpu_compilation(architecture):
    """
    The kernels can be compiled for GPUs. This does not need a GPU, but the NVRTC library, or the hipRTC
    library for AMD GPUs, for example from the Ubuntu package libamdhip64-dev
    """
    try:
        compiler_library(architecture.startswith("gfx"))
    except (ImportError, OSError):
        pytest.skip("no library for the compilation")
    source = kernel_source(BOUNDS[0])
    dims, units = 3, (1, 8, 38, 2, 8, 19)
    code = flow_code(
        *(dims, 0, 0.0, (0, 1, 2, 2, 0, 1), (2, 1), units, 4, 48 * 1024)
    )
    flow_source = kernel_source(BOUNDS[0], code.constants)
    names = [
        kernel_name(function, torch.float32, "rqs", 6, False)
        for function in ("flow_forward", "flow_backward")
    ]
    for name in (*names, "flow_reduce<float>"):
        binary, lowered_name = compile_kernel(flow_source, name, architecture)
        assert lowered_name.encode() in binary
    for spline, function in itertools.product(
        SPLINE_PARAMS, ("spline_forward", "spline_backward")
    ):
        name = kernel_name(function, torch.float32, spline, 10, True)
        binary, lowered_name = compile_kernel(source, name, architecture)
        assert lowered_name.encode() in binary
    with pytest.raises(RuntimeError, match="Compilation of unknown failed"):
        compile_kernel(source, "unknown", architecture)


def assert_same_results_gpu(flows, n, kernels):
    dtype = flows[0].subnets[0].weights[0].dtype
    x, c = random_input(flows[0], n, dtype)
    channel = torch.randint(0, CHANNELS, (n,)).cuda()
    flows = [flow.cuda() for flow in flows]
    x, c = x.cuda(), None if c is None else c.cuda()
    flows[1]._native_kernels = lambda x, c: kernels
    tolerance = 1e-7 if dtype == torch.float64 else 2e-3
    assert_same_results(flows, x, c, channel, tolerance, average=n > 1000)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("spline", SPLINE_PARAMS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n", [0, 1, 1000, 20000])
@pytest.mark.parametrize("kernels", ["cuda_spline", "cuda_flow"])
def test_gpu(spline, dtype, n, kernels):
    flows = make_flows(dtype, channels=CHANNELS, spline=spline, dims_c=2)
    assert_same_results_gpu(flows, n, kernels)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("name", CUDA_FLOWS)
def test_gpu_flow(name):
    flows = make_flows(**CUDA_FLOWS[name], channels=CHANNELS)
    assert_same_results_gpu(flows, 5000, "cuda_flow")


LARGE_FLOWS = [
    (32, torch.float32, 0.1),
    (32, torch.float64, 0.3),
    (128, torch.float32, 0.05),
    (300, torch.float32, 0.03),
    (300, torch.float64, 0.03),
]


@needs_library
@pytest.mark.parametrize("units, dtype, noise", LARGE_FLOWS)
def test_large_flow(units, dtype, noise):
    """Many samples and hidden nodes"""
    flows = make_flows(dtype, noise, dims_in=6, units=units, bins=10, channels=CHANNELS)
    x, c = random_input(flows[0], 5000, dtype)
    channel = torch.randint(0, CHANNELS, (5000,))
    tolerance = 1e-7 if dtype == torch.float64 else 2e-3
    assert_same_results(flows, x, c, channel, tolerance, average=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("units, dtype, noise", LARGE_FLOWS)
def test_gpu_large_flow(units, dtype, noise):
    """many samples and hidden nodes, and exactly the same gradients in every evaluation"""
    flows = make_flows(dtype, noise, dims_in=6, units=units, bins=10, channels=CHANNELS)
    assert_same_results_gpu(flows, 30000, "cuda_flow")
    x = torch.rand((30000, 6), device="cuda", dtype=dtype)
    channel = torch.randint(0, CHANNELS, (30000,), device="cuda")
    first, second = [evaluate(flows[1], x, None, channel, False) for _ in range(2)]
    assert all(torch.equal(a, b) for a, b in zip(first, second))
