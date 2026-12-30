import ctypes
from collections.abc import Callable
from functools import cache
from itertools import accumulate
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
from torch.autograd.function import once_differentiable

from .cpu import (
    check_flow_input,
    subnet_parameters,
    subnet_slope,
    subnet_units,
    supports_flow,
)

if TYPE_CHECKING:
    from ..nn.flow import Flow

SPLINES = {"rqs": "RationalQuadratic", "quadratic": "Quadratic", "affine": "Affine"}
DTYPES = {torch.float32: "float", torch.float64: "double"}
# threads per block for the splines
BLOCK_SIZE = 256
# Settings for the kernels in flow.cu, based on timings on an A100: maximal shared memory per thread block
# in bytes, features that are kept in registers in the forward and backward pass, and samples per partial
# sum of the gradients
SHARED_MEMORY = 64 * 1024
TILE = 32
TILE_BACKWARD = 16
PART = 32
# These kernels are faster than the matrix products of PyTorch if the size of the hidden layers in bytes is
# at most FLOW_BYTES for any number of samples, and for twice this size up to FLOW_SAMPLES samples
FLOW_BYTES = 32 * 4
FLOW_SAMPLES = 1 << 14


@cache
def kernel_source(bounds: tuple[float, ...], constants: str | None = None) -> str:
    """
    Source code of the kernels.

    Args:
        bounds: boundaries of the spline, and minimal width, height and derivative of the bins
        constants: constants that describe a flow, see ``flow_constants``. If None, only the kernels
            for the splines are included
    Returns:
        CUDA code without includes
    """
    path = Path(__file__).parent
    values = ", ".join(f"T({float(value)!r})" for value in bounds)
    source = (path / "kernels.cu").read_text()
    transforms = (path / "transforms.h").read_text()
    source = source.replace('#include "transforms.h"', transforms)
    if constants is not None:
        source += (
            f"namespace config {{\n{constants}\n}}\n" + (path / "flow.cu").read_text()
        )
    return f"#define MADNIS_BOUNDS {{{values}}}\n" + source


@cache
def flow_constants(
    dims: int,
    dims_c: int,
    slope: float,
    indices: tuple[int, ...],
    trafo_dims: tuple[int, ...],
    units: tuple[int, ...],
    size: int,
    shared_memory: int,
) -> tuple[str, int, int, int]:
    """
    Constants for the kernels in flow.cu.

    Args:
        dims: number of input dimensions
        dims_c: number of condition dimensions
        slope: slope of the activation function for negative inputs
        indices: order of the components for all blocks
        trafo_dims: number of transformed components for all blocks
        units: number of inputs and outputs of all layers, for all blocks
        size: size of a floating point number in bytes
        shared_memory: maximal shared memory of a thread block in bytes
    Returns:
        tuple with the CUDA code, the number of samples per thread block, and the size of the shared
        memory in bytes for the forward and backward pass
    """
    blocks = len(trafo_dims)
    width = len(units) // blocks
    units = [units[i : i + width] for i in range(0, len(units), width)]
    indices = [indices[i : i + dims] for i in range(0, len(indices), dims)]
    sizes = [n_in * n_out for block in units for n_in, n_out in zip(block, block[1:])]
    sizes += [n_out for block in units for n_out in block[1:]]
    offsets = [0, *accumulate(sizes)]

    def split(values):
        return [values[i : i + width - 1] for i in range(0, len(values), width - 1)]

    weights = split(offsets[: blocks * (width - 1)])
    biases = split(offsets[blocks * (width - 1) : -1])
    aligned = [
        [int(offset % 4 == 0 and n_in % 4 == 0) for offset, n_in in zip(*block)]
        for block in zip(weights, units)
    ]
    hidden = [[0, *accumulate(block[:-1])] for block in units]
    features = max(block[-1] for block in hidden)
    buffer = max(max(block) for block in units)
    backward = features + buffer + max(max(block[:-1]) for block in units)
    samples = 128
    while samples > 16 and samples * backward * size > shared_memory:
        samples //= 2

    def array(name, values, qualifier="constexpr"):
        rows = ", ".join("{" + ", ".join(map(str, row)) + "}" for row in values)
        return f"{qualifier} int {name}[{blocks}][{len(values[0])}] = {{{rows}}};"

    scalars = dict(
        DIMS=dims,
        DIMS_C=dims_c,
        BLOCKS=blocks,
        LAYERS=width - 1,
        FEATURES=features,
        BUFFER=buffer,
        SAMPLES=samples,
        TILE=TILE,
        TILE_BACKWARD=TILE_BACKWARD,
        PART=PART,
    )
    lines = [f"constexpr int {name} = {value};" for name, value in scalars.items()]
    lines += [
        f"constexpr double SLOPE = {slope!r};",
        f"constexpr int TRAFO[{blocks}] = {{{', '.join(map(str, trafo_dims))}}};",
        array("INDICES", indices, "__constant__ const"),
        array("UNITS", units),
        array("WEIGHTS", weights),
        array("BIASES", biases),
        array("ALIGNED", aligned),
        array("HIDDEN", hidden),
    ]
    forward = samples * (features + buffer) * size
    return "\n".join(lines), samples, forward, samples * backward * size


def kernel_name(
    function: str, dtype: torch.dtype, spline: str, bins: int, inverse: bool
) -> str:
    """Name of a kernel with its template arguments"""
    scalar = DTYPES[dtype]
    transform = f"madnis::{SPLINES[spline]}<{scalar}, {scalar}>"
    return f"{function}<{scalar}, {transform}, {bins}, {str(inverse).lower()}>"


@cache
def nvrtc_library() -> ctypes.CDLL:
    """NVRTC library that is installed together with torch. Older torch versions do not find it"""
    from torch.cuda._utils import _get_nvrtc_library

    folder = Path(torch.__file__).parents[1] / "nvidia"
    paths = sorted(folder.glob("*/lib/libnvrtc.so.*"))
    return ctypes.CDLL(str(paths[0])) if paths else _get_nvrtc_library()


@cache
def cuda_available() -> bool:
    """Checks whether the kernels can be compiled and loaded, which requires torch 2.8 or later"""
    try:
        from torch.cuda._utils import _cuda_load_module  # noqa: F401

        nvrtc_library()
    except (ImportError, OSError):
        return False
    return True


def compile_kernel(source: str, name: str, architecture: str) -> tuple[bytes, str]:
    """
    Compiles a kernel with NVRTC, which is part of the CUDA versions of torch. This needs neither
    the CUDA toolkit nor a GPU.

    Args:
        source: CUDA code
        name: name of the kernel, including template arguments
        architecture: architecture of the GPU, e.g. "sm_80"
    Returns:
        tuple with the binary code and the name of the kernel in this code
    """
    nvrtc = nvrtc_library()
    program = ctypes.c_void_p()
    options = [f"--gpu-architecture={architecture}", "--std=c++17"]
    c_options = (ctypes.c_char_p * len(options))(*(o.encode() for o in options))
    size = ctypes.c_size_t()

    def check(error: int):
        if error:
            nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value + 1)
            nvrtc.nvrtcGetProgramLog(program, log)
            raise RuntimeError(f"Compilation of {name} failed: {log.value.decode()}")

    nvrtc.nvrtcCreateProgram(
        ctypes.byref(program), source.encode(), b"madnis.cu", 0, None, None
    )
    try:
        check(nvrtc.nvrtcAddNameExpression(program, name.encode()))
        check(nvrtc.nvrtcCompileProgram(program, len(options), c_options))
        check(nvrtc.nvrtcGetCUBINSize(program, ctypes.byref(size)))
        binary = ctypes.create_string_buffer(size.value)
        check(nvrtc.nvrtcGetCUBIN(program, binary))
        lowered_name = ctypes.c_char_p()
        check(
            nvrtc.nvrtcGetLoweredName(
                program, name.encode(), ctypes.byref(lowered_name)
            )
        )
        return binary.raw, lowered_name.value.decode()
    finally:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(program))


@cache
def load_kernel(
    source: str, name: str, device: torch.device, shared_memory: int = 0
) -> Callable:  # pragma: no cover, needs a GPU
    """
    Compiles a kernel for a device.

    Args:
        source: CUDA code
        name: name of the kernel, including template arguments
        device: GPU on which the kernel is used
        shared_memory: shared memory of a thread block in bytes
    Returns:
        function that launches the kernel for the given number of thread blocks, threads per block and
        arguments
    """
    from torch.cuda._utils import _cuda_load_module

    properties = torch.cuda.get_device_properties(device)
    architecture = f"sm_{properties.major}{properties.minor}"
    binary, lowered_name = compile_kernel(source, name, architecture)
    with torch.cuda.device(device):
        kernel = _cuda_load_module(binary, [lowered_name])[lowered_name]
        if shared_memory >= 48 * 1024 and hasattr(kernel, "set_shared_memory_config"):
            kernel.set_shared_memory_config(shared_memory)

    def launch(blocks: int, threads: int, *args: torch.Tensor | int):
        with torch.cuda.device(device):
            kernel((blocks, 1, 1), (threads, 1, 1), list(args), shared_memory)

    return launch


def _run_spline(name, bounds, x, *tensors):
    n, dims = x.shape
    kernel = load_kernel(kernel_source(bounds), name, x.device)
    kernel((n + BLOCK_SIZE - 1) // BLOCK_SIZE, BLOCK_SIZE, n, dims, x, *tensors)


class _SplineFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, params, spline, bins, inverse, bounds):
        ctx.save_for_backward(x, params)
        ctx.args = (x.dtype, spline, bins, inverse)
        ctx.bounds = bounds
        out = torch.empty_like(x)
        log_jac = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        if x.shape[0] > 0:
            name = kernel_name("spline_forward", *ctx.args)
            _run_spline(name, bounds, x, params, out, log_jac)
        return out, log_jac

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads_out):
        x, params = ctx.saved_tensors
        grads_in = torch.empty_like(x), torch.empty_like(params)
        if x.shape[0] > 0:
            name = kernel_name("spline_backward", *ctx.args)
            grads_out = [grad.contiguous() for grad in grads_out]
            _run_spline(name, ctx.bounds, x, params, *grads_out, *grads_in)
        return *grads_in, None, None, None, None


def spline_transform_cuda(
    x_trafo: torch.Tensor,
    subnet_out: torch.Tensor,
    spline: str,
    bins: int,
    inverse: bool,
    *bounds: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Same as ``madnis.nn.flow.spline_transform`` with the CUDA kernels.

    Args:
        x_trafo: components that are transformed, shape (..., n_trafo)
        subnet_out: subnet output, shape (..., n_trafo * n_params)
        spline: type of the spline
        bins: number of spline bins
        inverse: if True, use inverted transformation (i.e. the sampling direction)
        bounds: boundaries of the spline, and minimal width, height and derivative of the bins
    Returns:
        tuple containing the transformed components with shape (..., n_trafo), and log Jacobian
        determinants with shape (..., )
    """
    shape = x_trafo.shape
    x_out, log_jac = _SplineFunction.apply(
        x_trafo.reshape((-1, shape[-1])).contiguous(),
        subnet_out.reshape((-1, subnet_out.shape[-1])).contiguous(),
        spline,
        bins,
        inverse,
        bounds,
    )
    return x_out.reshape(shape), log_jac.reshape(shape[:-1])


@cache
def _shared_memory() -> int:
    """Maximal shared memory of a thread block. More than 48 kB have to be supported by torch"""
    from torch.cuda._utils import _CudaKernel

    supported = hasattr(_CudaKernel, "set_shared_memory_config")
    return SHARED_MEMORY if supported else min(SHARED_MEMORY, 48 * 1024)


def _chunks(sizes: list[int], samples: int) -> np.ndarray:
    """
    Distributes the samples to thread blocks, such that all samples in a block are from one channel.

    Args:
        sizes: number of samples in every channel
        samples: maximal number of samples per block
    Returns:
        first sample, number of samples and channel for all blocks, shape (n_blocks, 3)
    """
    sizes = np.array(sizes)
    counts = -(-sizes // samples)
    channel = np.repeat(np.arange(len(sizes)), counts)
    position = np.arange(len(channel)) - (np.cumsum(counts) - counts)[channel]
    start = (np.cumsum(sizes) - sizes)[channel] + position * samples
    count = np.minimum(sizes[channel] - position * samples, samples)
    return np.stack((start, count, channel), axis=1).astype(np.int32)


class _FlowFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, settings, x, c, *parameters):
        params = _flatten_dense_tensors(parameters)
        ctx.save_for_backward(x, c, params, *parameters)
        ctx.settings = settings
        out = torch.empty_like(x)
        log_jac = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        _run_flow("flow_forward", settings, x, c, params, out, log_jac)
        return out, log_jac

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads_out):
        x, c, params, *parameters = ctx.saved_tensors
        grad_x, grad_params = torch.empty_like(x), torch.zeros_like(params)
        grad_c = grad_x if c is None else torch.empty_like(c)
        grads_out = [grad.contiguous() for grad in grads_out]
        grads_in = (grad_x, grad_c, grad_params)
        _run_flow("flow_backward", ctx.settings, x, c, params, *grads_out, *grads_in)
        grads = _unflatten_dense_tensors(grad_params, parameters)
        return None, grad_x, None if c is None else grad_c, *grads


def _run_flow(function, settings, x, c, params, *tensors):
    chunks, order, channels, name, bounds, constants = settings
    if len(chunks) == 0:
        return
    code, samples, *shared_memory = constants
    source = kernel_source(bounds, code)
    name = f"{function}{name}"
    memory = shared_memory[function == "flow_backward"]
    kernel = load_kernel(source, name, x.device, memory)
    # pointers that are not used by the kernel must still be valid arguments
    order = (1, chunks) if order is None else (0, order)
    c = x if c is None else c
    kernel(len(chunks), samples, chunks, *order, channels, params, x, c, *tensors)


def supports_flow_cuda(flow: "Flow", x: torch.Tensor, c: torch.Tensor | None) -> bool:
    """
    Checks whether the whole flow should be evaluated with one CUDA kernel. This needs the same subnets
    as the C++ kernels, and is only faster than the matrix products of PyTorch for small subnets and
    batches.

    Args:
        flow: the flow
        x: input data of the flow
        c: condition of the flow
    """
    if not supports_flow(flow, x, c):
        return False
    parameters = subnet_parameters(flow)
    weights = parameters[: len(parameters) // 2]
    size = max(weight.shape[-1] for weight in weights) * x.element_size()
    return size <= (2 if x.shape[0] <= FLOW_SAMPLES else 1) * FLOW_BYTES


def flow_transform_cuda(
    flow: "Flow",
    x: torch.Tensor,
    c: torch.Tensor | None,
    channel: torch.Tensor | list[int] | int | None,
    inverse: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Evaluates all coupling blocks of a flow with one CUDA kernel. The flow has to fulfill the
    conditions in ``supports_flow``.

    Args:
        flow: the flow
        x: input data, shape (n, dims_in)
        c: condition, shape (n, dims_c) or None for an unconditional flow
        channel: channels of the samples, see ``Flow.transform``
        inverse: if True, use inverted transformation (i.e. the sampling direction)
    Returns:
        tuple containing the transformed values with shape (n, dims_in), and log Jacobian
        determinants with shape (n, ) of the coupling blocks
    """
    channels, channel = check_flow_input(flow, x, c, channel)
    order = None
    if isinstance(channel, torch.Tensor):
        # sorting is faster for small integers
        order = torch.argsort(
            channel.to(torch.int16 if channels < 2**15 else torch.int64)
        )
        counts = torch.zeros(channels, dtype=torch.int64, device=x.device)
        channel = counts.scatter_add_(0, channel, torch.ones_like(channel)).tolist()

    parameters = subnet_parameters(flow)
    constants = flow_constants(
        flow.dims_in,
        flow.dims_c if c is not None else 0,
        subnet_slope(flow.subnets[0]),
        tuple(flow.block_order),
        tuple(flow.trafo_dims),
        tuple(subnet_units(flow, parameters)),
        x.element_size(),
        _shared_memory(),
    )
    chunks = torch.from_numpy(_chunks(channel, constants[1])).to(
        x.device, non_blocking=True
    )
    name = kernel_name("", x.dtype, flow.spline, flow.bins, inverse)
    settings = (chunks, order, channels, name, flow.spline_bounds, constants)
    c = None if c is None else c.contiguous()
    return _FlowFunction.apply(settings, x.contiguous(), c, *parameters)
