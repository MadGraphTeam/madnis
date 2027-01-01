import ctypes
from collections.abc import Callable
from functools import cache
from itertools import accumulate
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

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
# Settings for the kernels in flow.cu, based on timings on an A100: largest number of threads and samples
# per thread block, preferred size of the shared memory in bytes, transformed components that are evaluated
# at once, and size of the part of a weight matrix in the shared memory. They only change the speed
THREADS = 256
SAMPLES = 128
SHARED_MEMORY = 64 * 1024
GROUP = 2
TILE_ROWS = 128
TILE_STEPS = 32
# memory for partial sums of the gradients in bytes
GRADIENT_MEMORY = 1 << 29
# maximal size of the hidden layers in bytes. The matrix products of PyTorch are faster for larger ones
FLOW_BYTES = 128 * 4


@cache
def kernel_source(bounds: tuple[float, ...], constants: str | None = None) -> str:
    """
    Source code of the kernels.

    Args:
        bounds: boundaries of the spline, and minimal width, height and derivative of the bins
        constants: constants that describe a flow, see ``flow_code``. If None, only the kernels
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
    defines = f"#define MADNIS_BLOCK_SIZE {BLOCK_SIZE}\n#define MADNIS_BOUNDS {{{values}}}\n"
    return defines + source


class GPU(NamedTuple):
    """
    Attributes:
        architecture: architecture for the compiler, "sm_..." for NVIDIA and "gfx..." for AMD GPUs
        processors: number of processors
        block_memory: maximal shared memory of a thread block in bytes
        processor_memory: shared memory for all thread blocks on one processor in bytes
        min_threads: minimal number of threads per thread block for the whole flow
    """

    architecture: str
    processors: int
    block_memory: int
    processor_memory: int
    min_threads: int


class FlowCode(NamedTuple):
    """
    Attributes:
        constants: CUDA code with the constants for the kernels in flow.cu
        samples: number of samples per thread block
        threads: number of threads per thread block
        blocks: number of coupling blocks
        params: number of parameters for one channel
        forward: shared memory for the forward pass in bytes
        backward: shared memory for the backward pass in bytes
    """

    constants: str
    samples: int
    threads: int
    blocks: int
    params: int
    forward: int
    backward: int


@cache
def flow_code(
    dims: int,
    dims_c: int,
    slope: float,
    indices: tuple[int, ...],
    trafo_dims: tuple[int, ...],
    units: tuple[int, ...],
    size: int,
    max_shared_memory: int,
    min_threads: int = 128,
) -> FlowCode:
    """
    Specializes the kernels in flow.cu for the shape of a flow.

    Args:
        dims: number of input dimensions
        dims_c: number of condition dimensions
        slope: slope of the activation function for negative inputs
        indices: order of the components for all blocks
        trafo_dims: number of transformed components for all blocks
        units: number of inputs and outputs of all layers, for all blocks
        size: size of a floating point number in bytes
        max_shared_memory: maximal shared memory of a thread block in bytes
        min_threads: minimal number of threads per thread block
    """
    blocks = len(trafo_dims)
    layers = len(units) // blocks - 1
    units = [units[i : i + layers + 1] for i in range(0, len(units), layers + 1)]
    indices = [indices[i : i + dims] for i in range(0, len(indices), dims)]
    sizes = [n_in * n_out for block in units for n_in, n_out in zip(block, block[1:])]
    sizes += [n_out for block in units for n_out in block[1:]]
    offsets = [0, *accumulate(sizes)]

    def round_up(n, multiple=4):
        return -(-n // multiple) * multiple

    # size of the inputs of all layers. The gradient of an input is stored in place of the next one
    inputs = [max(block[layer] for block in units) for layer in range(layers)]
    hidden = [round_up(max(inputs[max(i - 1, 0) : i + 1])) for i in range(layers)]
    group = min(GROUP, max(trafo_dims))
    output = round_up(group * (units[0][-1] // trafo_dims[0]))
    tile_rows = min(TILE_ROWS, round_up(max(output, *inputs)))

    def layout(samples):
        tile = round_up(tile_rows * TILE_STEPS, samples) // samples
        arrays = [("HIDDEN", sum(hidden)), ("OUTPUT", output), ("X", dims)]
        arrays += [("LOGDET", dims), ("INSIDE", 1), ("TILE", tile)]
        n_forward = sum(length for _, length in arrays)
        arrays += [("GRADIENT", round_up(inputs[-1])), ("GRAD_X", dims), ("GRAD_C", dims_c)]
        lengths = [length for _, length in arrays]
        positions = dict(zip((name for name, _ in arrays), [0, *accumulate(lengths)]))
        return positions, n_forward * samples * size, sum(lengths) * samples * size

    # large subnets need more shared memory than preferred
    samples = SAMPLES
    while samples > 32 and layout(samples)[2] > min(SHARED_MEMORY, max_shared_memory):
        samples //= 2
    while samples > 4 and layout(samples)[2] > max_shared_memory:
        samples //= 2
    # every thread computes 4 x 4 numbers in the matrix products of the hidden layers
    rows = round_up(min(TILE_ROWS, max(inputs[1:], default=TILE_ROWS)))
    threads = min(THREADS, max(min_threads, rows // 4 * samples // 4))
    positions, forward, backward = layout(samples)
    positions["HIDDEN"] = [0, *accumulate(hidden[:-1])]

    def array(name, values):
        """arrays are only used at positions that are not known by the compiler"""
        rows = [", ".join(map(str, row)) for row in values]
        return (
            f"__constant__ const int {name}[{len(rows)}][{len(values[0])}] = "
            f"{{{', '.join(f'{{{row}}}' for row in rows)}}};"
        )

    def split(values):
        return [values[i : i + layers] for i in range(0, len(values), layers)]

    scalars = dict(DIMS=dims, DIMS_C=dims_c, BLOCKS=blocks, LAYERS=layers)
    scalars |= dict(PARAMS=offsets[-1], SAMPLES=samples, THREADS=threads, GROUP=group)
    scalars |= dict(TILE_ROWS=tile_rows, TILE_STEPS=TILE_STEPS)
    vectors = dict(TRAFO=trafo_dims, OFFSETS=offsets, HIDDEN=positions.pop("HIDDEN"))
    lines = [f"constexpr double SLOPE = {slope!r};"]
    lines += [f"constexpr int {name} = {n};" for name, n in (scalars | positions).items()]
    lines += [
        f"__constant__ const int {name}[] = {{{', '.join(map(str, values))}}};"
        for name, values in vectors.items()
    ]
    lines += [
        array("INDICES", indices),
        array("UNITS", units),
        array("WEIGHTS", split(offsets[: blocks * layers])),
        array("BIASES", split(offsets[blocks * layers : -1])),
    ]
    constants = "\n".join(lines)
    return FlowCode(
        constants, samples, threads, blocks, offsets[-1], forward, backward
    )


def kernel_name(
    function: str, dtype: torch.dtype, spline: str, bins: int, inverse: bool
) -> str:
    """Name of a kernel with its template arguments"""
    scalar = DTYPES[dtype]
    transform = f"madnis::{SPLINES[spline]}<{scalar}, {scalar}>"
    return f"{function}<{scalar}, {transform}, {bins}, {str(inverse).lower()}>"


@cache
def compiler_library(hip: bool) -> ctypes.CDLL:
    """
    Library that compiles kernels at runtime. This is NVRTC for NVIDIA GPUs and hipRTC for AMD GPUs.
    Both are installed together with the versions of torch for these GPUs.
    """
    folder = Path(torch.__file__).parent
    if hip:
        # in some versions, hipRTC is a part of the HIP library
        names = ["libhiprtc.so", "libamdhip64.so"]
        paths = [str(path) for path in (folder / "lib" / name for name in names) if path.exists()]
        for path in paths + names:
            try:
                library = ctypes.CDLL(path)
            except OSError:
                continue
            if hasattr(library, "hiprtcCreateProgram"):
                return library
        raise OSError("Could not find the hipRTC library")
    # older torch versions do not find the NVRTC library
    paths = sorted((folder.parent / "nvidia").glob("*/lib/libnvrtc.so.*"))
    if paths:
        return ctypes.CDLL(str(paths[0]))
    if torch.version.cuda is None:
        raise OSError("Could not find the NVRTC library")
    from torch.cuda._utils import _get_nvrtc_library

    return _get_nvrtc_library()


@cache
def cuda_available() -> bool:
    """
    Checks whether the kernels can be compiled and loaded, which requires torch 2.8 or later for NVIDIA
    GPUs, and torch 2.10 or later for AMD GPUs
    """
    hip = torch.version.hip is not None
    try:
        from torch.cuda._utils import _cuda_load_module  # noqa: F401

        if hip:
            from torch.cuda._utils import _get_gpu_runtime_library  # noqa: F401
        compiler_library(hip)
    except (ImportError, OSError):
        return False
    return True


def compile_kernel(source: str, name: str, architecture: str) -> tuple[bytes, str]:
    """
    Compiles a kernel with NVRTC or hipRTC. This needs neither the CUDA or ROCm toolkits nor a GPU.

    Args:
        source: CUDA code
        name: name of the kernel, including template arguments
        architecture: architecture of the GPU, e.g. "sm_80" or "gfx90a"
    Returns:
        tuple with the binary code and the name of the kernel in this code
    """
    hip = architecture.startswith("gfx")
    library = compiler_library(hip)
    # the functions of both libraries only differ by their names
    prefix, code = ("hiprtc", "Code") if hip else ("nvrtc", "CUBIN")
    option = "--offload-arch" if hip else "--gpu-architecture"
    options = [f"{option}={architecture}", "-std=c++17"]
    c_options = (ctypes.c_char_p * len(options))(*(o.encode() for o in options))
    program = ctypes.c_void_p()
    size = ctypes.c_size_t()

    def call(function: str, *args) -> int:
        return getattr(library, prefix + function)(*args)

    def check(error: int):
        if error:
            call("GetProgramLogSize", program, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value + 1)
            call("GetProgramLog", program, log)
            raise RuntimeError(f"Compilation of {name} failed: {log.value.decode()}")

    call("CreateProgram", ctypes.byref(program), source.encode(), b"madnis.cu", 0, None, None)
    try:
        check(call("AddNameExpression", program, name.encode()))
        check(call("CompileProgram", program, len(options), c_options))
        check(call(f"Get{code}Size", program, ctypes.byref(size)))
        binary = ctypes.create_string_buffer(size.value)
        check(call(f"Get{code}", program, binary))
        lowered_name = ctypes.c_char_p()
        check(call("GetLoweredName", program, name.encode(), ctypes.byref(lowered_name)))
        return binary.raw, lowered_name.value.decode()
    finally:
        call("DestroyProgram", ctypes.byref(program))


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
    from torch.cuda._utils import (
        _check_cuda,
        _cuda_load_module,
        _get_cuda_library,
    )

    binary, lowered_name = compile_kernel(source, name, gpu_properties(device).architecture)
    with torch.cuda.device(device):
        kernel = _cuda_load_module(binary, [lowered_name])[lowered_name]
        if shared_memory >= 48 * 1024:
            if hasattr(kernel, "set_shared_memory_config"):
                kernel.set_shared_memory_config(shared_memory)
            else:  # torch 2.8. 8 is CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
                _check_cuda(
                    _get_cuda_library().cuFuncSetAttribute(kernel.func, 8, shared_memory)
                )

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


def gpu_properties(device: torch.device) -> GPU:
    """Returns the properties of a GPU that are needed for the kernels"""
    properties = torch.cuda.get_device_properties(device)
    processors = properties.multi_processor_count
    if torch.version.hip is None:
        architecture = f"sm_{properties.major}{properties.minor}"
        memory = properties.shared_memory_per_block_optin
        return GPU(architecture, processors, memory, 160 * 1024, 128)
    # There is only space for one large thread block per processor, so it needs more threads. PyTorch
    # does not know the size of the shared memory
    memory = (160 if properties.gcnArchName.startswith("gfx950") else 64) * 1024
    return GPU(properties.gcnArchName, processors, memory, memory, 256)


def _chunks(sizes: list[int], samples: int) -> np.ndarray:
    """
    Distributes the samples to thread blocks, such that all samples of a block are from one channel.

    Args:
        sizes: number of samples in every channel
        samples: maximal number of samples per thread block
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


class _FlowKernels:
    """
    Kernels for one evaluation of a flow.

    Args:
        name: template arguments of the kernels
        bounds: boundaries of the spline, and minimal width, height and derivative of the bins
        code: code for the shape of the flow
        sizes: number of samples in every channel
        order: indices of the samples sorted by channel, or None if they are sorted
        device: the GPU
        gpu: properties of the GPU
    """

    def __init__(self, name, bounds, code, sizes, order, device, gpu):
        self.name = name
        self.source = kernel_source(bounds, code.constants)
        self.code = code
        self.sizes = sizes
        self.order = order
        self.device = device
        self.gpu = gpu

    def _tensor(self, array):
        return torch.from_numpy(array).to(self.device, non_blocking=True)

    def _run(self, function, shared_memory, chunks, *args):
        name = f"{function}{self.name}"
        kernel = load_kernel(self.source, name, self.device, shared_memory)
        # pointers that are not used by the kernel must still be valid arguments
        order = (1, chunks) if self.order is None else (0, self.order)
        kernel(len(chunks), self.code.threads, chunks, *order, len(self.sizes), *args)

    def forward(self, params, x, c, inputs):
        """
        Args:
            params: all parameters
            x: input data
            c: condition or None
            inputs: tensor in which the inputs of all blocks are stored, or None
        Returns:
            transformed values and log Jacobian determinants
        """
        out = torch.empty_like(x)
        log_jac = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        save = (0, x) if inputs is None else (1, inputs)
        if x.shape[0] > 0:
            chunks = self._tensor(_chunks(self.sizes, self.code.samples))
            args = (params, x, x if c is None else c, out, log_jac, *save)
            self._run("flow_forward", self.code.forward, chunks, *args)
        return out, log_jac

    def backward(self, params, inputs, c, grad_out, grad_log_jac):
        """
        Args:
            params: all parameters
            inputs: inputs of all blocks
            c: condition or None
            grad_out: gradients of the transformed values
            grad_log_jac: gradients of the log Jacobian determinants
        Returns:
            gradients of the input data, the condition and the parameters
        """
        grad_x = torch.empty_like(grad_out)
        grad_c = None if c is None else torch.empty_like(c)
        if len(inputs) == 0:
            return grad_x, grad_c, torch.zeros_like(params)
        # Every thread block sums up the gradients of several chunks in its own memory. There are not
        # more blocks than the GPU can run at once, or than fit into the memory limit
        samples, bytes_per_block = self.code.samples, self.code.params * params.element_size()
        processors, memory = self.gpu.processors, self.gpu.processor_memory
        n_blocks = processors * max(1, min(2048 // self.code.threads, memory // self.code.backward))
        n_blocks = min(n_blocks, max(processors, GRADIENT_MEMORY // bytes_per_block))
        n_chunks = sum(-(-size // samples) for size in self.sizes)
        chunks = _chunks(self.sizes, samples * -(-n_chunks // n_blocks))
        counts = np.bincount(chunks[:, 2], minlength=len(self.sizes))
        first = np.concatenate(([0], np.cumsum(counts))).astype(np.int32)
        grads = torch.empty(
            (len(chunks), self.code.params), dtype=params.dtype, device=self.device
        )
        args = (inputs, inputs if c is None else c, grad_out, grad_log_jac)
        args += (grad_x, grad_x if c is None else grad_c, grads)
        self._run("flow_backward", self.code.backward, self._tensor(chunks), params, *args)
        grad_params = torch.empty_like(params)
        name = f"flow_reduce<{DTYPES[params.dtype]}>"
        kernel = load_kernel(self.source, name, self.device)
        blocks = (params.numel() + BLOCK_SIZE - 1) // BLOCK_SIZE
        args = (params.numel(), len(self.sizes), self._tensor(first), grads, grad_params)
        kernel(blocks, BLOCK_SIZE, *args)
        return grad_x, grad_c, grad_params


class _FlowFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kernels, save, x, c, *parameters):
        params = _flatten_dense_tensors(parameters)
        inputs = None
        if save:
            inputs = x.new_empty((x.shape[0], kernels.code.blocks, x.shape[1]))
            ctx.kernels = kernels
            ctx.save_for_backward(c, params, inputs, *parameters)
        return kernels.forward(params, x, c, inputs)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads_out):
        c, params, inputs, *parameters = ctx.saved_tensors
        grads_out = [grad.contiguous() for grad in grads_out]
        grad_x, grad_c, grad_params = ctx.kernels.backward(params, inputs, c, *grads_out)
        grads = _unflatten_dense_tensors(grad_params, parameters)
        return None, None, grad_x, grad_c, *grads


def supports_flow_cuda(flow: "Flow", x: torch.Tensor, c: torch.Tensor | None) -> bool:
    """
    Checks whether the whole flow should be evaluated with one CUDA kernel. This needs the same subnets as
    the C++ kernels, and small hidden layers. It does not depend on the number of samples.

    Args:
        flow: the flow
        x: input data of the flow
        c: condition of the flow
    """
    if not supports_flow(flow, x, c):
        return False
    parameters = subnet_parameters(flow)
    weights = parameters[: len(parameters) // 2]
    units = max(weight.shape[-1] for weight in weights)
    return units * x.element_size() <= FLOW_BYTES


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
        dtype = torch.int16 if channels < 2**15 else torch.int64
        order = torch.argsort(channel.to(dtype), stable=True)
        counts = torch.zeros(channels, dtype=torch.int64, device=x.device)
        channel = counts.scatter_add_(0, channel, torch.ones_like(channel)).tolist()

    parameters = subnet_parameters(flow)
    gpu = gpu_properties(x.device)
    code = flow_code(
        flow.dims_in,
        flow.dims_c if c is not None else 0,
        subnet_slope(flow.subnets[0]),
        tuple(flow.block_order),
        tuple(flow.trafo_dims),
        tuple(subnet_units(flow, parameters)),
        x.element_size(),
        gpu.block_memory,
        gpu.min_threads,
    )
    name = kernel_name("", x.dtype, flow.spline, flow.bins, inverse)
    kernels = _FlowKernels(
        name, flow.spline_bounds, code, channel, order, x.device, gpu
    )
    tensors = (x.contiguous(), None if c is None else c.contiguous(), *parameters)
    save = torch.is_grad_enabled() and any(
        tensor is not None and tensor.requires_grad for tensor in tensors
    )
    return _FlowFunction.apply(kernels, save, *tensors)
