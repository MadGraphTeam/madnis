import ctypes
from collections.abc import Callable
from functools import cache
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

SPLINES = {"rqs": "RationalQuadratic", "quadratic": "Quadratic", "affine": "Affine"}
DTYPES = {torch.float32: "float", torch.float64: "double"}
BLOCK_SIZE = 256


def kernel_source(bounds: tuple[float, ...]) -> str:
    """
    Source code of the kernels.

    Args:
        bounds: boundaries of the spline, and minimal width, height and derivative of the bins
    Returns:
        CUDA code without includes
    """
    path = Path(__file__).parent
    values = ", ".join(f"T({float(value)!r})" for value in bounds)
    source = (path / "kernels.cu").read_text()
    transforms = (path / "transforms.h").read_text()
    return f"#define MADNIS_BOUNDS {{{values}}}\n" + source.replace(
        '#include "transforms.h"', transforms
    )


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
    name: str, bounds: tuple[float, ...], device: torch.device
) -> Callable:  # pragma: no cover, needs a GPU
    """Compiles a kernel for a device and returns a function that launches it"""
    from torch.cuda._utils import _cuda_load_module

    properties = torch.cuda.get_device_properties(device)
    architecture = f"sm_{properties.major}{properties.minor}"
    binary, lowered_name = compile_kernel(kernel_source(bounds), name, architecture)
    with torch.cuda.device(device):
        kernel = _cuda_load_module(binary, [lowered_name])[lowered_name]

    def launch(n: int, *args: torch.Tensor | int):
        with torch.cuda.device(device):
            grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE, 1, 1)
            kernel(grid=grid, block=(BLOCK_SIZE, 1, 1), args=[n, *args])

    return launch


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
            kernel = load_kernel(name, bounds, x.device)
            kernel(x.shape[0], x.shape[1], x, params, out, log_jac)
        return out, log_jac

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads_out):
        x, params = ctx.saved_tensors
        grads_in = torch.empty_like(x), torch.empty_like(params)
        if x.shape[0] > 0:
            name = kernel_name("spline_backward", *ctx.args)
            kernel = load_kernel(name, ctx.bounds, x.device)
            grads_out = [grad.contiguous() for grad in grads_out]
            kernel(x.shape[0], x.shape[1], x, params, *grads_out, *grads_in)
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
