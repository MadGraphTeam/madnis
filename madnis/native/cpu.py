import ctypes
import sys
from ctypes import POINTER, c_double, c_int32, c_int64, c_void_p
from functools import cache
from itertools import accumulate
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable

if TYPE_CHECKING:
    from ..nn.flow import Flow

SPLINES = {"rqs": 0, "quadratic": 1, "affine": 2}
DTYPES = {torch.float32: "float32", torch.float64: "float64"}
# versions of the library for different instruction sets, starting with the fastest one
VERSIONS = ("avx512", "avx2", "base")
# minimal number of multiplications in a matrix product to use BLAS instead of the own kernel
GEMM_MIN = 1 << 15


class FlowDescription(ctypes.Structure):
    """Same as MadnisFlow in kernels.cpp"""

    _fields_ = [
        *[(name, c_int32) for name in ("spline", "bins", "inverse", "activation")],
        *[(name, c_int32) for name in ("dims", "dims_c", "blocks", "layers")],
        *[(name, c_int32) for name in ("threads", "unused")],
        ("channels", c_int64),
        *[(name, c_double) for name in ("low", "high", "min_width", "min_height")],
        *[(name, c_double) for name in ("min_derivative", "slope")],
        ("indices", POINTER(c_int64)),
        ("trafo_dims", POINTER(c_int32)),
        ("units", POINTER(c_int32)),
        ("weights", POINTER(c_void_p)),
        ("biases", POINTER(c_void_p)),
        ("grad_weights", POINTER(c_void_p)),
        ("grad_biases", POINTER(c_void_p)),
        ("gomp", c_void_p),
        ("gemm", c_void_p),
        ("gemm_min", c_int64),
    ]


@cache
def cpu_library(versions: tuple[str, ...] = VERSIONS) -> ctypes.CDLL | None:
    """
    Loads the library with the C++ kernels.

    Args:
        versions: instruction sets, in the order in which they are tried
    Returns:
        library for the first instruction set that is supported by the CPU, or None if the package
        was installed without the kernels
    """
    for version in versions:
        for path in Path(__file__).parent.glob(f"_kernels_{version}.*"):
            library = ctypes.CDLL(str(path))
            if library.madnis_supported():
                return library
    return None


@cache
def _gomp_parallel() -> int | None:
    """Address of the OpenMP function that runs a function with the threads used by torch"""
    function = getattr(ctypes.CDLL(None), "GOMP_parallel", None)
    return None if function is None else ctypes.cast(function, c_void_p).value


@cache
def _gemm(dtype: torch.dtype) -> int | None:
    """
    Address of the matrix product from the BLAS library used by torch. On Apple chips, only the
    Accelerate library can use the matrix unit.
    """
    name = {torch.float32: "sgemm_", torch.float64: "dgemm_"}[dtype]
    if sys.platform == "darwin":
        path = "/System/Library/Frameworks/Accelerate.framework/Accelerate"
    elif torch.backends.mkl.is_available():
        path = str(Path(torch.__file__).parent / "lib" / "libtorch_cpu.so")
    else:
        return None
    try:
        return ctypes.cast(getattr(ctypes.CDLL(path), name), c_void_p).value
    except (OSError, AttributeError):
        return None


def _pointers(tensors: list[torch.Tensor]) -> ctypes.Array:
    return (c_void_p * len(tensors))(*(tensor.data_ptr() for tensor in tensors))


def _pointer(tensor: torch.Tensor | None) -> c_void_p:
    return c_void_p(None if tensor is None else tensor.data_ptr())


def subnet_parameters(flow: "Flow") -> list[torch.Tensor]:
    """Weights of all blocks and layers, followed by the biases"""
    from ..nn.mlp import MLP

    weights, biases = [], []
    for subnet in flow.subnets:
        if isinstance(subnet, MLP):
            linear = list(subnet.layers)[::2]  # slicing the module is slow
            weights.extend(layer.weight for layer in linear)
            biases.extend(layer.bias for layer in linear)
        else:
            # iterating over a ParameterList is slow
            weights.extend(subnet.weights._parameters.values())
            biases.extend(subnet.biases._parameters.values())
    return weights + biases


def subnet_units(flow: "Flow", parameters: list[torch.Tensor]) -> list[int]:
    """Number of inputs of the first layer and outputs of all layers, for all blocks"""
    layers = len(parameters) // (2 * len(flow.subnets))
    units = []
    for i in range(0, len(parameters) // 2, layers):
        weights = parameters[i : i + layers]
        units += [weights[0].shape[-1], *(weight.shape[-2] for weight in weights)]
    return units


def _slope(activation: nn.Module) -> float | None:
    """Slope of the activation function for negative inputs, or None if it is not supported"""
    if type(activation) is nn.ReLU:
        return 0.0
    if type(activation) is nn.LeakyReLU:
        return activation.negative_slope
    return None


def subnet_slope(subnet: nn.Module) -> float | None:
    from ..nn.mlp import MLP, StackedMLP

    if type(subnet) is StackedMLP:
        return _slope(subnet.activation)
    if type(subnet) is MLP:
        layers = list(subnet.layers)
        if all(type(module) is nn.Linear for module in layers[::2]):
            slopes = {_slope(module) for module in layers[1::2]} or {0.0}
            return slopes.pop() if len(slopes) == 1 else None
    return None


def supports_flow(flow: "Flow", x: torch.Tensor, c: torch.Tensor | None) -> bool:
    """
    Checks whether the subnets of a flow can be evaluated by the C++ kernels. Otherwise, the kernels
    can still be used for the splines.

    Args:
        flow: the flow
        x: input data of the flow
        c: condition of the flow
    Returns:
        True for subnets of the type MLP or StackedMLP with (leaky) ReLU activation, and data with
        the same type as their parameters
    """
    from ..nn.mlp import MLP

    slopes = {subnet_slope(subnet) for subnet in flow.subnets}
    if len(slopes) != 1 or None in slopes:
        return False
    if (flow.channels is None) != all(type(net) is MLP for net in flow.subnets):
        return False
    tensors = subnet_parameters(flow) + ([] if c is None else [c])
    return all(t.dtype == x.dtype and t.device == x.device for t in tensors)


def check_flow_input(
    flow: "Flow",
    x: torch.Tensor,
    c: torch.Tensor | None,
    channel: torch.Tensor | list[int] | int | None,
) -> tuple[int, torch.Tensor | list[int]]:
    """
    Checks the shapes of the input of the kernels, because they do not check them.

    Args:
        flow: the flow
        x: input data, shape (n, dims_in)
        c: condition, shape (n, dims_c) or None for an unconditional flow
        channel: channels of the samples, see ``Flow.transform``
    Returns:
        tuple with the number of channels, and the channels of all samples as a tensor or the number
        of samples in every channel as a list
    """
    channels = 1 if flow.channels is None else flow.channels
    n = x.shape[0]
    # the C++ code does not check the shapes
    shapes = {"x": (x, (n, flow.dims_in))}
    if flow.dims_c > 0 or c is not None:
        shapes["c"] = (c, (n, flow.dims_c))
    if isinstance(channel, torch.Tensor) and flow.channels is not None:
        shapes["channel"] = (channel, (n,))
    for name, (tensor, shape) in shapes.items():
        if tensor is None or tensor.shape != shape:
            found = None if tensor is None else tuple(tensor.shape)
            raise ValueError(f"Expected shape {shape} for {name}, but got {found}")

    if flow.channels is None:
        channel = [n]
    elif isinstance(channel, torch.Tensor):
        # there is no pointer to the data of an empty tensor
        channel = channel.to(torch.int64).contiguous() if n > 0 else [0] * channels
    elif isinstance(channel, int):
        index, channel = channel, [0] * channels
        channel[index] = n
    elif channel is None:
        channel = [n // channels] * channels
    if isinstance(channel, list) and (len(channel) != channels or sum(channel) != n):
        raise ValueError(f"Channel sizes {channel} do not match {n} samples")
    return channels, channel


def _describe(
    spline: str,
    bins: int,
    inverse: bool,
    bounds: tuple[float, ...],
    dims: int,
    dims_c: int,
    slope: float,
    channels: int,
    indices: list[int],
    trafo_dims: list[int],
    units: list[int],
    layers: int,
    dtype: torch.dtype,
) -> FlowDescription:
    return FlowDescription(
        spline=SPLINES[spline],
        bins=bins,
        inverse=inverse,
        dims=dims,
        dims_c=dims_c,
        blocks=len(trafo_dims),
        layers=layers,
        threads=torch.get_num_threads(),
        channels=channels,
        low=bounds[0],
        high=bounds[1],
        min_width=bounds[2],
        min_height=bounds[3],
        min_derivative=bounds[4],
        slope=slope,
        indices=(c_int64 * len(indices))(*indices),
        trafo_dims=(c_int32 * len(trafo_dims))(*trafo_dims),
        units=(c_int32 * len(units))(*units),
        gomp=_gomp_parallel(),
        gemm=_gemm(dtype),
        gemm_min=GEMM_MIN,
    )


def _run_flow(description, channel, x, c, *outputs):
    """
    Calls the C++ function. The outputs are the transformed data and log Jacobian determinants, or
    for the backward pass two times None, the gradients of the outputs and of x and c.
    """
    offsets = None
    if isinstance(channel, list):
        offsets = (c_int64 * (len(channel) + 1))(*accumulate(channel, initial=0))
        channel = None
    function = getattr(cpu_library(), f"madnis_flow_{DTYPES[x.dtype]}")
    pointers = [_pointer(tensor) for tensor in (x, c, channel)]
    error = function(
        ctypes.byref(description),
        c_int64(x.shape[0]),
        *pointers,
        offsets,
        *(_pointer(tensor) for tensor in outputs),
    )
    if error:
        raise IndexError("Channel index out of range")


class _FlowFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, description, channel, x, c, *parameters):
        ctx.description, ctx.channel = description, channel
        ctx.save_for_backward(x, c, *parameters)
        half = len(parameters) // 2
        description.weights = _pointers(parameters[:half])
        description.biases = _pointers(parameters[half:])
        out = torch.empty_like(x)
        log_jac = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        none = (None,) * 4
        _run_flow(description, channel, x, c, out, log_jac, *none)
        return out, log_jac

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out, grad_log_jac):
        x, c, *parameters = ctx.saved_tensors
        need_x, need_c = ctx.needs_input_grad[2:4]
        if x.shape[0] == 0:
            grad_c = torch.zeros_like(c) if need_c else None
            grads = [torch.zeros_like(p) for p in parameters]
            return None, None, torch.zeros_like(x), grad_c, *grads
        grads = [torch.empty_like(p) for p in parameters]
        grad_x = torch.empty_like(x) if need_x else None
        grad_c = torch.empty_like(c) if need_c else None
        half = len(parameters) // 2
        ctx.description.weights = _pointers(parameters[:half])
        ctx.description.biases = _pointers(parameters[half:])
        ctx.description.grad_weights = _pointers(grads[:half])
        ctx.description.grad_biases = _pointers(grads[half:])
        grad_out, grad_log_jac = grad_out.contiguous(), grad_log_jac.contiguous()
        _run_flow(
            *(ctx.description, ctx.channel, x, c, None, None),
            *(grad_out, grad_log_jac, grad_x, grad_c),
        )
        return None, None, grad_x, grad_c, *grads


def flow_transform_cpu(
    flow: "Flow",
    x: torch.Tensor,
    c: torch.Tensor | None,
    channel: torch.Tensor | list[int] | int | None,
    inverse: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Evaluates all coupling blocks of a flow with the C++ kernels. The flow has to fulfill the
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
    parameters = subnet_parameters(flow)
    layers = len(parameters) // (2 * len(flow.subnets))
    description = _describe(
        flow.spline,
        flow.bins,
        inverse,
        flow.spline_bounds,
        flow.dims_in,
        flow.dims_c if c is not None else 0,
        subnet_slope(flow.subnets[0]),
        channels,
        flow.block_order,
        flow.trafo_dims,
        subnet_units(flow, parameters),
        layers,
        x.dtype,
    )
    x = x.contiguous()
    c = None if c is None else c.contiguous()
    return _FlowFunction.apply(description, channel, x, c, *parameters)


class _SplineFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, description, x, params):
        ctx.description = description
        ctx.save_for_backward(x, params)
        out = torch.empty_like(x)
        log_jac = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        outputs = (x, params, out, log_jac, None, None, None, None)
        _SplineFunction.run(description, *outputs)
        return out, log_jac

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads_out):
        x, params = ctx.saved_tensors
        grads_in = torch.empty_like(x), torch.empty_like(params)
        grads_out = [grad.contiguous() for grad in grads_out]
        _SplineFunction.run(
            ctx.description, x, params, None, None, *grads_out, *grads_in
        )
        return None, *grads_in

    @staticmethod
    def run(description, x, *tensors):
        function = getattr(cpu_library(), f"madnis_spline_{DTYPES[x.dtype]}")
        pointers = [_pointer(tensor) for tensor in (x, *tensors)]
        function(ctypes.byref(description), c_int64(x.shape[0]), *pointers)


def spline_transform_cpu(
    x_trafo: torch.Tensor,
    subnet_out: torch.Tensor,
    spline: str,
    bins: int,
    inverse: bool,
    *bounds: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Same as ``madnis.nn.flow.spline_transform`` with the C++ kernels.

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
    dims, features = shape[-1], subnet_out.shape[-1]
    # a block without subnet, where the network output is the input of the first layer
    description = _describe(
        *(spline, bins, inverse, bounds, dims, 0, 0.0, 1),
        *(list(range(dims)), [dims], [features, features], 1, x_trafo.dtype),
    )
    x_out, log_jac = _SplineFunction.apply(
        description,
        x_trafo.reshape((-1, dims)).contiguous(),
        subnet_out.reshape((-1, features)).contiguous().to(x_trafo.dtype),
    )
    return x_out.reshape(shape), log_jac.reshape(shape[:-1])
