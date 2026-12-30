"""
Optional native kernels for the flows. They give the same results as the PyTorch code, but are
faster. The C++ kernels for CPUs are compiled when the package is built, and the CUDA kernels when
they are used for the first time. Without them, the PyTorch code is used.
"""

from .cpu import cpu_library, flow_transform_cpu, spline_transform_cpu, supports_flow
from .cuda import spline_transform_cuda

__all__ = [
    "cpu_library",
    "supports_flow",
    "flow_transform_cpu",
    "spline_transform_cpu",
    "spline_transform_cuda",
]
