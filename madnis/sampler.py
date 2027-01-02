"""
Sampling from a trained flow without PyTorch. Together with the C++ kernels, this module only needs
numpy. The same interface is available for C, C++, Fortran and Rust.
"""

import ctypes
import os
from functools import cache
from pathlib import Path

import numpy as np

# versions of the library for different instruction sets, starting with the fastest one
VERSIONS = ("avx512", "avx2", "base")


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
        for path in (Path(__file__).parent / "native").glob(f"_kernels_{version}.*"):
            library = ctypes.CDLL(str(path))
            if library.madnis_supported():
                library.madnis_error.restype = ctypes.c_char_p
                return library
    return None


def pointer(array: np.ndarray | None) -> ctypes.c_void_p:
    """Returns the pointer to the data, or a null pointer"""
    return ctypes.c_void_p(None if array is None else array.ctypes.data)


def as_array(name: str, array, dtype, shape: tuple[int, ...]) -> np.ndarray | None:
    """Converts an argument and checks its shape, because the library does not check it"""
    if array is None:
        return None
    array = np.ascontiguousarray(array, dtype=dtype)
    if array.shape != shape:
        raise ValueError(f"Expected shape {shape} for {name}, but got {array.shape}")
    return array


class Library:
    """Object of the library that is freed automatically"""

    _free: str  # name of the function

    def __init__(self):
        self._handle = ctypes.c_void_p()
        self._library = cpu_library()
        if self._library is None:
            raise RuntimeError(
                "MadNIS was installed without the C++ kernels, which requires a C++ compiler"
            )

    def __del__(self):
        if self._handle:
            getattr(self._library, self._free)(self._handle)

    def _check(self, error: int):
        if error:
            raise RuntimeError(self._library.madnis_error().decode())


def integral(
    value: np.ndarray, channel: np.ndarray | None = None
) -> tuple[float, float]:
    """
    Computes an integral from the points of ``Sampler.generate``.

    Args:
        value: function multiplied by the weights of the points, shape (n, )
        channel: channels of the points, shape (n, ). Without them, the error is too large for a flow
            with several channels
    Returns:
        tuple with the integral and its error
    """
    library = Library()
    value = as_array("value", value, np.float64, (len(value),))
    channel = as_array("channel", channel, np.int64, (len(value),))
    result, error = ctypes.c_double(), ctypes.c_double()
    library._check(
        library._library.madnis_integral(
            ctypes.c_int64(len(value)),
            pointer(channel),
            pointer(value),
            ctypes.byref(result),
            ctypes.byref(error),
        )
    )
    return result.value, error.value


class Sampler(Library):
    """
    Samples from a trained flow that was saved with ``Integrator.export``, ``Flow.export`` or
    ``Trainer.save``. All functions compute the results in single precision if their first argument has
    the type float32, and in double precision otherwise.
    """

    _free = "madnis_free"

    def __init__(self, path: str | os.PathLike | ctypes.c_void_p, threads: int = 1):
        """
        Args:
            path: file with the trained flow, or an existing sampler of the library
            threads: number of threads
        """
        super().__init__()
        if isinstance(path, ctypes.c_void_p):
            self._handle = path
        else:
            path = os.fsencode(path)
            self._check(self._library.madnis_load(path, ctypes.byref(self._handle)))
        self._library.madnis_set_threads(self._handle, int(threads))
        self.dims = self._library.madnis_dims(self._handle)
        self.condition_dims = self._library.madnis_condition_dims(self._handle)
        self.channels = self._library.madnis_channels(self._handle)
        self.weight_dims = self._library.madnis_weight_dims(self._handle)
        self.channel_probs = np.empty(self.channels)
        self._library.madnis_channel_probs(self._handle, pointer(self.channel_probs))

    def _call(self, name: str, dtype: np.dtype, n: int, *arrays: np.ndarray | None):
        function = getattr(
            self._library, name + ("_f32" if dtype == np.float32 else "")
        )
        pointers = [pointer(array) for array in arrays]
        self._check(function(self._handle, ctypes.c_int64(n), *pointers))

    def _evaluate(self, name, inputs, channel, c) -> tuple[np.ndarray, np.ndarray]:
        dtype = np.float32 if np.asarray(inputs).dtype == np.float32 else np.float64
        n = len(inputs)
        inputs = as_array("the samples", inputs, dtype, (n, self.dims))
        if channel is not None:
            channel = np.broadcast_to(channel, (n,))
            channel = as_array("channel", channel, np.int64, (n,))
        c = as_array("c", c, dtype, (n, self.condition_dims))
        outputs, prob = np.empty((n, self.dims), dtype), np.empty(n, dtype)
        self._call(name, dtype, n, inputs, channel, c, outputs, prob)
        return outputs, prob

    def generate(
        self, n: int, seed: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generates points together with their weights, such that the integral of a function ``f`` is the
        mean of ``weight * f(x)``. The number of points of every channel is proportional to its
        probability, and the points are sorted by channel, so always use all of them.

        To use own random numbers, conditions or channel-dependent mappings, use ``sample`` and
        ``channel_weights`` instead.

        Args:
            n: number of points
            seed: seed for the random numbers. If None, the points are different for every call
        Returns:
            tuple with the points, shape (n, dims), their channels, shape (n, ), and their weights,
            shape (n, )
        """
        if seed is None:
            seed = int.from_bytes(os.urandom(8), "little")
        x, channel, weight = (
            np.empty((n, self.dims)),
            np.empty(n, np.int64),
            np.empty(n),
        )
        self._check(
            self._library.madnis_generate(
                self._handle,
                ctypes.c_int64(n),
                ctypes.c_uint64(seed),
                pointer(x),
                pointer(channel),
                pointer(weight),
            )
        )
        return x, channel, weight

    def select_channels(self, r: np.ndarray) -> np.ndarray:
        """
        Selects channels with the probabilities ``channel_probs``.

        Args:
            r: uniform random numbers, shape (n, )
        Returns:
            channel indices, shape (n, )
        """
        r = as_array("r", r, np.float64, (len(r),))
        channel = np.empty(len(r), np.int64)
        self._call("madnis_select_channels", np.float64, len(r), r, channel)
        return channel

    def sample(
        self,
        r: np.ndarray,
        channel: np.ndarray | int | None = None,
        c: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Maps uniform random numbers to samples.

        Args:
            r: uniform random numbers, shape (n, dims)
            channel: channels of the samples, shape (n, ), or one channel for all samples. Can be None
                if there is only one channel
            c: condition, shape (n, condition_dims), or None for an unconditional flow
        Returns:
            tuple with the samples, shape (n, dims), and their probability densities for the given
            channel, shape (n, )
        """
        return self._evaluate("madnis_sample", r, channel, c)

    def prob(
        self,
        x: np.ndarray,
        channel: np.ndarray | int | None = None,
        c: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Maps samples to uniform random numbers. This is the inverse of ``sample``.

        Args:
            x: samples, shape (n, dims)
            channel: channels of the samples, see ``sample``
            c: condition, shape (n, condition_dims), or None for an unconditional flow
        Returns:
            tuple with the random numbers, shape (n, dims), and the probability densities of the
            samples for the given channel, shape (n, )
        """
        return self._evaluate("madnis_prob", x, channel, c)

    def channel_weights(
        self, y: np.ndarray, prior: np.ndarray | None = None
    ) -> np.ndarray:
        """
        Computes the normalized channel weights.

        Args:
            y: input of the channel weight network, shape (n, weight_dims)
            prior: prior channel weights, shape (n, channels), or None
        Returns:
            channel weights, shape (n, channels)
        """
        dtype = np.float32 if np.asarray(y).dtype == np.float32 else np.float64
        n = len(y)
        # without a channel weight network, y is not used
        if self.weight_dims > 0:
            y = as_array("y", y, dtype, (n, self.weight_dims))
        else:
            y = None
        prior = as_array("prior", prior, dtype, (n, self.channels))
        alpha = np.empty((n, self.channels), dtype)
        self._call("madnis_channel_weights", dtype, n, y, prior, alpha)
        return alpha
