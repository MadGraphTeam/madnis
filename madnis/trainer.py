"""
Training of flows without PyTorch, for functions that are not written in PyTorch. Together with the C++
kernels, this module only needs numpy. The same interface is available for C, C++, Fortran and Rust.
"""

import ctypes
import os
from ctypes import byref, c_double, c_int64

import numpy as np

from .sampler import Library, Sampler, as_array, pointer


class Trainer(Library):
    """
    Trains a flow for a function that is evaluated by the program, and not by this class. In every
    training step, call ``sample`` to get points, evaluate the function, and give the values to
    ``train``.
    """

    _free = "madnis_trainer_free"

    def __init__(
        self,
        dims: int | None = None,
        channels: int = 1,
        path: str | os.PathLike | None = None,
        **options,
    ):
        """
        Args:
            dims: dimension of the integration space
            channels: number of channels
            path: if it is not None, continue the training of the flow in this file. Its dimension
                and number of channels are used
            options: further options, for example ``units=64`` or ``learning_rate=3e-4``. See
                ``native/madnis.h`` or the documentation for the complete list
        """
        super().__init__()
        text = " ".join(f"{name}={value}" for name, value in options.items()).encode()
        if path is None:
            self._check(
                self._library.madnis_trainer_create(
                    int(dims), int(channels), text, byref(self._handle)
                )
            )
        else:
            self._check(
                self._library.madnis_trainer_load(
                    os.fsencode(path), text, byref(self._handle)
                )
            )
        self.dims = self._library.madnis_trainer_dims(self._handle)
        self.channels = self._library.madnis_trainer_channels(self._handle)
        self.weight_dims = self._library.madnis_trainer_weight_dims(self._handle)

    def set_learning_rate(self, learning_rate: float):
        """Changes the learning rate, for example for a schedule"""
        self._library.madnis_trainer_set_learning_rate(
            self._handle, c_double(learning_rate)
        )

    def sample(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Samples the points for the next training step, with the same number of points in every
        channel.

        Args:
            n: number of points
        Returns:
            tuple with the points, shape (n, dims), and their channels, shape (n, )
        """
        x, channel = np.empty((n, self.dims)), np.empty(n, np.int64)
        self._check(
            self._library.madnis_trainer_sample(
                self._handle, c_int64(n), pointer(x), pointer(channel)
            )
        )
        return x, channel

    def train(
        self,
        f: np.ndarray,
        y: np.ndarray | None = None,
        prior: np.ndarray | None = None,
    ) -> float:
        """
        Does one training step for the points from ``sample``.

        Args:
            f: values of the function without the channel weights, shape (n, )
            y: input of the channel weight network, shape (n, weight_dims), or None if it is x
            prior: prior channel weights, shape (n, channels), or None
        Returns:
            value of the loss. It is nan if the function is zero for all points
        """
        loss = c_double()
        self._step("madnis_trainer_train", f, y, prior, byref(loss))
        return loss.value

    def adapt_grid(
        self,
        f: np.ndarray,
        y: np.ndarray | None = None,
        prior: np.ndarray | None = None,
    ):
        """
        Adapts a VEGAS grid to the points from ``sample`` and initializes the flow with it, which
        needs much less points than the training. This can only be done for a new flow, in the first
        steps instead of ``train``. The points for the next step are then sampled with the grid. See
        ``train`` for the arguments.
        """
        self._step("madnis_trainer_adapt_grid", f, y, prior)

    def _step(self, name: str, f: np.ndarray, y, prior, *args):
        """Calls a function of the library with the values for the sampled points"""
        n = len(f)
        f = as_array("f", f, np.float64, (n,))
        y = as_array("y", y, np.float64, (n, self.weight_dims))
        prior = as_array("prior", prior, np.float64, (n, self.channels))
        function = getattr(self._library, name)
        arrays = (pointer(array) for array in (f, y, prior))
        self._check(function(self._handle, c_int64(n), *arrays, *args))

    def replay(self, n: int) -> float:
        """
        Does one training step with points of former steps, which saves evaluations of an expensive
        function. This needs the option ``buffer``, the number of points that are stored per
        channel.

        Args:
            n: number of points
        Returns:
            value of the loss
        """
        loss = c_double()
        self._check(
            self._library.madnis_trainer_replay(self._handle, c_int64(n), byref(loss))
        )
        return loss.value

    def integral(self) -> tuple[float, float]:
        """
        Returns:
            tuple with the integral and its error from the last training steps
        """
        integral, error = c_double(), c_double()
        self._check(
            self._library.madnis_trainer_integral(
                self._handle, byref(integral), byref(error)
            )
        )
        return integral.value, error.value

    def sampler(self, threads: int = 1) -> Sampler:
        """
        Args:
            threads: number of threads of the sampler
        Returns:
            sampler with the current flow, which does not change if the training continues
        """
        handle = ctypes.c_void_p()
        self._check(self._library.madnis_trainer_sampler(self._handle, byref(handle)))
        return Sampler(handle, threads)

    def save(self, path: str | os.PathLike):
        """Saves the current flow in a file, which can be used by ``Sampler`` and ``Trainer``"""
        self._check(self._library.madnis_trainer_save(self._handle, os.fsencode(path)))
