Trainer
=======

The trainer trains flows directly in programs written in C, C++, Fortran and Rust. The training step is the same as
in the ``Integrator`` class, which should be used in Python. This page describes the options and functions of the
trainer. See :doc:`other-languages` to build the library and for complete programs.

The program asks for points, evaluates the function in its own way, and returns the values. The examples on this
page are in C++, but the functions have the same names in all languages (only ``sampler`` is called ``get_sampler``
in Fortran):

.. code-block:: cpp

   madnis::Trainer trainer(dims, channels, "learning_rate=3e-3 threads=8");
   for (int step = 0; step < 1000; ++step) {
       trainer.sample(n, x.data());
       // compute the values f of the function for the n points
       const double loss = trainer.train(n, f.data());
   }
   trainer.save("flow.madnis");

``trainer.integral()`` returns an estimate of the integral from the last training steps, to follow the training. For
the final result, generate new points with the trained flow, see :doc:`sampler`.

Function
--------

- The points of one step are sorted by channel, with the same number of points in every channel.
- The function can be zero, for example because of cuts, but not infinite or NaN. It can have any units.
- The function does not include the channel weights. By default, they are trained as a function of :math:`x`. If
  the channels map :math:`x` to different points :math:`y`, give these to ``train`` as input of the channel
  weights and set the option ``weight_dims`` to their dimension. The function then includes the Jacobian of the
  map. Prior channel weights are an additional argument. See :doc:`multi-channel` for the definitions.

Fast start with VEGAS
---------------------

As in Python, the flow can be initialized with a VEGAS grid, which needs far fewer points than the training. To
do this, call ``adapt_grid`` instead of ``train`` in the first steps. The points for the next step are then
sampled with the grid. This is most useful for functions with narrow peaks:

.. code-block:: cpp

   if (step < 5) trainer.adapt_grid(n, f.data());
   else trainer.train(n, f.data());

``adapt_grid`` has the same arguments as ``train``, but does not return a loss. It can only be used for a new
flow, before the first call of ``train``. It can be useful to take more points in these steps.

Expensive functions
-------------------

For an expensive function, use the same points for several training steps. With the option ``buffer``, the last
points of every channel are stored, and ``replay`` does one more training step with some of them:

.. code-block:: cpp

   madnis::Trainer trainer(dims, channels, "buffer=10000");
   // in every step
   trainer.train(n, f.data());
   for (int i = 0; i < 4; ++i) trainer.replay(n);

The points from the steps with ``adapt_grid`` are stored as well.

Options
-------

The options have the form ``name=value``, separated by spaces.

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - option
     - default
     - meaning
   * - ``learning_rate``
     - 1e-3
     - learning rate of the Adam optimizer. ``set_learning_rate`` changes it during the training
   * - ``threads``
     - 1
     - number of threads
   * - ``seed``
     - 0
     - for the initial flow and the points
   * - ``precision``
     - single
     - ``single`` or ``double``, used inside of the library. All arguments have double precision
   * - ``loss``
     - see meaning
     - ``kl`` for the KL divergence, the default for one channel. ``variance`` for the stratified variance, the
       default for several channels. Only this one trains the channel weights
   * - ``buffer``
     - 0
     - number of points per channel that are stored for ``replay``
   * - ``history``
     - 20
     - number of training steps that are used for the integral and the channel probabilities
   * - ``units``, ``layers``
     - 32, 3
     - size of the subnets
   * - ``bins``
     - 10
     - number of spline bins
   * - ``spline``
     - rqs
     - ``rqs``, ``quadratic`` or ``affine``
   * - ``weight_dims``
     - ``dims``
     - input dimension of the channel weights, or 0 for channel weights that are not trained
   * - ``weight_units``, ``weight_layers``
     - 32, 3
     - size of the channel weight network
   * - ``vegas_bins``
     - 64
     - number of bins per dimension of the VEGAS grid, at least ``bins``
   * - ``vegas_damping``
     - 0.7
     - large values lead to a fast adaptation of the grid, small ones to a stable one

The options for the size of the networks can only be used for a new flow. To continue the training of a flow
from a file, use ``trainer%load(path, options)`` in Fortran, ``madnis::Trainer(path, options)`` in C++, and
``Trainer::load(path, options)`` in Rust. The file does not contain the state of the optimizer.

The ``Integrator`` class in Python has more features, for example GPUs, discrete dimensions and channel dropping.

.. _gpu-functions:

Functions on GPUs
-----------------

The library runs on CPUs. If the function runs on a GPU, train the flow with PyTorch and the ``Integrator``
class, which has CUDA kernels for the flow. The function can still be written in CUDA C++ or CUDA Fortran. It
gets the pointers to the GPU memory of PyTorch, so nothing is copied. For example, compile this function as a
shared library:

.. code-block:: cpp

   // x with shape (n, 4) and f with shape (n) are in the memory of the GPU
   extern "C" void function(int64_t n, const double* x, double* f);

Then use it as the integrand:

.. skip: next

.. code-block:: python

    import ctypes
    import torch
    from madnis.integrator import Integrator

    library = ctypes.CDLL("./libfunction.so")

    def integrand(x):
        x = x.contiguous()
        f = torch.empty(len(x), dtype=x.dtype, device=x.device)
        library.function(
            ctypes.c_int64(len(x)),
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(f.data_ptr()),
        )
        return f

    integrator = Integrator(integrand, dims=4, device="cuda", dtype=torch.float64)
    integrator.train(1000)
    integrator.export("flow.madnis")

PyTorch does not wait for the GPU. The order of all operations is still correct if the function uses the default
stream of CUDA. Otherwise, call ``torch.cuda.synchronize()`` before the function, and let the function wait
until it is finished.
