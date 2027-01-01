Sampling without Python
=======================

A trained flow can be saved in a file to sample from it in C, C++, Fortran, Rust, or in Python with numpy only,
without PyTorch. The training is also possible in these languages, see :doc:`trainer`.

.. code-block:: python

    import torch
    from madnis.integrator import Integrand, Integrator

    def integrand_func(x, channel):
        return torch.exp(-10 * (x - 0.4).square().sum(dim=1)) * (1 + x[:, 0])

    integrator = Integrator(Integrand(integrand_func, input_dim=4, channel_count=3))
    integrator.train(300)
    integrator.export("flow.madnis")

The file contains the flow, the probabilities of the channels and the channel weight network. If you use a
flow without the ``Integrator``, call ``flow.export`` instead. The flow must have a uniform latent space, no
mapping, and the default subnets with (leaky) ReLU activation. Discrete flows are not supported.

Definitions
-----------

The sampler maps uniform random numbers :math:`r` to points :math:`x` with the probability density
:math:`q(x)`, such that

.. math::

   \int \mathrm{d}x \, f(x) = \left\langle \frac{f(x)}{q(x)} \right\rangle \; .

With several channels :math:`i`, the density :math:`q_i(x)` is the one of the given channel, and the channel
weights :math:`\alpha_i(x)` are normalized,

.. math::

   \int \mathrm{d}x \, f(x)
   = \sum_i \left\langle \frac{\alpha_i(x) f(x)}{q_i(x)} \right\rangle_{x \sim q_i}
   = \left\langle \frac{\alpha_i(x) f(x)}{P_i \, q_i(x)} \right\rangle_{i \sim P, \, x \sim q_i} \; .

The channels are selected with the probabilities :math:`P_i`, which are determined from the variances during
the training. For an integral, use the first form and evenly spaced numbers to select the channels, like in the
examples. This fixes the number of points per channel, and the error can be much smaller than for channels
that are selected independently.

Python
------

This computes the same integral without PyTorch:

.. code-block:: python

    import numpy as np
    from madnis.sampler import Sampler

    def function(x):
        return np.exp(-10 * np.square(x - 0.4).sum(axis=1)) * (1 + x[:, 0])

    sampler = Sampler("flow.madnis", threads=4)
    n = 100000
    # evenly spaced numbers fix the number of points per channel
    channel = sampler.select_channels((np.arange(n) + np.random.rand()) / n)
    x, q = sampler.sample(np.random.rand(n, sampler.dims), channel)
    alpha = sampler.channel_weights(x)[np.arange(n), channel]
    weight = alpha * function(x) / q
    print(sum(weight[channel == i].mean() for i in range(sampler.channels)))

If the channel weight network has other inputs than the point :math:`x`, pass them to ``channel_weights``.

C and C++
---------

The header ``madnis/native/madnis.h`` contains the C functions and a class for C++. Build the library with

.. code-block:: sh

   cmake -S interfaces -B build -DCMAKE_INSTALL_PREFIX=/my/folder
   cmake --build build
   cmake --install build

By default, it is optimized for the CPU of this machine. If it has to run on other machines, set an older
architecture, for example ``-DMADNIS_ARCH=x86-64-v3`` for all x86 CPUs with AVX2.

.. code-block:: cpp

   #include "madnis.h"

   const madnis::Sampler sampler("flow.madnis");
   std::vector<double> r(n * sampler.dims()), x(n * sampler.dims()), q(n);
   std::vector<int64_t> channel(n);
   // fill r and channel
   sampler.sample(n, r.data(), channel.data(), x.data(), q.data());

Fortran
-------

The same library contains the module ``madnis``, if there is a Fortran compiler. Channels are counted from
one, and the arrays have the shape (components, points).

.. code-block:: fortran

   use madnis
   type(madnis_sampler) :: sampler
   double precision :: r(4, 1000), x(4, 1000), q(1000)
   integer :: channel(1000)

   call sampler%load("flow.madnis")
   ! fill r and channel
   call sampler%sample(r, x, q, channel)

Rust
----

Add ``madnis = { git = "https://github.com/MadGraphTeam/madnis" }`` to the dependencies in ``Cargo.toml``. This
needs a C++ compiler.

.. code-block:: rust

   let sampler = madnis::Sampler::load("flow.madnis")?;
   let mut x = vec![0.0; n * sampler.dims()];
   let mut q = vec![0.0; n];
   sampler.sample(&r, Some(&channel), None, &mut x, &mut q)?;

Speed
-----

- Evaluate many points at once, for example 1000. A single point takes about as long as 5 to 8 points in a large
  batch. If your program asks for one point at a time, fill an array with points and use it until it is empty.
- All functions are also available in single precision, which is about two times faster. The matrix element can
  still be evaluated in double precision.
- By default, one thread is used. Several threads can use the same sampler at the same time.

The folder ``interfaces/examples`` contains a complete example for every language.
