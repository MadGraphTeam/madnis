Sampler
=======

The sampler uses a trained flow without PyTorch, in C, C++, Fortran, Rust, or in Python with numpy only. The flow
comes from a :doc:`trainer` in the same program, or from a file. This page describes its functions. See :doc:`other-languages` to
build the library and for complete programs.

A flow that was trained in Python is saved with ``export``:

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

Points with weights
-------------------

``generate`` returns points together with their weights. The integral of a function is the mean of the weight
multiplied by the function, and ``integral`` also computes the error:

.. code-block:: python

    import numpy as np
    from madnis.sampler import Sampler, integral

    def function(x):
        return np.exp(-10 * np.square(x - 0.4).sum(axis=1)) * (1 + x[:, 0])

    sampler = Sampler("flow.madnis", threads=4)
    x, channel, weight = sampler.generate(100000)
    print(integral(weight * function(x), channel))

In C++, Fortran and Rust, the same functions have a seed as an argument. Use another one for every call, because
the same seed gives the same points. The points are sorted by channel, so always use all of them.

Own random numbers
------------------

The other functions are needed for own random numbers, for conditions, and if the channels use different mappings
of the random numbers. ``sample`` maps uniform random numbers :math:`r` to points :math:`x` with the probability
density :math:`q(x)`, such that

.. math::

   \int \mathrm{d}x \, f(x) = \left\langle \frac{f(x)}{q(x)} \right\rangle \; .

With several channels :math:`i`, the density :math:`q_i(x)` is the one of the given channel, and the channel
weights :math:`\alpha_i(x)` are normalized,

.. math::

   \int \mathrm{d}x \, f(x)
   = \sum_i \left\langle \frac{\alpha_i(x) f(x)}{q_i(x)} \right\rangle_{x \sim q_i}
   = \left\langle \frac{\alpha_i(x) f(x)}{P_i \, q_i(x)} \right\rangle_{i \sim P, \, x \sim q_i} \; .

The channels are selected with the probabilities :math:`P_i`, which are determined from the variances during
the training. For an integral, use the first form and evenly spaced numbers to select the channels. This fixes
the number of points per channel, and the error can be much smaller than for channels that are selected
independently.

Here the channels are selected by hand:

.. code-block:: python

    n = 100000
    # evenly spaced numbers fix the number of points per channel
    channel = sampler.select_channels((np.arange(n) + np.random.rand()) / n)
    x, q = sampler.sample(np.random.rand(n, sampler.dims), channel)
    alpha = sampler.channel_weights(x)[np.arange(n), channel]
    weight = alpha * function(x) / q
    print(sum(weight[channel == i].mean() for i in range(sampler.channels)))

If the channel weight network has other inputs than the point :math:`x`, pass them to ``channel_weights``.

Speed
-----

- Evaluate many points at once, for example 1000. A single point takes about as long as 5 to 8 points in a large
  batch. If your program asks for one point at a time, fill an array with points and use it until it is empty.
- ``generate`` evaluates the flow in single precision. The other functions are available in single and double
  precision, and double precision takes about two times longer.
- By default, one thread is used. Several threads can use the same sampler at the same time.
