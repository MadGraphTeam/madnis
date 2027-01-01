Training without Python
=======================

If the function is written in C, C++, Fortran or Rust, the flow can also be trained in the same program. The
program asks for points, evaluates the function in its own way, and returns the values. The training step is
the same as in the ``Integrator`` class. This needs neither Python nor PyTorch, and no interface between the
function and Python. See :doc:`sampler` to build the library and to use the trained flow.

.. code-block:: fortran

   use madnis
   type(madnis_trainer) :: trainer
   double precision :: x(4, 1000), f(1000)
   integer :: channel(1000), step

   call trainer%create(dims=4, channels=3, options="units=64 threads=8")
   do step = 1, 1000
      call trainer%sample(x, channel)
      ! compute f for all points
      call trainer%train(f)
   end do
   call trainer%save("flow.madnis")

.. code-block:: cpp

   #include "madnis.h"

   madnis::Trainer trainer(4, 3, "units=64 threads=8");
   std::vector<double> x(1000 * 4), f(1000);
   std::vector<int64_t> channel(1000);
   for (int step = 0; step < 1000; ++step) {
       trainer.sample(1000, x.data(), channel.data());
       // compute f for all points
       trainer.train(1000, f.data());
   }
   trainer.save("flow.madnis");

.. code-block:: rust

   let mut trainer = madnis::Trainer::new(4, 3, "units=64 threads=8")?;
   for _ in 0..1000 {
       let (x, channel) = trainer.sample(1000)?;
       let f: Vec<f64> = x.chunks(4).map(function).collect();
       trainer.train(&f, None, None)?;
   }
   trainer.save("flow.madnis")?;

In Python, this is useful for functions that are not written in PyTorch. Only numpy is needed:

.. code-block:: python

    import numpy as np
    from madnis.trainer import Trainer

    def function(x):
        return np.exp(-10 * np.square(x - 0.4).sum(axis=1)) * (1 + x[:, 0])

    trainer = Trainer(dims=4, channels=3, learning_rate=3e-3)
    for step in range(200):
        x, channel = trainer.sample(1000)
        loss = trainer.train(function(x))
    print(trainer.integral())
    trainer.save("flow.madnis")

Instead of using a file, ``trainer.sampler()`` returns a sampler with the current flow.

``integral`` is an estimate from the last training steps, to follow the training. For the final result, sample
new points with the trained flow, see :doc:`sampler`.

Function
--------

- The points of one step are sorted by channel, with the same number of points in every channel.
- The function can be zero, for example because of cuts, but not infinite or NaN. It can have any units.
- The function does not include the channel weights. By default, they are trained as a function of :math:`x`. If
  the channels map :math:`x` to different points :math:`y`, give these to ``train`` as input of the channel
  weights and set the option ``weight_dims`` to their dimension. The function then includes the Jacobian of the
  map. Prior channel weights are an additional argument. See :doc:`multi-channel` for the definitions.

Expensive functions
-------------------

For an expensive function, use the same points for several training steps. With the option ``buffer``, the last
points of every channel are stored, and ``replay`` does one more training step with some of them:

.. code-block:: python

    trainer = Trainer(dims=4, channels=3, buffer=10000)
    for step in range(50):
        x, channel = trainer.sample(1000)
        trainer.train(function(x))
        for _ in range(4):
            trainer.replay(1000)

Options
-------

The options have the form ``name=value``, separated by spaces. In Python, they are keyword arguments.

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

The options for the size of the networks can only be used for a new flow. To continue the training of a flow
from a file, use ``trainer%load(path, options)`` in Fortran, ``madnis::Trainer(path, options)`` in C++,
``Trainer::load(path, options)`` in Rust, and ``Trainer(path=path)`` in Python. The file does not contain the
state of the optimizer.

The ``Integrator`` class has more features, for example GPUs, discrete dimensions, channel dropping and the
initialization with a VEGAS grid. A flow that was trained there and saved with ``export`` can be used as well.
