C++, Fortran and Rust
=====================

There are several ways to use MadNIS with programs and functions in C, C++, Fortran and Rust. Training and
sampling are independent of each other:

- **Training**: a flow is trained for a function, and saved in a file. This can be done in Python with the
  ``Integrator``, or directly in your program.
- **Sampling**: the trained flow generates points and their weights. This can be done in Python, or your program
  loads the file.

The file with the flow is the only connection between both parts. It does not matter how the flow was trained, and
the file can be copied to another computer.

Which way is the best for me?
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - your situation
     - training
     - sampling
   * - Your function has a Python interface, and you work in Python
     - :ref:`Integrator <python-interface>`
     - ``Integrator``
   * - Your function has a Python interface or is available in PyTorch, but the points are needed in another program
     - :ref:`Integrator <python-interface>`
     - :ref:`in your program <sampling-program>`
   * - Your function is only available in your program
     - :ref:`in your program <training-program>`
     - :ref:`in your program <sampling-program>`
   * - Your function runs on a GPU, for example in CUDA C++ or CUDA Fortran
     - ``Integrator``, see :ref:`gpu-functions`
     - :ref:`in your program <sampling-program>`, on a CPU

The ``Integrator`` has more features than the training in your program, for example GPUs and channel dropping. The
training in your program needs neither Python nor PyTorch.

.. _python-interface:

Functions with a Python interface
---------------------------------

The ``Integrator`` can train a flow for every function that can be called from Python, for example with pybind11,
f2py, PyO3 or ctypes. Nothing else is needed, and the library below is not used. The integrand only has to convert
the points and the values:

.. code-block:: python

    import numpy as np
    import torch
    from madnis.integrator import Integrator

    # replace this by the function from your own module
    def function(x):
        return np.exp(-10 * np.square(x - 0.4).sum(axis=1)) * (1 + x[:, 0])

    def integrand(x):
        f = function(x.cpu().double().numpy())
        return torch.as_tensor(f, dtype=x.dtype, device=x.device)

    integrator = Integrator(integrand, dims=4)
    integrator.train(300)
    integrator.export("flow.madnis")  # only to sample in another program

The function gets all points of a batch in one array with the shape (points, components). Evaluate them in one
call, because a loop over the points in Python is slow. For a Fortran array with the shape (components, points),
use the transposed array, which does not copy the points.

Building the library
--------------------

To train or to sample in your program, you need a small library. It is the same for both parts, and has no
dependencies. Building it needs CMake and a C++ compiler, ``g++`` 11 or ``clang++`` 12 or
later. For Rust, skip this step.

.. code-block:: sh

   git clone https://github.com/MadGraphTeam/madnis.git
   cd madnis
   cmake -S interfaces -B build -DCMAKE_INSTALL_PREFIX=$HOME/madnis-library
   cmake --build build
   cmake --install build

The library is optimized for the CPU of this machine. If it has to run on other machines, for example on a
cluster, set an older architecture, for example ``-DMADNIS_ARCH=x86-64-v3`` for all x86 CPUs with AVX2.

Compile a C++ program ``sample.cpp`` or a Fortran program ``sample.f90`` with

.. code-block:: sh

   L=$HOME/madnis-library
   g++ -O2 sample.cpp -I$L/include -L$L/lib -lmadnis -Wl,-rpath,$L/lib -o sample
   gfortran -O2 sample.f90 -I$L/include -L$L/lib -lmadnis_fortran -lmadnis -Wl,-rpath,$L/lib -o sample

Use the same Fortran compiler for the library and for your program. To choose it, set
``-DCMAKE_Fortran_COMPILER=...`` in the first command for CMake.

With CMake, the library can be part of your project instead, without building it first:

.. code-block:: cmake

   include(FetchContent)
   FetchContent_Declare(madnis GIT_REPOSITORY https://github.com/MadGraphTeam/madnis.git SOURCE_SUBDIR interfaces)
   FetchContent_MakeAvailable(madnis)
   target_link_libraries(my_program PRIVATE madnis::madnis)  # or madnis::fortran

For Rust, add the library to ``Cargo.toml``. Cargo compiles it, which needs a C++ compiler:

.. code-block:: toml

   [dependencies]
   madnis = { git = "https://github.com/MadGraphTeam/madnis" }

In C, use the functions in the header ``madnis.h``. They have the same names as in C++ with the prefix
``madnis_`` for the sampling or ``madnis_trainer_`` for the training, and return zero if everything worked.

.. _sampling-program:

Sampling
--------

These programs load a flow from a file, for example ``./sample flow.madnis``, and compute the integral of a
function. They do not depend on how the flow was trained. The result is correct for every function, but the error
is only small if the flow was trained for a similar one.

See :doc:`sampler` for more functions, for example to use your own random numbers.

The file can come from the :ref:`training in your program <training-program>`, or from the ``Integrator``:

.. literalinclude:: ../../interfaces/examples/train_torch.py
   :language: python

This works for all flows with the default networks, except for discrete flows. It does not matter if the flow was
trained on a CPU or on a GPU.

C++
~~~

.. literalinclude:: ../../interfaces/examples/sample.cpp
   :language: cpp

Fortran
~~~~~~~

Arrays have the shape (components, points), and channels are counted from one.

.. literalinclude:: ../../interfaces/examples/sample.f90
   :language: fortran

Rust
~~~~

.. literalinclude:: ../../interfaces/rust/examples/sample.rs
   :language: rust

.. _training-program:

Training
--------

If your function has no Python interface, the flow can be trained in your program. The program asks for
points, evaluates its function, and returns the values. These programs train a flow with three channels for a
function in four dimensions, and save it, for example with ``./train flow.madnis``. To use your own function,
change ``function``, ``dims`` and ``channels``. For a function with only one peak, one channel is enough.

See :doc:`trainer` for all options, for prior channel weights, and for expensive functions.

C++
~~~

.. literalinclude:: ../../interfaces/examples/train.cpp
   :language: cpp

Fortran
~~~~~~~

.. literalinclude:: ../../interfaces/examples/train.f90
   :language: fortran

Rust
~~~~

.. literalinclude:: ../../interfaces/rust/examples/train.rs
   :language: rust

Both in one program
~~~~~~~~~~~~~~~~~~~

To use the flow directly after the training, no file is needed. ``trainer.sampler()`` returns the sampler, which
is ``call trainer%get_sampler(sampler)`` in Fortran and ``trainer.sampler()?`` in Rust.

Getting the best performance
----------------------------

For both parts:

- Set the number of threads. The default is one. It is the option ``threads`` of the trainer, and an argument when
  the sampler is loaded, or ``set_threads`` in Rust.
- Ask for many points at once, for example 1000 or more, and evaluate your function for all of them, if possible
  in parallel.

For the training:

- Use the VEGAS start, as in the programs above.
- If your function is expensive, use every point several times, see :doc:`trainer`.
- Train longer if the relative error of the integral is still large, and check it with the sampler.
