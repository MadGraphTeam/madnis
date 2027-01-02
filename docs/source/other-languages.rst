C++, Fortran and Rust
=====================

MadNIS can be used directly in programs written in C, C++, Fortran and Rust, for the training and for the
sampling. This needs neither Python nor PyTorch, only a small library without dependencies. The program asks for
points, evaluates its own function, and returns the values.

The library runs on CPUs. For functions on GPUs, the flow is trained in Python:

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - function in
     - CPU
     - GPU
   * - PyTorch
     - :doc:`Integrator <first-steps>`
     - ``Integrator`` with ``device="cuda"``
   * - Python with numpy
     - :doc:`Trainer <trainer>`, or ``Integrator``
     - not possible
   * - C, C++, Fortran, Rust
     - this page
     - a short Python script, see :ref:`gpu-functions`

Building the library
--------------------

This needs CMake and a C++ compiler, ``g++`` 11 or ``clang++`` 12 or later. For Rust, skip this step.

.. code-block:: sh

   git clone https://github.com/MadGraphTeam/madnis.git
   cd madnis
   cmake -S interfaces -B build -DCMAKE_INSTALL_PREFIX=$HOME/madnis-library
   cmake --build build
   cmake --install build

The library is optimized for the CPU of this machine. If it has to run on other machines, for example on a
cluster, set an older architecture, for example ``-DMADNIS_ARCH=x86-64-v3`` for all x86 CPUs with AVX2.

The following programs train a flow with three channels for a function in four dimensions, compute its integral,
and save the flow. To use your own function, change ``function``, ``dims`` and ``channels``. For a function with
only one peak, one channel is enough.

C++
---

.. literalinclude:: ../../interfaces/examples/train.cpp
   :language: cpp

.. code-block:: sh

   L=$HOME/madnis-library
   g++ -O2 train.cpp -I$L/include -L$L/lib -lmadnis -Wl,-rpath,$L/lib -o train
   ./train flow.madnis

With CMake, the library can be part of your project instead, without building it first:

.. code-block:: cmake

   include(FetchContent)
   FetchContent_Declare(madnis GIT_REPOSITORY https://github.com/MadGraphTeam/madnis.git SOURCE_SUBDIR interfaces)
   FetchContent_MakeAvailable(madnis)
   target_link_libraries(my_program PRIVATE madnis::madnis)  # or madnis::fortran

In C, use the functions in the header ``madnis.h``, which have the same names with the prefix ``madnis_`` or
``madnis_trainer_``, for example ``madnis_trainer_train``. They return zero if everything worked.

Fortran
-------

.. literalinclude:: ../../interfaces/examples/train.f90
   :language: fortran

.. code-block:: sh

   L=$HOME/madnis-library
   gfortran -O2 train.f90 -I$L/include -L$L/lib -lmadnis_fortran -lmadnis -Wl,-rpath,$L/lib -o train
   ./train flow.madnis

Arrays have the shape (components, points), and channels are counted from one. Use the same Fortran compiler for
the library and for your program. To choose it, set ``-DCMAKE_Fortran_COMPILER=...`` in the first command for
CMake.

Rust
----

Add the library to ``Cargo.toml``. Cargo compiles it, which needs a C++ compiler:

.. code-block:: toml

   [dependencies]
   madnis = { git = "https://github.com/MadGraphTeam/madnis" }

.. literalinclude:: ../../interfaces/rust/examples/train.rs
   :language: rust

Using a saved flow
------------------

The file can be used in all languages and in Python, also for a flow that was trained in Python and saved with
``integrator.export("flow.madnis")``. In C++, for example, replace ``trainer.sampler()`` with
``madnis::Sampler sampler("flow.madnis")``. The folder ``interfaces/examples`` contains a complete program for
this in every language.

Getting the best performance
----------------------------

- Set the number of threads with the option ``threads``. The default is one.
- Ask for many points at once, for example 1000 or more, and evaluate your function for all of them, if possible
  in parallel.
- Use the VEGAS start, as in the programs above.
- If your function is expensive, use every point several times, see :doc:`trainer`.
- Train longer if the relative error of the integral is still large, and check it with the sampler.

The pages :doc:`trainer` and :doc:`sampler` describe all options and functions.
