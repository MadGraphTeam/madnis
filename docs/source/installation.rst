Installation
============

You can either install the latest release using pip::

    pip install madnis

or clone the repository and install the package in dev mode::

    # clone the repository
    git clone https://github.com/madgraph-ml/madnis.git
    # then install in dev mode
    cd madnis
    pip install --editable .

MadNIS contains C++ kernels that make the training on CPUs several times faster. The packages for Linux
and macOS already include them. If the package is installed from the repository, they are compiled
during the installation, which needs a C++ compiler, i.e. ``g++`` 11 or ``clang++`` 12 or later.
Without a compiler, MadNIS is installed without the kernels and only uses PyTorch. You can check
whether they are available using::

    python -c "from madnis.native import cpu_library; print(cpu_library())"
