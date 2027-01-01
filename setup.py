"""
Builds the optional C++ kernels in madnis/native. If this fails, for example because there is no C++
compiler, the package is installed without them and only uses PyTorch. The environment variable
MADNIS_NATIVE=0 builds a pure python package.
"""

import os
import platform

from setuptools import Extension, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_ext import build_ext

NATIVE = os.environ.get("MADNIS_NATIVE", "1") != "0"
FLAGS = ["-O3", "-std=c++17", "-fvisibility=hidden", "-ffp-contract=fast"]
FLAGS += ["-fno-math-errno", "-fno-trapping-math", "-fno-strict-aliasing", "-g0"]
# one library for every instruction set, the best one is selected at runtime
VERSIONS = {"base": []}
if platform.machine() in ("x86_64", "AMD64"):
    VERSIONS["avx2"] = ["-march=x86-64-v3"]
    VERSIONS["avx512"] = ["-march=x86-64-v4"]


class BuildKernels(build_ext):
    """Builds normal shared libraries that do not depend on the python version"""

    def get_ext_filename(self, name):
        return super().get_ext_filename(name).split(".")[0] + ".so"

    def get_export_symbols(self, ext):
        return ext.export_symbols


class KernelWheel(bdist_wheel):
    """The wheels depend on the platform, but not on the python version"""

    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = not NATIVE

    def get_tag(self):
        if not NATIVE:
            return super().get_tag()
        return "py3", "none", super().get_tag()[2]


setup(
    ext_modules=[
        Extension(
            f"madnis.native._kernels_{version}",
            sources=["madnis/native/kernels.cpp"],
            depends=[
                f"madnis/native/{name}.h"
                for name in ("transforms", "sampler", "trainer", "vegas", "madnis")
            ],
            extra_compile_args=FLAGS + flags,
            language="c++",
            optional=True,
        )
        for version, flags in VERSIONS.items()
        if NATIVE
    ],
    cmdclass={"build_ext": BuildKernels, "bdist_wheel": KernelWheel},
)
