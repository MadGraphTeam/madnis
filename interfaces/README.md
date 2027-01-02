# MadNIS in C++, Fortran and Rust

With these interfaces, MadNIS flows can be trained in C, C++, Fortran and Rust, for functions in the same
program. They also sample from trained flows. They need neither Python nor PyTorch. Flows that were trained in
Python and saved with `integrator.export("flow.madnis")` or `flow.export("flow.madnis")` can be used as well.

| language | interface | examples |
|---|---|---|
| C and C++ | `madnis/native/madnis.h` | `examples/train.cpp`, `examples/example.cpp` |
| Fortran | `fortran/madnis.f90` | `examples/train.f90`, `examples/example.f90` |
| Rust | `rust` | `rust/examples/train.rs`, `rust/examples/example.rs` |
| Python, only with numpy | `madnis.trainer.Trainer`, `madnis.sampler.Sampler` | `examples/train.py`, `examples/example.py` |

Build the library and the examples for C++ and Fortran:

```sh
cmake -S interfaces -B build && cmake --build build
build/train_cpp flow.madnis      # or build/train_fortran
build/example_cpp flow.madnis    # or build/example_fortran
```

For Rust, add `madnis = { git = "https://github.com/MadGraphTeam/madnis" }` to the dependencies in
`Cargo.toml`. The page "C++, Fortran and Rust" of the [documentation](https://madnis.madgraph.org) explains everything
step by step.
