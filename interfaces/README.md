# Sampling without python

These interfaces sample from a trained MadNIS flow in C, C++, Fortran and Rust. They need neither python
nor PyTorch. The flow is saved in python with `integrator.export("flow.madnis")` or
`flow.export("flow.madnis")`.

| language | interface | example |
|---|---|---|
| C and C++ | `madnis/native/madnis.h` | `examples/example.cpp` |
| Fortran | `fortran/madnis.f90` | `examples/example.f90` |
| Rust | `rust` | `rust/examples/example.rs` |
| python, only with numpy | `madnis.sampler.Sampler` | `examples/example.py` |

Build the library and the examples for C++ and Fortran:

```sh
cmake -S interfaces -B build && cmake --build build
python interfaces/examples/train.py flow.madnis
build/example_cpp flow.madnis
build/example_fortran flow.madnis
```

For Rust, add `madnis = { git = "https://github.com/MadGraphTeam/madnis" }` to the dependencies in
`Cargo.toml`. See the documentation for more information.
