# MadNIS in C++, Fortran and Rust

There are two independent parts, which need neither Python nor PyTorch:

- **Sampling**: load a trained flow from a file, and generate points and their weights. The flow can be trained
  in PyTorch and saved with `integrator.export("flow.madnis")`.
- **Training**: train the flow for a function in the same program, and save it.

| language | interface | sampling | training |
|---|---|---|---|
| C and C++ | `madnis/native/madnis.h` | `examples/sample.cpp` | `examples/train.cpp` |
| Fortran | `fortran/madnis.f90` | `examples/sample.f90` | `examples/train.f90` |
| Rust | `rust` | `rust/examples/sample.rs` | `rust/examples/train.rs` |
| Python, only with numpy | `madnis.sampler.Sampler`, `madnis.trainer.Trainer` | `examples/sample.py` | `examples/train.py` |

Build the library and the examples for C++ and Fortran:

```sh
cmake -S interfaces -B build && cmake --build build
build/train_cpp flow.madnis     # or build/train_fortran, or python interfaces/examples/train_torch.py
build/sample_cpp flow.madnis    # or build/sample_fortran
```

For Rust, add `madnis = { git = "https://github.com/MadGraphTeam/madnis" }` to the dependencies in
`Cargo.toml`. The page "C++, Fortran and Rust" of the [documentation](https://madnis.madgraph.org) explains everything
step by step.
