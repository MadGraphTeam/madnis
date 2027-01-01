// Compiles the C++ library. The environment variable MADNIS_ARCH sets the CPU architecture for -march on
// x86, e.g. x86-64-v3 for all CPUs with AVX2. By default, it is the one of this machine.
use std::env;

fn main() {
    let source = "../../madnis/native";
    let mut build = cc::Build::new();
    build.cpp(true).std("c++17").opt_level(3).warnings(false);
    build.file(format!("{source}/kernels.cpp"));
    // the same options as in setup.py
    for flag in [
        "-ffp-contract=fast",
        "-fno-math-errno",
        "-fno-trapping-math",
        "-fno-strict-aliasing",
        "-fvisibility=hidden",
    ] {
        build.flag(flag);
    }
    if env::var("CARGO_CFG_TARGET_ARCH").unwrap() == "x86_64" {
        let arch = env::var("MADNIS_ARCH").unwrap_or_else(|_| "native".into());
        build.flag(format!("-march={arch}"));
    }
    build.compile("madnis");
    for file in ["kernels.cpp", "transforms.h", "sampler.h", "trainer.h", "vegas.h", "madnis.h"] {
        println!("cargo:rerun-if-changed={source}/{file}");
    }
    println!("cargo:rerun-if-env-changed=MADNIS_ARCH");
}
