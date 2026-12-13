# Development

## Build and test

Use an Apple Silicon Mac, Rust, CMake, Xcode developer tools, Git, curl
and jq. The release was tested with Rust 1.99.1, macOS/Xcode 27.2 and
MLX 0.32.2. Build dependencies are pinned by Cargo.lock.

```sh
cargo fmt --check
cargo check --release --locked --all-targets
cargo test --release --locked --all-targets
cargo build --release --locked
target/release/ideogram46 --help
```

Some checkpoint tests use local model files if present. For a full
numerical regression, obtain the official model using the downloader,
then follow [Benchmarks](../benchmarks/README.md).

## Dependency maintenance

The project source is Apache-2.0; dependencies retain their own licenses.
See [NOTICE](../NOTICE) for directly adapted upstream code. The locked
Apple Silicon package inventory was checked against OSV on 2026-12-13.
The result contained RUSTSEC-2024-0436 (paste 1.0.15 is unmaintained;
not a reported exploitable vulnerability). It is a transitive
compile-time dependency of metal, mlx-rs and tokenizers. The metal
dependency also uses block 0.1.6, for which Rust reports a future
compatibility warning. Retain the qualified lockfile until upstream
updates can be tested. An advisory scan is not a complete security audit.

Before changing dependencies, repeat the full RGB regression and review
the resulting lockfile. Never include weights, access tokens or
generated images in source releases.
