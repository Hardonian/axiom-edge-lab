# axiom-edge-lab

Zero-heap `#![no_std]` Rust static liveness memory planner, formal non-aliasing verifier, C-ABI `cdylib` (`axiom-ffi`), and FIPS 180-4 SHA-256 proof-carrying compilation receipts for **StableHLO / OpenXLA / PJRT** edge targets (**Google Coral Edge TPU**, **AMD XDNA 2**, **Cloud TPU**).

## Quickstart

    cargo test --workspace
    cargo build --release
    python3 bridge/stablehlo_to_axiom.py examples/mlp_int8_coral.mlir coral
