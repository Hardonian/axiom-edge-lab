# axiom-edge-lab

Zero-heap `#![no_std]` Rust static liveness memory planner, formal non-aliasing verifier, C-ABI `cdylib` (`axiom-ffi`), and FIPS 180-4 SHA-256 proof-carrying compilation receipts for **StableHLO / OpenXLA / PJRT** edge targets (**Google Coral Edge TPU**, **AMD XDNA 2**, **Cloud TPU**).

## Quickstart

    cargo test --workspace
    cargo build --release
    python3 bridge/stablehlo_to_axiom.py examples/mlp_int8_coral.mlir coral

<!-- AXIOM_BENCH_START -->
## Live v3.0.0 Proof-Carrying StableHLO Benchmarks

| Model | Target | Engine | Fits SRAM | Partitions | Receipt |
| :--- | :--- | :--- | :--- | :--- | :--- |
| vit_tiny_sample | coral-edgetpu | deterministic-fallback | True | 1 | `908a449fd244` |
| vit_tiny_sample | amd-xdna2 | deterministic-fallback | True | 1 | `ac7b0629e8c5` |
| vit_tiny_sample | cloud-tpu | deterministic-fallback | True | 1 | `8a74846a45ed` |
| mobilenet_v2_edge | coral-edgetpu | deterministic-fallback | True | 1 | `53e7342a0325` |
| mobilenet_v2_edge | amd-xdna2 | deterministic-fallback | True | 1 | `bb7a6920121b` |
| mobilenet_v2_edge | cloud-tpu | deterministic-fallback | True | 1 | `351510b1044b` |
| gemma_2b_block | coral-edgetpu | deterministic-fallback | False | 25 | `ae545a435472` |
| gemma_2b_block | amd-xdna2 | deterministic-fallback | False | 7 | `ca7f6054dbac` |
| gemma_2b_block | cloud-tpu | deterministic-fallback | False | 2 | `5b4c932daf16` |
<!-- AXIOM_BENCH_END -->
