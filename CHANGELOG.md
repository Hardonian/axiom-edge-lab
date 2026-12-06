# Changelog

## v3.1.0
- Added zero-dependency stdio MCP (JSON-RPC 2.0) server mode (`axiom-lab --mcp`) exposing `plan_liveness_v3` to AI agents.
- Added cross-runtime Rust <-> TypeScript bit-exact FNV-1a proof parity gate (`scripts/verify_parity.mjs`) in CI.
- Added automated `SHA256SUMS.txt` cryptographic release manifest to GitHub Releases.

## v3.0.0
- **Zero-heap `#![no_std]` Liveness Allocator (`axiom_core::v3`)**: First-fit interval-graph buffer reuse, 64-bit `u64` DMA alignment, deterministic FNV-1a proof hashing, and `wasm32` C-ABI exports (`axiom_v3_align_up`).
- **Native CLI Integration (`axiom-cli`)**: `--from-json` now invokes `axiom_core::v3::plan_liveness_v3` directly on StableHLO tensor graphs with zero external crate dependencies.
- **Strict TypeScript SDK (`@hardonian/axiom-edge-sdk`)**: Bit-exact `BigInt` FNV-1a and liveness-allocator parity with Rust `v3.rs`, runtime receipt type guards, and Node test suite (`sdk/ts/tests/sdk.test.ts`).
- **End-to-End CI/CD Release Pipeline**: Automated `x86_64`, `aarch64`, `wasm32`, and TypeScript SDK verification with automatic tarball attachment to GitHub Releases.
