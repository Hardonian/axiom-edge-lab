import test from "node:test";
import assert from "node:assert/strict";
import { planLivenessV3, isAxiomReceiptV3, alignUpU64 } from "../src/index.js";

test("reuses non-overlapping buffers on coral-edgetpu with zero spill", () => {
  const rep = planLivenessV3(
    [
      { id: 0, sizeBytes: 5n * 1024n * 1024n, birthStep: 0, deathStep: 1 },
      { id: 1, sizeBytes: 5n * 1024n * 1024n, birthStep: 2, deathStep: 3 },
    ],
    "coral-edgetpu",
  );
  assert.equal(rep.fitsInSram, true);
  assert.equal(rep.peakSramBytes, 5n * 1024n * 1024n);
  assert.equal(rep.reusedBuffers, 1);
  assert.equal(rep.proofFnv1aHex.length, 16);
});

test("spills overlapping tensors exceeding coral-edgetpu 8 MiB SRAM", () => {
  const rep = planLivenessV3(
    [
      { id: 0, sizeBytes: 6n * 1024n * 1024n, birthStep: 0, deathStep: 3 },
      { id: 1, sizeBytes: 6n * 1024n * 1024n, birthStep: 1, deathStep: 2 },
    ],
    "coral-edgetpu",
  );
  assert.equal(rep.fitsInSram, false);
  assert.equal(rep.spillBytes, 6n * 1024n * 1024n);
  assert.equal(rep.minPartitions, 2n);
});

test("validates DMA alignment and receipt guard", () => {
  assert.equal(alignUpU64(65n, 64n), 128n);
  assert.equal(
    isAxiomReceiptV3({
      schema_version: "1.0.0",
      mlir_sha256: "a".repeat(64),
      target: "amd-xdna2",
      engine_mode: "axiom-cli-native",
      receipt_sha256: "b".repeat(64),
    }),
    true,
  );
});
