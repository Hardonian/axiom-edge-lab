import { execFileSync } from "node:child_process";
import assert from "node:assert/strict";
import fs from "node:fs";
import { planLivenessV3 } from "../sdk/ts/dist/src/index.js";

const suffix = process.platform === "win32" ? ".exe" : "";
const lab = `target/release/axiom-lab${suffix}`;
const bin = fs.existsSync(lab) ? lab : `target/release/axiom-cli${suffix}`;

const sizes = [5242880, 2097152, 4194304, 1048576, 6291456];
const payload = JSON.stringify({ tensors: sizes.map((bytes, i) => ({ id: `t${i}`, bytes })) });
const intervals = sizes.map((s, i) => ({
  id: i,
  sizeBytes: BigInt(s),
  birthStep: i,
  deathStep: i + 1,
}));

for (const target of ["coral-edgetpu", "amd-xdna2", "cloud-tpu"]) {
  const raw = execFileSync(bin, ["--from-json", "-", "--target", target], {
    input: payload,
    encoding: "utf-8",
  }).trim();
  const rust = JSON.parse(raw);
  const ts = planLivenessV3(intervals, target);

  assert.equal(BigInt(rust.peak_sram_bytes), ts.peakSramBytes, `${target}: peak_sram_bytes mismatch`);
  assert.equal(BigInt(rust.spill_bytes), ts.spillBytes, `${target}: spill_bytes mismatch`);
  assert.equal(BigInt(rust.min_partitions), ts.minPartitions, `${target}: min_partitions mismatch`);
  assert.equal(rust.reused_buffers, ts.reusedBuffers, `${target}: reused_buffers mismatch`);
  assert.equal(rust.fits_in_sram, ts.fitsInSram, `${target}: fits_in_sram mismatch`);
  assert.equal(rust.proof_fnv1a, ts.proofFnv1aHex, `${target}: FNV-1a proof hash mismatch`);
  console.log(`[parity OK] ${target} -> proof_fnv1a=${ts.proofFnv1aHex} peak=${ts.peakSramBytes}B reused=${ts.reusedBuffers}`);
}
