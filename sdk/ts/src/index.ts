export * from "./types.js";
export * from "./planner.js";
import type { AcceleratorTarget, AxiomReceiptV3 } from "./types.js";

export function isAcceleratorTarget(value: unknown): value is AcceleratorTarget {
  return value === "coral-edgetpu" || value === "amd-xdna2" || value === "cloud-tpu";
}

export function isAxiomReceiptV3(value: unknown): value is AxiomReceiptV3 {
  if (typeof value !== "object" || value === null) return false;
  const r = value as Record<string, unknown>;
  return (
    typeof r["schema_version"] === "string" &&
    typeof r["mlir_sha256"] === "string" &&
    isAcceleratorTarget(r["target"]) &&
    typeof r["engine_mode"] === "string" &&
    typeof r["receipt_sha256"] === "string" &&
    /^[a-f0-9]{64}$/.test(r["receipt_sha256"])
  );
}
