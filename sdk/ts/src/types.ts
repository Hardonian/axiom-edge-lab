export type AcceleratorTarget = "coral-edgetpu" | "amd-xdna2" | "cloud-tpu";

export interface TargetProfileV3 {
  readonly id: number;
  readonly name: AcceleratorTarget;
  readonly sramBytes: bigint;
  readonly dmaAlign: bigint;
}

export interface TensorIntervalV3 {
  readonly id: number;
  readonly sizeBytes: bigint;
  readonly birthStep: number;
  readonly deathStep: number;
}

export interface AllocationSlotV3 {
  readonly tensorId: number;
  readonly offsetBytes: bigint;
  readonly alignedSize: bigint;
  readonly spilled: boolean;
}

export interface PlanReportV3 {
  readonly target: AcceleratorTarget;
  readonly tensorCount: number;
  readonly naiveTotalBytes: bigint;
  readonly peakSramBytes: bigint;
  readonly sramBudgetBytes: bigint;
  readonly spillBytes: bigint;
  readonly minPartitions: bigint;
  readonly reusedBuffers: number;
  readonly fitsInSram: boolean;
  readonly proofFnv1aHex: string;
  readonly slots: readonly AllocationSlotV3[];
}

export interface AxiomReceiptV3 {
  readonly schema_version: string;
  readonly mlir_sha256: string;
  readonly target: AcceleratorTarget;
  readonly engine_mode: string;
  readonly receipt_sha256: string;
}
