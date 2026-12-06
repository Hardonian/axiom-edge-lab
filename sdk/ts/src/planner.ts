import type {
  AcceleratorTarget,
  AllocationSlotV3,
  PlanReportV3,
  TargetProfileV3,
  TensorIntervalV3,
} from "./types.js";

const FNV_OFFSET = 0xcbf29ce484222325n;
const FNV_PRIME = 0x100000001b3n;
const U64_MASK = 0xffffffffffffffffn;

export const TARGET_PROFILES_V3: Readonly<Record<AcceleratorTarget, TargetProfileV3>> = {
  "coral-edgetpu": { id: 1, name: "coral-edgetpu", sramBytes: 8n * 1024n * 1024n, dmaAlign: 64n },
  "amd-xdna2": { id: 2, name: "amd-xdna2", sramBytes: 32n * 1024n * 1024n, dmaAlign: 64n },
  "cloud-tpu": { id: 3, name: "cloud-tpu", sramBytes: 16n * 1024n * 1024n * 1024n, dmaAlign: 128n },
};

export function alignUpU64(value: bigint, align: bigint): bigint {
  if (align <= 1n) return value;
  const rem = value % align;
  return rem === 0n ? value : value + (align - rem);
}

function fnv1aMix(hash: bigint, val: bigint): bigint {
  return ((hash ^ (val & U64_MASK)) * FNV_PRIME) & U64_MASK;
}

function intervalsOverlap(a: TensorIntervalV3, b: TensorIntervalV3): boolean {
  return a.birthStep <= b.deathStep && b.birthStep <= a.deathStep;
}

export function planLivenessV3(
  intervals: readonly TensorIntervalV3[],
  targetName: AcceleratorTarget,
): PlanReportV3 {
  const target = TARGET_PROFILES_V3[targetName];
  const slots: AllocationSlotV3[] = [];
  let naiveTotal = 0n;
  let peakSram = 0n;
  let spillBytes = 0n;
  let reusedBuffers = 0;
  let hash = fnv1aMix(fnv1aMix(FNV_OFFSET, BigInt(target.id)), target.sramBytes);

  for (let i = 0; i < intervals.length; i++) {
    const cur = intervals[i];
    if (!cur) continue;
    const aligned = alignUpU64(cur.sizeBytes, target.dmaAlign);
    naiveTotal += aligned;

    let candidateOffset = 0n;
    let moved = true;
    while (moved) {
      moved = false;
      for (let j = 0; j < i; j++) {
        const prevSlot = slots[j];
        const prevInt = intervals[j];
        if (prevSlot && prevInt && !prevSlot.spilled && intervalsOverlap(cur, prevInt)) {
          const prevEnd = prevSlot.offsetBytes + prevSlot.alignedSize;
          const candEnd = candidateOffset + aligned;
          if (candidateOffset < prevEnd && prevSlot.offsetBytes < candEnd) {
            candidateOffset = alignUpU64(prevEnd, target.dmaAlign);
            moved = true;
          }
        }
      }
    }

    const endOffset = candidateOffset + aligned;
    const spilled = endOffset > target.sramBytes;
    if (spilled) {
      spillBytes += aligned;
    } else {
      if (candidateOffset < peakSram) reusedBuffers += 1;
      if (endOffset > peakSram) peakSram = endOffset;
    }

    const slot: AllocationSlotV3 = {
      tensorId: cur.id,
      offsetBytes: spilled ? 0n : candidateOffset,
      alignedSize: aligned,
      spilled,
    };
    slots.push(slot);

    hash = fnv1aMix(hash, BigInt(cur.id));
    hash = fnv1aMix(hash, aligned);
    hash = fnv1aMix(hash, slot.offsetBytes);
    hash = fnv1aMix(hash, spilled ? 1n : 0n);
  }

  const minPartitions =
    naiveTotal === 0n || spillBytes === 0n
      ? 1n
      : (naiveTotal + target.sramBytes - 1n) / target.sramBytes;

  return {
    target: targetName,
    tensorCount: intervals.length,
    naiveTotalBytes: naiveTotal,
    peakSramBytes: peakSram,
    sramBudgetBytes: target.sramBytes,
    spillBytes,
    minPartitions,
    reusedBuffers,
    fitsInSram: spillBytes === 0n,
    proofFnv1aHex: hash.toString(16).padStart(16, "0"),
    slots,
  };
}
