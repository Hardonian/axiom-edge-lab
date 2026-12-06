//! Axiom Edge Lab v3.0.0 — Zero-heap (#![no_std], wasm32-safe) liveness-aware
//! SRAM buffer-reuse allocator, DMA aligner, and deterministic FNV-1a proof engine.

pub const MAX_TENSORS_V3: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct TargetProfileV3 {
    pub id: u32,
    pub sram_bytes: u64,
    pub dma_align: u64,
}

pub const V3_CORAL_EDGETPU: TargetProfileV3 = TargetProfileV3 {
    id: 1,
    sram_bytes: 8 * 1024 * 1024,
    dma_align: 64,
};

pub const V3_AMD_XDNA2: TargetProfileV3 = TargetProfileV3 {
    id: 2,
    sram_bytes: 32 * 1024 * 1024,
    dma_align: 64,
};

pub const V3_CLOUD_TPU: TargetProfileV3 = TargetProfileV3 {
    id: 3,
    sram_bytes: 16 * 1024 * 1024 * 1024,
    dma_align: 128,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct TensorIntervalV3 {
    pub id: u32,
    pub size_bytes: u64,
    pub birth_step: u32,
    pub death_step: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct AllocationSlotV3 {
    pub tensor_id: u32,
    pub offset_bytes: u64,
    pub aligned_size: u64,
    pub spilled: bool,
}

impl AllocationSlotV3 {
    pub const EMPTY: Self = Self {
        tensor_id: 0,
        offset_bytes: 0,
        aligned_size: 0,
        spilled: false,
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PlanReportV3 {
    pub target_id: u32,
    pub tensor_count: u32,
    pub naive_total_bytes: u64,
    pub peak_sram_bytes: u64,
    pub sram_budget_bytes: u64,
    pub spill_bytes: u64,
    pub min_partitions: u64,
    pub reused_buffers: u32,
    pub fits_in_sram: bool,
    pub proof_fnv1a: u64,
}

#[inline]
pub const fn align_up_u64(value: u64, align: u64) -> u64 {
    if align <= 1 {
        return value;
    }
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value.saturating_add(align - rem)
    }
}

#[inline]
const fn fnv1a_mix(mut hash: u64, val: u64) -> u64 {
    hash ^= val;
    hash.wrapping_mul(0x100000001b3)
}

#[inline]
const fn intervals_overlap(a: &TensorIntervalV3, b: &TensorIntervalV3) -> bool {
    a.birth_step <= b.death_step && b.birth_step <= a.death_step
}

/// Deterministic zero-heap linear-scan interval allocator with first-fit hole reuse.
/// Writes per-tensor offsets into `out_slots` and returns a proof-carrying `PlanReportV3`.
pub fn plan_liveness_v3(
    intervals: &[TensorIntervalV3],
    target: TargetProfileV3,
    out_slots: &mut [AllocationSlotV3; MAX_TENSORS_V3],
) -> PlanReportV3 {
    let count = if intervals.len() > MAX_TENSORS_V3 {
        MAX_TENSORS_V3
    } else {
        intervals.len()
    };

    let mut naive_total: u64 = 0;
    let mut peak_sram: u64 = 0;
    let mut spill_bytes: u64 = 0;
    let mut reused_buffers: u32 = 0;
    let mut hash: u64 = 0xcbf29ce484222325;
    hash = fnv1a_mix(hash, target.id as u64);
    hash = fnv1a_mix(hash, target.sram_bytes);

    let mut i = 0;
    while i < count {
        let cur = intervals[i];
        let aligned = align_up_u64(cur.size_bytes, target.dma_align);
        naive_total = naive_total.saturating_add(aligned);

        // First-fit offset search avoiding any overlapping live tensor
        let mut candidate_offset: u64 = 0;
        let mut moved = true;
        while moved {
            moved = false;
            let mut j = 0;
            while j < i {
                let prev_slot = out_slots[j];
                if !prev_slot.spilled && intervals_overlap(&cur, &intervals[j]) {
                    let prev_end = prev_slot.offset_bytes.saturating_add(prev_slot.aligned_size);
                    let cand_end = candidate_offset.saturating_add(aligned);
                    if candidate_offset < prev_end && prev_slot.offset_bytes < cand_end {
                        candidate_offset = align_up_u64(prev_end, target.dma_align);
                        moved = true;
                    }
                }
                j += 1;
            }
        }

        let end_offset = candidate_offset.saturating_add(aligned);
        let spilled = end_offset > target.sram_bytes;
        if spilled {
            spill_bytes = spill_bytes.saturating_add(aligned);
        } else {
            if candidate_offset < peak_sram {
                reused_buffers += 1;
            }
            if end_offset > peak_sram {
                peak_sram = end_offset;
            }
        }

        out_slots[i] = AllocationSlotV3 {
            tensor_id: cur.id,
            offset_bytes: if spilled { 0 } else { candidate_offset },
            aligned_size: aligned,
            spilled,
        };

        hash = fnv1a_mix(hash, cur.id as u64);
        hash = fnv1a_mix(hash, aligned);
        hash = fnv1a_mix(hash, out_slots[i].offset_bytes);
        hash = fnv1a_mix(hash, if spilled { 1 } else { 0 });
        i += 1;
    }

    let min_partitions = if target.sram_bytes == 0 || naive_total == 0 {
        1
    } else if spill_bytes == 0 {
        1
    } else {
        (naive_total.saturating_add(target.sram_bytes - 1)) / target.sram_bytes
    };

    PlanReportV3 {
        target_id: target.id,
        tensor_count: count as u32,
        naive_total_bytes: naive_total,
        peak_sram_bytes: peak_sram,
        sram_budget_bytes: target.sram_bytes,
        spill_bytes,
        min_partitions,
        reused_buffers,
        fits_in_sram: spill_bytes == 0,
        proof_fnv1a: hash,
    }
}

/// C-ABI / WASM32 exported entrypoint for single-target quick envelope verification.
#[no_mangle]
pub extern "C" fn axiom_v3_align_up(value: u64, align: u64) -> u64 {
    align_up_u64(value, align)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v3_reuses_non_overlapping_buffers_with_zero_spill() {
        let intervals = [
            TensorIntervalV3 { id: 0, size_bytes: 5 * 1024 * 1024, birth_step: 0, death_step: 1 },
            TensorIntervalV3 { id: 1, size_bytes: 5 * 1024 * 1024, birth_step: 2, death_step: 3 },
        ];
        let mut slots = [AllocationSlotV3::EMPTY; MAX_TENSORS_V3];
        let rep = plan_liveness_v3(&intervals, V3_CORAL_EDGETPU, &mut slots);
        assert!(rep.fits_in_sram);
        assert_eq!(rep.naive_total_bytes, 10 * 1024 * 1024);
        assert_eq!(rep.peak_sram_bytes, 5 * 1024 * 1024);
        assert_eq!(slots[0].offset_bytes, 0);
        assert_eq!(slots[1].offset_bytes, 0);
        assert_eq!(rep.reused_buffers, 1);
    }

    #[test]
    fn v3_spills_overlapping_tensors_exceeding_coral_sram() {
        let intervals = [
            TensorIntervalV3 { id: 0, size_bytes: 6 * 1024 * 1024, birth_step: 0, death_step: 3 },
            TensorIntervalV3 { id: 1, size_bytes: 6 * 1024 * 1024, birth_step: 1, death_step: 2 },
        ];
        let mut slots = [AllocationSlotV3::EMPTY; MAX_TENSORS_V3];
        let rep = plan_liveness_v3(&intervals, V3_CORAL_EDGETPU, &mut slots);
        assert!(!rep.fits_in_sram);
        assert_eq!(rep.spill_bytes, 6 * 1024 * 1024);
        assert!(slots[1].spilled);
        assert_eq!(rep.min_partitions, 2);
    }

    #[test]
    fn v3_cloud_tpu_handles_16gib_on_32bit_and_64bit() {
        let intervals = [
            TensorIntervalV3 { id: 0, size_bytes: 6 * 1024 * 1024 * 1024, birth_step: 0, death_step: 2 },
            TensorIntervalV3 { id: 1, size_bytes: 6 * 1024 * 1024 * 1024, birth_step: 1, death_step: 3 },
        ];
        let mut slots = [AllocationSlotV3::EMPTY; MAX_TENSORS_V3];
        let rep = plan_liveness_v3(&intervals, V3_CLOUD_TPU, &mut slots);
        assert!(rep.fits_in_sram);
        assert_eq!(rep.peak_sram_bytes, 12 * 1024 * 1024 * 1024);
        assert_eq!(rep.spill_bytes, 0);
    }
}
