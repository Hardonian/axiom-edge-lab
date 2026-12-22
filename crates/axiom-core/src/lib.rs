// SPDX-License-Identifier: MIT
#![no_std]

pub const MAX_TENSORS: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetProfile {
    pub name: &'static str,
    pub sram_bytes: usize,
    pub dma_align: usize,
}

pub const TARGET_CORAL_EDGETPU: TargetProfile = TargetProfile { name: "coral-edgetpu", sram_bytes: 8 * 1024 * 1024, dma_align: 64 };
pub const TARGET_AMD_XDNA2: TargetProfile = TargetProfile { name: "amd-xdna2", sram_bytes: 16 * 1024 * 1024, dma_align: 128 };
#[cfg(target_pointer_width = "64")]
pub const TARGET_CLOUD_TPU: TargetProfile = TargetProfile { name: "cloud-tpu", sram_bytes: 16 * 1024 * 1024 * 1024, dma_align: 128 };
#[cfg(not(target_pointer_width = "64"))]
pub const TARGET_CLOUD_TPU: TargetProfile = TargetProfile { name: "cloud-tpu", sram_bytes: usize::MAX, dma_align: 128 };

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorSpec { pub id: u32, pub size: usize, pub align: usize, pub birth: u32, pub death: u32 }
impl TensorSpec { pub const EMPTY: Self = Self { id: 0, size: 0, align: 1, birth: 0, death: 0 }; }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Allocation { pub id: u32, pub offset: usize, pub size: usize, pub align: usize, pub birth: u32, pub death: u32 }
impl Allocation { const EMPTY: Self = Self { id: 0, offset: 0, size: 0, align: 1, birth: 0, death: 0 }; }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanError { TooManyTensors, InvalidAlign, InvalidLifetime, ExceedsSram { required: usize, limit: usize } }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyError { Misaligned(u32), OutOfBounds(u32), AliasingOverlap(u32, u32) }

pub struct MemoryPlan { pub allocations: [Allocation; MAX_TENSORS], pub len: usize, pub peak_bytes: usize, pub naive_bytes: usize }
pub struct SpillPlan { pub plan: MemoryPlan, pub spilled_ids: [u32; MAX_TENSORS], pub spilled_len: usize, pub spilled_bytes: usize, pub total_naive_bytes: usize }

impl MemoryPlan {
    pub fn slice(&self) -> &[Allocation] { &self.allocations[..self.len] }
    pub fn verify(&self, target: TargetProfile) -> Result<(), VerifyError> {
        let allocs = self.slice();
        for a in allocs {
            let eff_align = if a.align > target.dma_align { a.align } else { target.dma_align };
            if a.offset % eff_align != 0 { return Err(VerifyError::Misaligned(a.id)); }
            if a.offset.checked_add(a.size).is_none_or(|end| end > target.sram_bytes) {
                return Err(VerifyError::OutOfBounds(a.id));
            }
        }
        // Validate both ends before using them in overlap comparisons.
        for (i, a) in allocs.iter().enumerate() {
            for b in &allocs[i + 1..] {
                if a.birth <= b.death && b.birth <= a.death && a.offset < b.offset + b.size && b.offset < a.offset + a.size {
                    return Err(VerifyError::AliasingOverlap(a.id, b.id));
                }
            }
        }
        Ok(())
    }
}

pub fn plan_static_memory(specs: &[TensorSpec], target: TargetProfile) -> Result<MemoryPlan, PlanError> {
    if specs.len() > MAX_TENSORS { return Err(PlanError::TooManyTensors); }
    let mut order = [0usize; MAX_TENSORS];
    let mut naive_bytes = 0usize;
    for (i, s) in specs.iter().enumerate() {
        if !s.align.is_power_of_two() || !target.dma_align.is_power_of_two() { return Err(PlanError::InvalidAlign); }
        if s.death < s.birth { return Err(PlanError::InvalidLifetime); }
        naive_bytes = naive_bytes.saturating_add(s.size);
        order[i] = i;
    }
    for i in 1..specs.len() {
        let key = order[i];
        let mut j = i;
        while j > 0 && specs[order[j - 1]].size < specs[key].size { order[j] = order[j - 1]; j -= 1; }
        order[j] = key;
    }
    let mut allocations = [Allocation::EMPTY; MAX_TENSORS];
    let mut placed = 0usize;
    let mut peak_bytes = 0usize;
    for &idx in &order[..specs.len()] {
        let s = specs[idx];
        let eff_align = if s.align > target.dma_align { s.align } else { target.dma_align };
        let mut cand = 0usize;
        loop {
            cand = cand.checked_next_multiple_of(eff_align)
                .ok_or(PlanError::ExceedsSram { required: usize::MAX, limit: target.sram_bytes })?;
            let cand_end = cand.checked_add(s.size).ok_or(PlanError::ExceedsSram { required: usize::MAX, limit: target.sram_bytes })?;
            let mut bumped = false;
            for p in &allocations[..placed] {
                if s.birth <= p.death && p.birth <= s.death && cand < p.offset + p.size && p.offset < cand_end {
                    cand = p.offset + p.size;
                    bumped = true;
                    break;
                }
            }
            if !bumped {
                if cand_end > target.sram_bytes { return Err(PlanError::ExceedsSram { required: cand_end, limit: target.sram_bytes }); }
                if cand_end > peak_bytes { peak_bytes = cand_end; }
                allocations[placed] = Allocation { id: s.id, offset: cand, size: s.size, align: eff_align, birth: s.birth, death: s.death };
                placed += 1;
                break;
            }
        }
    }
    Ok(MemoryPlan { allocations, len: placed, peak_bytes, naive_bytes })
}

pub fn plan_with_spill(specs: &[TensorSpec], target: TargetProfile) -> Result<SpillPlan, PlanError> {
    if specs.len() > MAX_TENSORS { return Err(PlanError::TooManyTensors); }
    let mut active = [TensorSpec::EMPTY; MAX_TENSORS];
    let mut active_len = specs.len();
    let mut total_naive_bytes = 0usize;
    for (i, &s) in specs.iter().enumerate() { active[i] = s; total_naive_bytes = total_naive_bytes.saturating_add(s.size); }
    let mut spilled_ids = [0u32; MAX_TENSORS];
    let mut spilled_len = 0usize;
    let mut spilled_bytes = 0usize;
    loop {
        match plan_static_memory(&active[..active_len], target) {
            Ok(plan) => return Ok(SpillPlan { plan, spilled_ids, spilled_len, spilled_bytes, total_naive_bytes }),
            Err(PlanError::ExceedsSram { .. }) if active_len > 0 => {
                let mut victim = 0usize;
                let mut max_cost: u128 = 0;
                for (i, tensor) in active[..active_len].iter().enumerate() {
                    let lifetime = u128::from(tensor.death - tensor.birth) + 1;
                    let cost = (tensor.size as u128) * lifetime;
                    if cost >= max_cost { max_cost = cost; victim = i; }
                }
                spilled_ids[spilled_len] = active[victim].id;
                spilled_len += 1;
                spilled_bytes = spilled_bytes.saturating_add(active[victim].size);
                active[victim] = active[active_len - 1];
                active_len -= 1;
            }
            Err(e) => return Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reuses_non_overlapping_buffers_and_verifies() {
        let specs = [
            TensorSpec { id: 1, size: 1024, align: 64, birth: 0, death: 2 },
            TensorSpec { id: 2, size: 1024, align: 64, birth: 1, death: 3 },
            TensorSpec { id: 3, size: 1024, align: 64, birth: 3, death: 5 },
        ];
        let plan = plan_static_memory(&specs, TARGET_CORAL_EDGETPU).unwrap();
        assert_eq!(plan.peak_bytes, 2048);
        assert_eq!(plan.verify(TARGET_CORAL_EDGETPU), Ok(()));
    }
    #[test]
    fn spills_oversized_tensors_to_fit_coral_sram() {
        let mb = 1024 * 1024;
        let specs = [
            TensorSpec { id: 1, size: 5 * mb, align: 64, birth: 0, death: 6 },
            TensorSpec { id: 2, size: 4 * mb, align: 64, birth: 1, death: 4 },
            TensorSpec { id: 3, size: 3 * mb, align: 64, birth: 2, death: 5 },
        ];
        let sp = plan_with_spill(&specs, TARGET_CORAL_EDGETPU).unwrap();
        assert_eq!(sp.spilled_len, 1);
        assert_eq!(sp.spilled_ids[0], 1);
        assert!(sp.plan.peak_bytes <= TARGET_CORAL_EDGETPU.sram_bytes);
        assert_eq!(sp.plan.verify(TARGET_CORAL_EDGETPU), Ok(()));
    }
}

pub mod v3;
