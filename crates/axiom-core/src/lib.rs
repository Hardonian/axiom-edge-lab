#![no_std]

pub const MAX_TENSORS: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetProfile {
    pub name: &'static str,
    pub sram_bytes: usize,
    pub dma_align: usize,
}

pub const TARGET_CORAL_EDGETPU: TargetProfile = TargetProfile {
    name: "coral-edgetpu",
    sram_bytes: 8 * 1024 * 1024, // 8 MiB on-chip SRAM
    dma_align: 64,
};

pub const TARGET_AMD_XDNA2: TargetProfile = TargetProfile {
    name: "amd-xdna2",
    sram_bytes: 16 * 1024 * 1024, // 16 MiB tile SRAM budget
    dma_align: 128,
};

pub const TARGET_CLOUD_TPU: TargetProfile = TargetProfile {
    name: "cloud-tpu",
    sram_bytes: 16 * 1024 * 1024 * 1024, // 16 GiB HBM
    dma_align: 128,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorSpec {
    pub id: u32,
    pub size: usize,
    pub align: usize,
    pub birth: u32,
    pub death: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Allocation {
    pub id: u32,
    pub offset: usize,
    pub size: usize,
    pub align: usize,
    pub birth: u32,
    pub death: u32,
}

impl Allocation {
    const EMPTY: Self = Self { id: 0, offset: 0, size: 0, align: 1, birth: 0, death: 0 };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanError {
    TooManyTensors,
    InvalidAlign,
    InvalidLifetime,
    ExceedsSram { required: usize, limit: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyError {
    Misaligned(u32),
    OutOfBounds(u32),
    AliasingOverlap(u32, u32),
}

pub struct MemoryPlan {
    pub allocations: [Allocation; MAX_TENSORS],
    pub len: usize,
    pub peak_bytes: usize,
    pub naive_bytes: usize,
}

impl MemoryPlan {
    pub fn slice(&self) -> &[Allocation] {
        &self.allocations[..self.len]
    }

    pub fn verify(&self, target: TargetProfile) -> Result<(), VerifyError> {
        let allocs = self.slice();
        for (i, a) in allocs.iter().enumerate() {
            let eff_align = if a.align > target.dma_align { a.align } else { target.dma_align };
            if a.offset % eff_align != 0 {
                return Err(VerifyError::Misaligned(a.id));
            }
            if a.offset.saturating_add(a.size) > target.sram_bytes {
                return Err(VerifyError::OutOfBounds(a.id));
            }
            for b in &allocs[i + 1..] {
                let time_overlap = a.birth <= b.death && b.birth <= a.death;
                if time_overlap {
                    let a_end = a.offset + a.size;
                    let b_end = b.offset + b.size;
                    if a.offset < b_end && b.offset < a_end {
                        return Err(VerifyError::AliasingOverlap(a.id, b.id));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Zero-heap greedy largest-first liveness-interval buffer planner.
pub fn plan_static_memory(specs: &[TensorSpec], target: TargetProfile) -> Result<MemoryPlan, PlanError> {
    if specs.len() > MAX_TENSORS {
        return Err(PlanError::TooManyTensors);
    }

    let mut order = [0usize; MAX_TENSORS];
    let mut naive_bytes = 0usize;
    for (i, s) in specs.iter().enumerate() {
        if !s.align.is_power_of_two() || !target.dma_align.is_power_of_two() {
            return Err(PlanError::InvalidAlign);
        }
        if s.death < s.birth {
            return Err(PlanError::InvalidLifetime);
        }
        naive_bytes = naive_bytes.saturating_add(s.size);
        order[i] = i;
    }

    // Insertion-sort indices by tensor size descending (zero heap)
    for i in 1..specs.len() {
        let key = order[i];
        let mut j = i;
        while j > 0 && specs[order[j - 1]].size < specs[key].size {
            order[j] = order[j - 1];
            j -= 1;
        }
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
            cand = (cand + eff_align - 1) & !(eff_align - 1);
            let cand_end = cand.checked_add(s.size).ok_or(PlanError::ExceedsSram {
                required: usize::MAX,
                limit: target.sram_bytes,
            })?;

            let mut bumped = false;
            for p in &allocations[..placed] {
                let time_overlap = s.birth <= p.death && p.birth <= s.death;
                if time_overlap {
                    let p_end = p.offset + p.size;
                    if cand < p_end && p.offset < cand_end {
                        cand = p_end;
                        bumped = true;
                        break;
                    }
                }
            }
            if !bumped {
                if cand_end > target.sram_bytes {
                    return Err(PlanError::ExceedsSram {
                        required: cand_end,
                        limit: target.sram_bytes,
                    });
                }
                if cand_end > peak_bytes {
                    peak_bytes = cand_end;
                }
                allocations[placed] = Allocation {
                    id: s.id,
                    offset: cand,
                    size: s.size,
                    align: eff_align,
                    birth: s.birth,
                    death: s.death,
                };
                placed += 1;
                break;
            }
        }
    }

    Ok(MemoryPlan { allocations, len: placed, peak_bytes, naive_bytes })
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
        assert_eq!(plan.naive_bytes, 3072);
        assert_eq!(plan.peak_bytes, 2048); // Tensor 3 reuses Tensor 1's slot
        assert_eq!(plan.verify(TARGET_CORAL_EDGETPU), Ok(()));
    }
}
