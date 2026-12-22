// SPDX-License-Identifier: MIT
use axiom_core::{
    plan_static_memory, TensorSpec, MAX_TENSORS, TARGET_AMD_XDNA2, TARGET_CLOUD_TPU,
    TARGET_CORAL_EDGETPU,
};
use axiom_proof::{to_hex, Sha256};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CAxiomTensor {
    pub id: u32,
    pub size: usize,
    pub align: usize,
    pub birth: u32,
    pub death: u32,
}

#[repr(C)]
pub struct CAxiomReceipt {
    pub peak_bytes: usize,
    pub naive_bytes: usize,
    pub sram_limit_bytes: usize,
    pub receipt_hex: [u8; 65],
}

/// # Safety
/// For a valid count, non-null `tensors` must point to `count` initialized
/// elements and non-null `out` must be writable for one disjoint receipt.
/// Both pointers must be aligned and valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn axiom_plan_and_prove(
    target_id: u32,
    tensors: *const CAxiomTensor,
    count: usize,
    out: *mut CAxiomReceipt,
) -> i32 {
    if tensors.is_null() || out.is_null() || count == 0 || count > MAX_TENSORS {
        return -1;
    }
    let target = match target_id {
        0 => TARGET_CORAL_EDGETPU,
        1 => TARGET_AMD_XDNA2,
        2 => TARGET_CLOUD_TPU,
        _ => return -1,
    };

    let raw = core::slice::from_raw_parts(tensors, count);
    let mut specs = [TensorSpec { id: 0, size: 0, align: 1, birth: 0, death: 0 }; MAX_TENSORS];
    for (i, t) in raw.iter().enumerate() {
        specs[i] = TensorSpec {
            id: t.id,
            size: t.size,
            align: t.align,
            birth: t.birth,
            death: t.death,
        };
    }

    let plan = match plan_static_memory(&specs[..count], target) {
        Ok(p) => p,
        Err(_) => return -2,
    };
    if plan.verify(target).is_err() {
        return -3;
    }

    let mut hasher = Sha256::new();
    hasher.update(target.name.as_bytes());
    hasher.update(&(target.sram_bytes as u64).to_le_bytes());
    for a in plan.slice() {
        hasher.update(&a.id.to_le_bytes());
        hasher.update(&(a.offset as u64).to_le_bytes());
        hasher.update(&(a.size as u64).to_le_bytes());
        hasher.update(&a.birth.to_le_bytes());
        hasher.update(&a.death.to_le_bytes());
    }
    let hex = to_hex(hasher.finalize());

    (*out).peak_bytes = plan.peak_bytes;
    (*out).naive_bytes = plan.naive_bytes;
    (*out).sram_limit_bytes = target.sram_bytes;
    (&mut (*out).receipt_hex)[..64].copy_from_slice(&hex);
    (*out).receipt_hex[64] = 0;
    0
}
