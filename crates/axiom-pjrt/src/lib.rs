// SPDX-License-Identifier: MIT
use axiom_core::{plan_with_spill, TensorSpec, MAX_TENSORS, TARGET_AMD_XDNA2, TARGET_CLOUD_TPU, TARGET_CORAL_EDGETPU};
use axiom_proof::{to_hex, Sha256};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PjrtTensorSpec { pub id: u32, pub size: usize, pub align: usize, pub birth: u32, pub death: u32 }

#[repr(C)]
pub struct PjrtCompileReceipt { pub sram_peak_bytes: usize, pub naive_bytes: usize, pub spilled_tensors: usize, pub spilled_bytes: usize, pub receipt_hex: [u8; 65] }

#[repr(C)]
pub struct PjrtApiVersion { pub major: i32, pub minor: i32 }

#[repr(C)]
pub struct PjrtApi {
    pub struct_size: usize,
    pub api_version: PjrtApiVersion,
    pub compile_and_prove: unsafe extern "C" fn(u32, *const PjrtTensorSpec, usize, *mut PjrtCompileReceipt) -> i32,
}

unsafe extern "C" fn pjrt_compile_and_prove(target_id: u32, tensors: *const PjrtTensorSpec, count: usize, out: *mut PjrtCompileReceipt) -> i32 {
    if tensors.is_null() || out.is_null() || count == 0 || count > MAX_TENSORS { return -1; }
    let target = match target_id { 0 => TARGET_CORAL_EDGETPU, 1 => TARGET_AMD_XDNA2, 2 => TARGET_CLOUD_TPU, _ => return -1 };
    let raw = core::slice::from_raw_parts(tensors, count);
    let mut specs = [TensorSpec::EMPTY; MAX_TENSORS];
    for (i, t) in raw.iter().enumerate() { specs[i] = TensorSpec { id: t.id, size: t.size, align: t.align, birth: t.birth, death: t.death }; }
    let sp = match plan_with_spill(&specs[..count], target) { Ok(s) => s, Err(_) => return -2 };
    if sp.plan.verify(target).is_err() { return -3; }
    let mut h = Sha256::new();
    h.update(b"PJRT-AXIOM-V1:");
    h.update(target.name.as_bytes());
    for a in sp.plan.slice() { h.update(&a.id.to_le_bytes()); h.update(&(a.offset as u64).to_le_bytes()); }
    let hex = to_hex(h.finalize());
    (*out).sram_peak_bytes = sp.plan.peak_bytes;
    (*out).naive_bytes = sp.total_naive_bytes;
    (*out).spilled_tensors = sp.spilled_len;
    (*out).spilled_bytes = sp.spilled_bytes;
    let dst = &mut *core::ptr::addr_of_mut!((*out).receipt_hex);
    dst[..64].copy_from_slice(&hex);
    dst[64] = 0;
    0
}

static PJRT_API_INSTANCE: PjrtApi = PjrtApi {
    struct_size: core::mem::size_of::<PjrtApi>(),
    api_version: PjrtApiVersion { major: 0, minor: 62 },
    compile_and_prove: pjrt_compile_and_prove,
};

#[no_mangle]
pub extern "C" fn GetPjrtApi() -> *const PjrtApi { &PJRT_API_INSTANCE }
