// SPDX-License-Identifier: MIT
use axiom_core::{v3::*, *};

const LIMIT: TargetProfile = TargetProfile {
    sram_bytes: usize::MAX,
    ..TARGET_CLOUD_TPU
};

#[test]
fn cloud_budgets_follow_pointer_width() {
    assert_eq!(
        TARGET_CLOUD_TPU.sram_bytes,
        usize::try_from(16u64 << 30).unwrap_or(usize::MAX)
    );
    assert_eq!(V3_CLOUD_TPU.sram_bytes, 16u64 << 30);
}

#[test]
fn alignment_cannot_wrap_into_an_occupied_buffer() {
    let specs = [
        TensorSpec {
            size: usize::MAX,
            ..TensorSpec::EMPTY
        },
        TensorSpec {
            size: 1,
            ..TensorSpec::EMPTY
        },
    ];
    assert!(matches!(
        plan_static_memory(&specs, LIMIT),
        Err(PlanError::ExceedsSram { .. })
    ));
}

#[test]
fn verification_rejects_an_unrepresentable_end() {
    let mut plan = plan_static_memory(
        &[TensorSpec {
            size: usize::MAX,
            ..TensorSpec::EMPTY
        }],
        LIMIT,
    )
    .unwrap();
    plan.allocations[0].offset = LIMIT.dma_align;
    assert_eq!(plan.verify(LIMIT), Err(VerifyError::OutOfBounds(0)));
}

#[test]
fn spill_cost_counts_the_full_inclusive_lifetime() {
    let specs = [
        TensorSpec {
            id: 1,
            size: 128,
            death: u32::MAX,
            ..TensorSpec::EMPTY
        },
        TensorSpec {
            id: 2,
            size: 128,
            ..TensorSpec::EMPTY
        },
    ];
    let plan = plan_with_spill(
        &specs,
        TargetProfile {
            sram_bytes: 128,
            ..LIMIT
        },
    )
    .unwrap();
    assert_eq!(plan.spilled_ids[0], 1);
}

#[test]
fn partition_ceiling_for_large_aligned_sizes() {
    for target in [V3_CORAL_EDGETPU, V3_AMD_XDNA2, V3_CLOUD_TPU] {
        let size = u64::MAX - (target.dma_align - 1);
        let interval = TensorIntervalV3 {
            id: 0,
            size_bytes: size,
            birth_step: 0,
            death_step: 0,
        };
        let mut slots = [AllocationSlotV3::EMPTY; MAX_TENSORS_V3];
        let report = plan_liveness_v3(&[interval], target, &mut slots);
        assert_eq!(report.min_partitions, size / target.sram_bytes + 1);
    }
}
