use std::io::{self, Read};
use axiom_core::{plan_static_memory, plan_with_spill, TensorSpec, TARGET_AMD_XDNA2, TARGET_CLOUD_TPU, TARGET_CORAL_EDGETPU};
use axiom_proof::{to_hex, Sha256};

fn main() {
    // [v3.0.0] Native --from-json bridge invoking axiom_core::v3::plan_liveness_v3
    {
        let args: Vec<String> = std::env::args().collect();
        if args.iter().any(|a| a == "--help" || a == "-h") {
            println!("axiom-cli v3.0.0: --from-json <-|path> --target <coral-edgetpu|amd-xdna2|cloud-tpu>");
        }
        if let Some(pos) = args.iter().position(|a| a == "--from-json") {
            use std::io::Read;
            use axiom_core::v3::{
                AllocationSlotV3, TensorIntervalV3, MAX_TENSORS_V3,
                V3_AMD_XDNA2, V3_CLOUD_TPU, V3_CORAL_EDGETPU, plan_liveness_v3,
            };
            let src = args.get(pos + 1).map(|s| s.as_str()).unwrap_or("-");
            let target_name = args.iter().position(|a| a == "--target")
                .and_then(|i| args.get(i + 1)).map(|s| s.as_str()).unwrap_or("coral-edgetpu");
            let target = match target_name {
                "amd-xdna2" => V3_AMD_XDNA2,
                "cloud-tpu" => V3_CLOUD_TPU,
                _ => V3_CORAL_EDGETPU,
            };
            let mut buf = String::new();
            if src == "-" {
                std::io::stdin().read_to_string(&mut buf).expect("stdin read failed");
            } else {
                buf = std::fs::read_to_string(src).expect("json file read failed");
            }
            // Zero-dep extraction of `"bytes": <u64>` from stablehlo-extract JSON
            let mut intervals = [TensorIntervalV3 { id: 0, size_bytes: 0, birth_step: 0, death_step: 0 }; MAX_TENSORS_V3];
            let mut count = 0usize;
            let mut rest = buf.as_str();
            while let Some(idx) = rest.find("\"bytes\":") {
                rest = &rest[idx + 8..];
                let trimmed = rest.trim_start();
                let digits: String = trimmed.chars().take_while(|c| c.is_ascii_digit()).collect();
                if let Ok(sz) = digits.parse::<u64>() {
                    if count < MAX_TENSORS_V3 {
                        let step = count as u32;
                        intervals[count] = TensorIntervalV3 {
                            id: step,
                            size_bytes: sz,
                            birth_step: step,
                            death_step: step.saturating_add(1),
                        };
                        count += 1;
                    }
                }
            }
            let mut slots = [AllocationSlotV3::EMPTY; MAX_TENSORS_V3];
            let rep = plan_liveness_v3(&intervals[..count], target, &mut slots);
            println!(
                "{{\"v3_native\":true,\"target\":\"{}\",\"tensors\":{},\"naive_bytes\":{},\"peak_sram_bytes\":{},\"spill_bytes\":{},\"reused_buffers\":{},\"min_partitions\":{},\"fits_in_sram\":{},\"proof_fnv1a\":\"{:016x}\"}}",
                target_name, rep.tensor_count, rep.naive_total_bytes, rep.peak_sram_bytes,
                rep.spill_bytes, rep.reused_buffers, rep.min_partitions, rep.fits_in_sram, rep.proof_fnv1a
            );
            std::process::exit(0);
        }
    }


    let args: Vec<String> = std::env::args().collect();
    let target = match args.get(1).map(|s| s.as_str()).unwrap_or("coral") {
        "coral" => TARGET_CORAL_EDGETPU,
        "xdna2" => TARGET_AMD_XDNA2,
        "tpu" => TARGET_CLOUD_TPU,
        other => { eprintln!("Unknown target '{other}'"); std::process::exit(2); }
    };
    let allow_spill = args.iter().any(|a| a == "--spill");
    let mut input = String::new();
    io::stdin().read_to_string(&mut input).expect("read stdin");
    let mut specs = Vec::new();
    for line in input.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        let p: Vec<&str> = line.split_whitespace().collect();
        specs.push(TensorSpec { id: p[0].parse().unwrap(), size: p[1].parse().unwrap(), align: p[2].parse().unwrap(), birth: p[3].parse().unwrap(), death: p[4].parse().unwrap() });
    }
    let (plan, spilled_len, spilled_bytes, total_naive) = if allow_spill {
        let sp = plan_with_spill(&specs, target).expect("spill planner failed");
        (sp.plan, sp.spilled_len, sp.spilled_bytes, sp.total_naive_bytes)
    } else {
        match plan_static_memory(&specs, target) {
            Ok(p) => { let n = p.naive_bytes; (p, 0, 0, n) }
            Err(e) => { println!("{{\"target\":\"{}\",\"status\":\"FAIL\",\"error\":\"{:?}\"}}", target.name, e); std::process::exit(1); }
        }
    };
    plan.verify(target).expect("verify failed");
    let mut h = Sha256::new();
    h.update(target.name.as_bytes());
    h.update(&(spilled_len as u64).to_le_bytes());
    for a in plan.slice() {
        h.update(&a.id.to_le_bytes());
        h.update(&(a.offset as u64).to_le_bytes());
        h.update(&(a.size as u64).to_le_bytes());
    }
    let hex = to_hex(h.finalize());
    let receipt = std::str::from_utf8(&hex).unwrap();
    let saved = if total_naive > 0 { 100.0 * (1.0 - (plan.peak_bytes as f64 / total_naive as f64)) } else { 0.0 };
    println!("{{\"target\":\"{}\",\"status\":\"PASS\",\"tensors\":{},\"spilled_tensors\":{},\"spilled_bytes\":{},\"naive_bytes\":{},\"peak_bytes\":{},\"sram_limit_bytes\":{},\"memory_saved_pct\":{:.2},\"verified\":true,\"receipt_sha256\":\"{}\"}}",
        target.name, specs.len(), spilled_len, spilled_bytes, total_naive, plan.peak_bytes, target.sram_bytes, saved, receipt);
}
