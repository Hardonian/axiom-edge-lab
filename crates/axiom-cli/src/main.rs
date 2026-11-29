use std::io::{self, Read};
use axiom_core::{
    plan_static_memory, TensorSpec, TARGET_AMD_XDNA2, TARGET_CLOUD_TPU, TARGET_CORAL_EDGETPU,
};
use axiom_proof::{to_hex, Sha256};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let target_arg = args.get(1).map(|s| s.as_str()).unwrap_or("coral");
    let target = match target_arg {
        "coral" => TARGET_CORAL_EDGETPU,
        "xdna2" => TARGET_AMD_XDNA2,
        "tpu" => TARGET_CLOUD_TPU,
        other => {
            eprintln!("Unknown target '{other}'. Use: coral | xdna2 | tpu");
            std::process::exit(2);
        }
    };

    let mut input = String::new();
    io::stdin().read_to_string(&mut input).expect("read stdin");
    let mut specs = Vec::new();
    for line in input.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() != 5 {
            eprintln!("Expected: <id> <size> <align> <birth> <death>, got: {line}");
            std::process::exit(2);
        }
        specs.push(TensorSpec {
            id: parts[0].parse().unwrap(),
            size: parts[1].parse().unwrap(),
            align: parts[2].parse().unwrap(),
            birth: parts[3].parse().unwrap(),
            death: parts[4].parse().unwrap(),
        });
    }

    let plan = match plan_static_memory(&specs, target) {
        Ok(p) => p,
        Err(e) => {
            println!("{{\"target\":\"{}\",\"status\":\"FAIL\",\"error\":\"{:?}\"}}", target.name, e);
            std::process::exit(1);
        }
    };
    plan.verify(target).expect("formal memory plan verification failed");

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
    let hex_bytes = to_hex(hasher.finalize());
    let receipt = std::str::from_utf8(&hex_bytes).unwrap();
    let saved_pct = if plan.naive_bytes > 0 {
        100.0 * (1.0 - (plan.peak_bytes as f64 / plan.naive_bytes as f64))
    } else {
        0.0
    };

    println!(
        "{{\"target\":\"{}\",\"status\":\"PASS\",\"tensors\":{},\"naive_bytes\":{},\"peak_bytes\":{},\"sram_limit_bytes\":{},\"memory_saved_pct\":{:.2},\"verified\":true,\"receipt_sha256\":\"{}\"}}",
        target.name, plan.len, plan.naive_bytes, plan.peak_bytes, target.sram_bytes, saved_pct, receipt
    );
}
