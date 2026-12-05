#!/usr/bin/env python3
import json, os, subprocess, sys
from pathlib import Path

BIN = Path(__file__).resolve().parents[1] / "target/release/axiom-lab"
MEM = Path.home() / "bin/mem"

def synthetic_transformer_block(layers=8, hidden_bytes=512 * 1024):
    """Generates a realistic residual-block tensor liveness schedule."""
    lines = []
    tid = 1
    for l in range(layers):
        t0 = l * 4
        # Residual stream (lives across block)
        lines.append(f"{tid} {hidden_bytes} 64 {t0} {t0+4}"); tid += 1
        # QKV projection (short-lived)
        lines.append(f"{tid} {hidden_bytes * 2} 64 {t0+1} {t0+2}"); tid += 1
        # Attention score scratch (short-lived)
        lines.append(f"{tid} {hidden_bytes} 64 {t0+2} {t0+3}"); tid += 1
        # MLP expansion (reuses QKV/attn space)
        lines.append(f"{tid} {hidden_bytes * 2} 64 {t0+3} {t0+4}"); tid += 1
    return "\n".join(lines) + "\n"

def run_target(target: str, ir_text: str):
    proc = subprocess.run([str(BIN), target], input=ir_text, text=True, capture_output=True)
    return json.loads(proc.stdout.strip())

def main():
    ir = synthetic_transformer_block()
    results = [run_target(t, ir) for t in ("coral", "xdna2", "tpu")]
    print("## Axiom Edge Lab — Proof-Carrying Memory Benchmark")
    for r in results:
        print(
            f"- **{r['target']}**: {r['status']} | peak {r['peak_bytes']/1048576:.2f} MiB "
            f"(naive {r['naive_bytes']/1048576:.2f} MiB, saved {r['memory_saved_pct']}%) | "
            f"sha256 `{r['receipt_sha256'][:16]}...`"
        )
    if "--record" in sys.argv and MEM.exists():
        c = results[0]
        summary = (
            f"axiom-edge-lab verified {c['tensors']} tensors on {c['target']}: "
            f"peak {c['peak_bytes']/1048576:.2f} MiB vs naive {c['naive_bytes']/1048576:.2f} MiB "
            f"({c['memory_saved_pct']}% saved), receipt {c['receipt_sha256'][:16]}."
        )
        subprocess.run([str(MEM), "add", "episodic", "axiom-edge-bench", summary], check=False)

if __name__ == "__main__":
    main()
