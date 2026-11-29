#!/usr/bin/env python3
import json, subprocess, sys
from pathlib import Path

BIN = Path.home() / "projects/axiom-edge-lab/target/release/axiom-lab"
MEM = Path.home() / "bin/mem"

def gen_workload(name: str):
    lines, tid = [], 1
    if name == "MobileNetV2-INT8":
        for l in range(12):
            t0 = l * 3
            lines += [f"{tid} {256*1024} 64 {t0} {t0+3}", f"{tid+1} {768*1024} 64 {t0+1} {t0+2}", f"{tid+2} {512*1024} 64 {t0+2} {t0+3}"]
            tid += 3
    elif name == "ViT-Tiny-BF16":
        for l in range(10):
            t0 = l * 4
            lines += [f"{tid} {1024*1024} 64 {t0} {t0+4}", f"{tid+1} {2048*1024} 64 {t0+1} {t0+2}", f"{tid+2} {1536*1024} 64 {t0+2} {t0+3}", f"{tid+3} {2048*1024} 64 {t0+3} {t0+4}"]
            tid += 4
    elif name == "Gemma-Edge-INT8-Spill":
        lines.append(f"{tid} {5*1024*1024} 64 0 24"); tid += 1
        for l in range(6):
            t0 = l * 4
            lines += [f"{tid} {2*1024*1024} 64 {t0} {t0+4}", f"{tid+1} {3*1024*1024} 64 {t0+1} {t0+2}", f"{tid+2} {2*1024*1024} 64 {t0+2} {t0+3}"]
            tid += 3
    return "\n".join(lines) + "\n"

def main():
    print("## Axiom Edge Lab — Multi-Model Proof-Carrying Suite")
    print("| Model | Target | Peak SRAM | Naive | Saved | Spilled | Receipt |")
    print("| :--- | :--- | ---: | ---: | ---: | ---: | :--- |")
    hi = []
    for model in ("MobileNetV2-INT8", "ViT-Tiny-BF16", "Gemma-Edge-INT8-Spill"):
        ir = gen_workload(model)
        for target in ("coral", "xdna2", "tpu"):
            r = json.loads(subprocess.run([str(BIN), target, "--spill"], input=ir, text=True, capture_output=True, check=True).stdout.strip())
            print(f"| {model} | {r['target']} | {r['peak_bytes']/1048576:.2f} MiB | {r['naive_bytes']/1048576:.2f} MiB | {r['memory_saved_pct']:.1f}% | {r['spilled_tensors']} ({r['spilled_bytes']/1048576:.1f} MiB) | `{r['receipt_sha256'][:12]}` |")
            if target == "coral": hi.append(f"{model}: {r['peak_bytes']/1048576:.2f}MiB ({r['spilled_tensors']} spilled)")
    if "--record" in sys.argv and MEM.exists():
        subprocess.run([str(MEM), "add", "episodic", "axiom-mars-suite", "Coral suite verified: " + "; ".join(hi)], check=False)

if __name__ == "__main__":
    main()
