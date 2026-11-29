#!/usr/bin/env python3
import json, math, re, subprocess, sys
from pathlib import Path

BIN = Path.home() / "projects/axiom-edge-lab/target/release/axiom-lab"
DTYPE_BYTES = {
    "i1": 1, "i8": 1, "ui8": 1, "f8E4M3FN": 1, "f8E5M2": 1,
    "i16": 2, "ui16": 2, "f16": 2, "bf16": 2,
    "i32": 4, "ui32": 4, "f32": 4,
    "i64": 8, "ui64": 8, "f64": 8,
}
DEF_RE = re.compile(r"^\s*(%[A-Za-z0-9_]+)\s*=.*:\s*tensor<([^>]+)>")
USE_RE = re.compile(r"(%[A-Za-z0-9_]+)")

def tensor_bytes(spec: str) -> int:
    parts = spec.split("x")
    dtype = parts[-1]
    dims = [int(d) for d in parts[:-1] if d.isdigit()]
    elem = DTYPE_BYTES.get(dtype, 4)
    return math.prod(dims) * elem if dims else elem

def parse_mlir(text: str):
    tensors = {}
    order = []
    op_idx = 0
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("//") or s.startswith("module") or s.startswith("func.func") or s in ("{", "}"):
            continue
        m = DEF_RE.match(s)
        if m:
            ssa, tspec = m.group(1), m.group(2)
            rhs = s.split("=", 1)[1]
            for u in USE_RE.findall(rhs):
                if u in tensors:
                    tensors[u]["death"] = op_idx
            tensors[ssa] = {"id": len(order) + 1, "size": tensor_bytes(tspec), "birth": op_idx, "death": op_idx}
            order.append(ssa)
            op_idx += 1
        else:
            for u in USE_RE.findall(s):
                if u in tensors:
                    tensors[u]["death"] = op_idx
            op_idx += 1
    return "\n".join(
        f"{tensors[k]['id']} {tensors[k]['size']} 64 {tensors[k]['birth']} {tensors[k]['death']}"
        for k in order
    ) + "\n"

def main():
    if len(sys.argv) < 2:
        print("Usage: stablehlo_to_axiom.py <file.mlir> [coral|xdna2|tpu]", file=sys.stderr)
        sys.exit(2)
    mlir_path = Path(sys.argv[1])
    target = sys.argv[2] if len(sys.argv) > 2 else "coral"
    ir = parse_mlir(mlir_path.read_text())
    proc = subprocess.run([str(BIN), target], input=ir, text=True, capture_output=True)
    if proc.returncode != 0:
        print(proc.stdout or proc.stderr, file=sys.stderr)
        sys.exit(proc.returncode)
    r = json.loads(proc.stdout.strip())
    print(f"## StableHLO Proof ({mlir_path.name} -> {r['target']})")
    print(f"- Status: **{r['status']}** | Tensors: {r['tensors']} | Peak: {r['peak_bytes']/1024:.1f} KiB vs Naive: {r['naive_bytes']/1024:.1f} KiB ({r['memory_saved_pct']}% saved)")
    print(f"- Verified: `{r['verified']}` | SHA-256 Receipt: `{r['receipt_sha256']}`")

if __name__ == "__main__":
    main()
