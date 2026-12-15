#!/usr/bin/env python3
"""Fold a wider round's decode-window variants into a Triton AOT kit (e.g. ROUND_ROWS=32).

The served decode kernels are specialized by the round's row bound (tri.decode_rows, set from ROUND_ROWS). The recorded
kit covers 1..16 rows; this script derives and compiles the wider window variants of `_rowmm_parts` (the one kernel whose
constexpr RB is the row count) and merges them into a copy of the kit, so a build can use it:

    python tools/dsv41-hip/tri/kit_rows.py --base ~/tfp/tri/kit/gfx1151 --out ~/tfp/tri/kit/gfx1151-rows32
    tools/dsv41-hip/zig_build.sh native-hip -Dhip-triton-kit=$HOME/tfp/tri/kit/gfx1151-rows32

Then ROUND_ROWS=32 (with COLL_SLOT_KIB=8704: the head gather's slot) runs without a MissingTritonVariant.

`--base` defaults to the installed kit; `--out` defaults to `<base>-rows<rows>`. The bundle's inventory.json and
model/config.json default to the live TP2 bundle, and the Triton Python defaults to ~/venvs/triton/bin/python (the
compiler the kit is built with); override with --inventory, --config, --triton-python or TRI_PYTHON.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                              # the repository
FIXTURES = ROOT / "zig" / "src" / "families" / "dsv41" / "fixtures"
BUNDLE = Path.home() / "models" / "tf-port" / "inputs-tp2-1m"
KERNELS = ("_rowmm_parts",)                         # kernels whose variants depend on the row bound


def spec(k):
    """A variant's identity for merging: everything a launch is matched on (not the object, name or timings)."""
    drop = {"hash", "file", "name", "isa_stats", "options", "recorded_grid"}
    return json.dumps({x: y for x, y in k.items() if x not in drop}, sort_keys=True)


def run(cmd):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(Path.home() / "tfp" / "tri" / "kit" / "gfx1151"))
    ap.add_argument("--out", default="")
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--inventory", default=str(BUNDLE / "inventory.json"))
    ap.add_argument("--config", default=str(BUNDLE / "model" / "config.json"))
    ap.add_argument("--triton-python", default=os.environ.get("TRI_PYTHON", str(Path.home() / "venvs" / "triton" / "bin" / "python")))
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    if a.rows <= 16:
        sys.exit("kit_rows: --rows above 16 (the recorded kit already covers 1..16)")
    base = Path(a.base)
    out = Path(a.out) if a.out else base.with_name(f"{base.name}-rows{a.rows}")
    for p in (base / "aot.json", base / "hsaco"):
        if not p.exists():
            sys.exit(f"kit_rows: {base} is not a Triton kit (no {p.name})")
    if out.exists():
        sys.exit(f"kit_rows: {out} exists; remove it first (the canonical kit is never edited in place)")
    print(f"kit_rows: {base} -> {out}, rows 1..{a.rows}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        derived = tmp / "derived.json"
        run([a.triton_python, HERE / "variants.py", "--inventory", a.inventory, "--config", a.config,
             "--decode-rows", str(a.rows), "--out", derived])
        add = tmp / "add"
        run([a.triton_python, HERE / "aot_build.py", FIXTURES / "launches.json", add,
             "--extra", derived, "--only", ",".join(KERNELS), "--jobs", str(a.jobs)])
        new = json.loads((add / "aot.json").read_text())
        shutil.copytree(base, out)
        cat = json.loads((out / "aot.json").read_text())
        have = {spec(k) for k in cat["kernels"]}
        added = 0
        for k in new["kernels"]:
            s = spec(k)
            if s in have:
                continue
            have.add(s)
            shutil.copyfile(add / "hsaco" / f"{k['hash']}.hsaco", out / "hsaco" / f"{k['hash']}.hsaco")
            cat["kernels"].append(k)
            added += 1
        (out / "aot.json").write_text(json.dumps(cat, indent=1, sort_keys=True) + "\n")
        log = add / "build_log.json"
        if log.exists():
            shutil.copyfile(log, out / "build_log.json")
    print(json.dumps({"base": str(base), "out": str(out), "base_variants": len(json.loads((base / 'aot.json').read_text())["kernels"]),
                      "added": added, "variants": len(cat["kernels"])}))


if __name__ == "__main__":
    main()
