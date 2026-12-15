#!/usr/bin/env python3
"""Diagnostics only (not part of the served build): print a Triton kit variant's constexprs and the disassembly of its
code object, then the given HIP code objects' disassembly, so the two lowerings can be compared instruction by
instruction on the build box.

Usage: dump_variant.py TRITON_KIT FN [OBJECT.hsaco ...]
"""

import json
import os
import subprocess
import sys

KIT = sys.argv[1]
FN = sys.argv[2]
OBJECTS = sys.argv[3:]
OBJDUMP = os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "lib", "llvm", "bin", "llvm-objdump")


def objdump(path):
    r = subprocess.run([OBJDUMP, "-d", "--no-show-raw-insn", path], capture_output=True, text=True)
    if r.returncode != 0:
        print("objdump failed on", path, r.stderr)
        return ""
    return r.stdout


def wanted(text, need):
    """The lines of one symbol's body."""
    out, keep = [], False
    for line in text.splitlines():
        if line and not line[0].isspace() and line.endswith(":"):
            name = line.strip().rstrip(":")
            keep = any(n in name for n in need)
            if keep:
                out.append("---- " + line)
            continue
        if keep:
            out.append(line)
    return out


aot = json.load(open(os.path.join(KIT, "aot.json")))
print("== triton kit", KIT, "fn", FN)
for v in aot["kernels"]:
    if v["fn"] != FN:
        continue
    consts = {k: c for k, c in v["consts"].items() if k != "PDL"}
    if v["consts"].get("PDL") in (1, True):
        continue
    print("== variant %s file %s consts %s warps %s shared %s vgpr %s sgpr %s" % (
        v["hash"], v["file"], json.dumps(consts, sort_keys=True), v["num_warps"], v["shared"],
        v.get("vgpr", "?"), v.get("sgpr", "?")))
    for line in wanted(objdump(os.path.join(KIT, v["file"])), [v["name"]]):
        print(line)

for path in OBJECTS:
    print("== object", path)
    for line in wanted(objdump(path), ["route"]):
        print(line)
