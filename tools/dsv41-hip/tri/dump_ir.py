#!/usr/bin/env python3
"""Diagnostics only (not part of the served build): compile one recorded launch of a Triton kernel with the pinned
Triton and print its TTIR and LLVM IR, so a HIP port can be written against exactly what the kit's code object was
built from. The hsaco's sha256 is printed first: equal to the kit's file name for that variant, it is the same code.

Usage: dump_ir.py LAUNCHES_JSON FN '{"NE": 384, ...}' [KIND...]   (KIND: ttir llir, default both)
"""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

launches_path, fn_name = sys.argv[1], sys.argv[2]
want = json.loads(sys.argv[3])
kinds = sys.argv[4:] or ["ttir", "llir"]

try:
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    import aot_build
    import tri_kernels as K

    cases = json.loads(Path(launches_path).read_text())[fn_name]
    case = None
    for c in cases:
        if all(c["consts"].get(k) == v for k, v in want.items()):
            case = c
            break
    if case is None:
        sys.exit("dump_ir: no recorded case of %s with %s" % (fn_name, want))
    fn = getattr(K, fn_name)
    sig, constexprs, attrs, params, consts_json = aot_build.plan_variant(fn, case)
    opts = {"num_warps": case["num_warps"]}
    opts.update(aot_build.EXTRA_OPTIONS.get(fn_name, {}))
    k = triton.compile(ASTSource(fn, sig, constexprs=constexprs, attrs=attrs),
                       target=GPUTarget("hip", aot_build.ARCH, 32), options=opts)
    print("dump_ir: triton %s, %s consts %s" % (triton.__version__, fn_name, json.dumps(constexprs, sort_keys=True)))
    print("dump_ir: hsaco sha256 %s" % hashlib.sha256(k.asm["hsaco"]).hexdigest())
    for kind in kinds:
        print("===== %s %s" % (fn_name, kind))
        print(k.asm[kind])
except SystemExit:
    raise
except BaseException as e:  # noqa: BLE001 - a diagnostic must not fail the build
    import traceback
    print("dump_ir: failed: %s" % e)
    traceback.print_exc()
