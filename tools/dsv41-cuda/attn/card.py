"""attn.cu for its tests: launches by argument struct, with the structs and launch shapes read from attn.h."""
import ctypes as ct
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cuda as H  # noqa: E402
from cuda import OUT as WORK  # noqa: E402
from cuda import Module, U64 as U, launch, sync  # noqa: E402,F401

REPO, KERNELS = H.ROOT, H.CARD


class Buf(H.Buf):
    def __init__(s, n, data=None, fill=0xFD):  # poisoned: 0xFDFD is a huge negative bf16, 0xFDFDFDFD a huge fp32, an index out of any range
        super().__init__(n, data, fill)

    np = H.Buf.down


ARGS = {n[len("tf_ds_card_"):-len("_args")]: t for n, t in H.structs(KERNELS / "attn.h").items() if n.endswith("_args")}


def _shapes():
    """The header's inline functions, compiled for the host."""
    WORK.mkdir(parents=True, exist_ok=True)
    so = WORK / "attn-shapes.so"
    fns = re.findall(r"TF_DS_CARD_FN ([\w]+) (tf_ds_card_\w+)\(([^)]*)\)", (KERNELS / "attn.h").read_text())
    c = '#include "attn.h"\n' + "".join(
        f"{r} x_{n}({a}) {{ return {n}({', '.join(p.split()[-1] for p in a.split(','))}); }}\n" for r, n, a in fns)
    subprocess.run(["gcc", "-shared", "-fPIC", "-I", str(KERNELS), "-xc", "-", "-o", str(so)], input=c.encode(), check=True)
    lib = ct.CDLL(str(so))
    so.unlink()

    class G(ct.Structure):
        _fields_ = [(k, ct.c_uint32) for k in ("x", "y", "z", "threads")]

    r = {}
    for ret, n, _ in fns:
        f = getattr(lib, "x_" + n)
        f.restype = {"tf_ds_card_grid": G, "int32_t": ct.c_int32, "uint64_t": ct.c_uint64}[ret]
        r[n[len("tf_ds_card_"):]] = f
    return r


SHAPE = _shapes()


class Card:
    """attn.cu's kernels from a cubin."""

    def __init__(s, cubin):
        s.m = Module(cubin)

    def run(s, name, grid, **kw):
        a = ARGS["attn" if name.startswith("attn_") else name]()
        for k, v in kw.items():
            setattr(a, k, v.p if isinstance(v, H.Buf) else v)
        launch(s.m.fn("tf_ds_card_" + name), (grid.x, grid.y, grid.z), grid.threads, [a], name=name)


def build(name="attn", edit=None, arch=H.SM):
    """attn.cu compiled to WORK/<name><arch>.cubin; edit: [(old, new)] made in a copy of the sources (test variants)."""
    src = H.variant(f"src-{name}", edit) if edit else KERNELS
    for a in arch:
        H.nvcc(src / "attn.cu", f"{name}{a}.cubin", (a,))
