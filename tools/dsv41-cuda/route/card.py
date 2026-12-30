"""Shared by the route tests: route.cu's builds, the broken ones too, route.h's structs, a result log."""
import sys
from pathlib import Path

import ml_dtypes
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cuda as H  # noqa: E402
from cuda import OUT, Buf, Sparse, Weights  # noqa: E402,F401

sys.path.insert(0, str(H.ROOT / "tools/dsv41-hip/tri"))
import refs  # noqa: E402  (the float64 references)

D, NE, KC = 5120, 384, 20
ROWS = (1, 2, 3, 4, 6, 8, 16)
U32 = 2.0 ** -24
GateRoute, GateParts, GateLogits, RouteParts, Swiglu, MoeAdd, Argmax, Topk, Finite = (H.structs(H.CARD / "route.h")[f"tf_ds_card_{n}_args"] for n in (
    "gate_route", "gate_parts", "gate_logits", "route_parts", "swiglu", "moe_add", "head_argmax", "head_topk", "head_finite"))

TURN = "if (c < w && suf >= w) {"
TURNS = "for (int turn = 0; turn < 2; ++turn) if (%s(lane >> 4) == turn && c < w && suf >= w) {"
WANT = "const uint32_t w = sh.want;"
BROKEN = {
    "order": [("t = xor_add(t, 8);", "t = xor_add(t, 16);"), ("s[e] = xor_add(t, 16);", "s[e] = xor_add(t, 8);")],
    "ties": [("win = __reduce_min_sync", "win = __reduce_max_sync"), ("bk == m ? id : INT32_MAX", "bk == m ? id : -1")],
    "gemv": [(" + sh[3][tid]", "")],
    # the head's shared `want`: lanes 0-15 finish a digit before lanes 16-31 start it, a schedule CUDA allows. As the source
    # reads it (before a __syncwarp) that must change nothing (turns); read late, as without the barrier, it must fail (want)
    "turns": [(TURN, TURNS % "")],
    "want": [(WANT + "\n            __syncwarp();", ""), (TURN, TURNS % "const uint32_t w = *(volatile uint32_t*)&sh.want; ")],
    "offset": [("source + uint64_t(pick) * row_bytes", "source + (uint32_t)(uint64_t(pick) * row_bytes)"),
               ("dst + idx[r] * dst_ld", "dst + (uint32_t)(idx[r] * dst_ld)"), ("source[group * source_outer +", "source[(uint32_t)(group * source_outer) +"),
               ("dst[r * dst_ld + i]", "dst[(uint32_t)(r * dst_ld * 16) / 16 + i]")],
    # values that are never written (the outputs are poisoned with NaNs before a launch), and a NaN that is
    "nostore": [("*at<uint2>(a.h + ((int64_t)r * a.ldh + n) * 2) =", "if (n != 128) *at<uint2>(a.h + ((int64_t)r * a.ldh + n) * 2) =")],
    "nan": [("h[j] = __half_as_ushort(__float2half_rn(v[j] * HAD_SCALE));", "h[j] = n == 256 && j == 1 ? 0x7e00u : __half_as_ushort(__float2half_rn(v[j] * HAD_SCALE));")],
    "lgstore": [("if (tid < R) at<float>(a.lg)", "if (tid < R && e != 5) at<float>(a.lg)")],
    "finite": [("if ((row[i] & 0x7f800000u) == 0x7f800000u) {", "if ((row[i] & 0x7fffffffu) > 0x7f800000u) {")],
    "limit": [("gg = fminf(gg, a.limit);", "")],
    "headtie": [("w = min(w, __shfl", "w = max(w, __shfl"), ("hi == m ? id : 0xffffffffu", "hi == m ? id : 0u")],
    "topk": [("| (0xffffffffu - (uint32_t)i);", "| (uint32_t)(i + 1);"), ("const uint32_t id = 0xffffffffu - (uint32_t)t;", "const uint32_t id = (uint32_t)t - 1u;")],
}


class Lib:
    """route.cu's build: "route" or broken_<one of BROKEN>."""

    def __init__(self, name="route"):
        edits = BROKEN[name[7:]] if name.startswith("broken_") else None
        src = H.variant("route-" + name, edits) if edits else H.CARD
        self.m = H.Module(H.nvcc(src / "route.cu", f"route-{name}.fatbin"))

    def run(self, name, grid, block, *args):
        """args: one ctypes Structure, or the parameter list's ctypes values."""
        H.launch(self.m.fn(name), grid if isinstance(grid, tuple) else (grid,), block, args, name=name)


def bf_bits(x):
    return np.asarray(x, np.float32).astype(ml_dtypes.bfloat16).view(np.uint16)


def bf_val(b):
    return (np.asarray(b, np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def gamma(m):
    return m * U32 / (1 - m * U32)


def top(so_far, x):
    """The larger of so_far and x's largest value; infinite if a value of x is not finite: max() alone would pass over a NaN."""
    return max(so_far, float(np.max(x))) if np.isfinite(x).all() else np.inf


FAILS = []


def report(ok_, what, **kw):
    print(f"[{'PASS' if ok_ else 'FAIL'}] {what}" + (": " + ", ".join(
        f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in kw.items()) if kw else ""), flush=True)
    if not ok_:
        FAILS.append(what)


def finish():
    print(f"failures: {len(FAILS)} {FAILS}")
    sys.exit(bool(FAILS))
