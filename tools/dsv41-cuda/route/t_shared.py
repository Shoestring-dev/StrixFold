"""The shared expert apart from its EXL3 products: swiglu_rot (with the real w2 input scales) and swiglu against float64,
their rows and halves; moe_add's orders exactly, and how far the orders are apart; the glue kernels against numpy."""
import ctypes as C
import subprocess
import sys
from pathlib import Path

import ml_dtypes
import numpy as np

import card as K
from card import Buf, D, ROWS, U32, report

rng = np.random.default_rng(77)
W0, W1 = K.Weights(0), K.Weights(1)
I, LIMIT = 2304, 10.0
u64, i64, u32, i32 = C.c_uint64, C.c_int64, C.c_uint32, C.c_int32


def suh(l):
    return np.concatenate([W0(f"layers.{l}.ffn.shared_experts.w2|None|(0, 1152)|suh"), W1(f"layers.{l}.ffn.shared_experts.w2|None|(1152, 2304)|suh")])


def rot(lib, g, u, s, limit=LIMIT):
    R, w = g.shape
    gb, ub, sb, h = Buf.of(g), Buf.of(u), Buf.of(s), Buf(R * w * 2, fill=0xff)
    lib.run("tf_ds_card_swiglu_rot", (R * (w // 128) + 3) // 4, 128, K.Swiglu(g=gb.p, u=ub.p, suh=sb.p, h=h.p, ld=w, ldh=w, rows=R, width=w, limit=limit))
    return h.down((R, w), np.uint16)


def act(g, u, limit):
    g, u = g.astype(np.float64), u.astype(np.float64)
    if limit > 0:
        g, u = np.minimum(g, limit), np.clip(u, -limit, limit)
    return g / (1 + np.exp(-g)) * u


H = np.array([[1.0]])
for _ in range(7):
    H = np.block([[H, H], [H, -H]])


def shared(lib):
    worst, off, n = 0.0, 0, 0
    keep = None
    for l in range(0, 40):
        s = suh(l)
        g, u = [(rng.standard_normal((16, I)) * sc).astype(np.float32) for sc in ((1, 1), (4, 6), (12, 12))[l % 3]]
        h = rot(lib, g, u, s)
        v = act(g, u, LIMIT) * s.astype(np.float64)
        ref = (v.reshape(16, I // 128, 128) @ H).reshape(16, I) / np.sqrt(128)
        mag = np.repeat(np.abs(v).reshape(16, I // 128, 128).sum(-1), 128, 1).reshape(16, I) / np.sqrt(128)
        got = h.view(np.float16).astype(np.float64)
        # act: exp 1 ulp (HIP's and CUDA's), an add, a division, two products: 7 u; the transform 7 adds, its scale 2
        bound = K.gamma(16) * mag
        e = np.floor(np.log2(np.maximum(np.abs(ref) + bound, 2.0 ** -14)))
        worst = K.top(worst, np.abs(got - ref) / (bound + 0.5 * 2.0 ** (e - 10)))
        off += int((got != K.refs.f16(ref)).sum())
        n += got.size
        keep = keep or (g, u, s, h)
    report(worst <= 1, "swiglu_rot, 40 layers' w2 scales x 16 rows, error over gamma(16) sum|v| / sqrt(128) + half an fp16 ulp",
           max=worst, not_nearest=off / n)
    g, u, s, h = keep
    d = 0
    for rows in ROWS:
        for at in {0, 16 - rows}:
            d += int((rot(lib, g[at:at + rows], u[at:at + rows], s) != h[at:at + rows]).sum())
            for k in range(2):                                 # a rank's half alone
                c = slice(k * 1152, (k + 1) * 1152)
                d += int((rot(lib, g[at:at + rows, c], u[at:at + rows, c], s[c]) != h[at:at + rows, c]).sum())
    d += sum(int((rot(lib, g, u, s) != h).sum()) for _ in range(20))
    report(d == 0, f"swiglu_rot: rows {ROWS}, either half alone, 20 repeats: the same bits", differing=d)
    for limit in (LIMIT, 0.0):
        g, u = [(rng.standard_normal((16, I)) * 8).astype(np.float32) for _ in range(2)]
        gb, ub, hb = Buf.of(g), Buf.of(u), Buf(16 * I * 2)
        lib.run("tf_ds_card_swiglu", 16 * I // 128, 128, K.Swiglu(g=gb.p, u=ub.p, h=hb.p, ld=I, ldh=I, rows=16, width=I, limit=limit))
        got, ref = K.bf_val(hb.down((16, I), np.uint16)), act(g, u, limit)
        ulp = 2.0 ** (np.floor(np.log2(np.abs(ref))) - 7)
        report(bool((np.abs(got - ref) <= ulp * (0.5 + 2.0 ** -13)).all()), f"swiglu (bf16), limit {limit}", not_nearest=float((got != K.refs.bf16(ref)).mean()))


def moe_add(lib):
    n = 256 * D
    # the routed partials' and the shared halves' real sizes are not recorded here: equal ones, the least favourable
    r0, r1, s0, s1 = [(rng.standard_normal(n) * 0.3).astype(np.float32) for _ in range(4)]
    b = {k: Buf.of(v) for k, v in dict(r0=r0, r1=r1, s0=s0, s1=s1, r=r0 + r1, s=s0 + s1).items()}

    def run(f32=0, **a):
        o = Buf(n * 4)
        lib.run("tf_ds_card_moe_add", (n // 4 + 127) // 128, 128, K.MoeAdd(out=o.p, n=n, flags=f32, **{k: b[v].p for k, v in a.items()}))
        return o.down(n, np.uint32 if f32 else np.uint16)
    pair = run(r0="r0", s0="s0", r1="r1", s1="s1")
    pre = run(r0="r", r1="s")
    bad = int((pair != K.bf_bits((r0 + s0) + (r1 + s1))).sum()) + int((pre != K.bf_bits((r0 + r1) + (s0 + s1))).sum())
    bad += int((run(1, r0="r0", s0="s0") != (r0 + s0).view(np.uint32)).sum()) + int((run(1, s1="s1") != s1.view(np.uint32)).sum())
    bad += int((run(1, r0="r", s0="s0", s1="s1") != ((r0 + r1 + s0) + s1).view(np.uint32)).sum())
    report(bad == 0, "moe_add, five forms, exact", differing=bad)
    ex = sum(v.astype(np.float64) for v in (r0, r1, s0, s1))
    ref = K.refs.bf16(ex)
    print(f"[INFO] orders: (R0 + R1) + S against the pair's (R0 + S0) + (R1 + S1): {float((pair != pre).mean()):.2e} of the bf16 values differ; "
          f"not the nearest to the exact sum: {float((K.bf_val(pair) != ref).mean()):.2e} and {float((K.bf_val(pre) != ref).mean()):.2e}")
    bf = K.bf_bits(K.bf_val(K.bf_bits(r0 + r1)).astype(np.float32) + (s0 + s1))
    print(f"[INFO] were the iGPUs' sum sent as bf16: {float((bf != pair).mean()):.2e} differ, {float((K.bf_val(bf) != ref).mean()):.2e} not nearest")


def glue(lib):
    every = np.arange(65536, dtype=np.uint16)
    b, o = Buf.of(every), Buf(65536 * 4, fill=0xa5)
    lib.run("tf_ds_card_bf16_to_f32", 256, 256, u64(b.p), u64(o.p), u64(65536))
    ok = np.array_equal(o.down(65536, np.uint32), every.astype(np.uint32) << 16)
    o.fill(0xa5)                                               # so that what the cast before left cannot pass for this one's
    lib.run("tf_ds_card_f16_to_f32", 256, 256, u64(b.p), u64(o.p), u64(65536))
    ok &= np.array_equal(o.down(65536, np.float32), every.view(np.float16).astype(np.float32), equal_nan=True)
    x = rng.integers(0, 1 << 32, 1 << 20, np.uint32).view(np.float32)
    x = np.where(np.isfinite(x), x, 1.0).astype(np.float32)
    with np.errstate(over="ignore"):
        y = (x * rng.standard_normal(len(x))).astype(np.float32)
    y = np.where(np.isfinite(y), y, 2.0).astype(np.float32)
    xb, yb, o = Buf.of(x), Buf.of(y), Buf(len(x) * 2, fill=0xa5)
    lib.run("tf_ds_card_f32_to_bf16", 4096, 256, u64(xb.p), u64(o.p), u64(len(x)))
    ok &= np.array_equal(o.down(len(x), np.uint16), K.bf_bits(x))
    o.fill(0xa5)
    lib.run("tf_ds_card_add2_bf16", 4096, 256, u64(xb.p), u64(yb.p), u64(o.p), u64(len(x)))
    with np.errstate(over="ignore"):
        t = (x + y).astype(ml_dtypes.bfloat16)
    ok &= np.array_equal(o.down(len(x), np.uint16).view(ml_dtypes.bfloat16).astype(np.float32), t.astype(np.float32), equal_nan=True)
    report(bool(ok), "casts (every bf16 and fp16; 2^20 fp32 bit patterns) and add2_bf16, exact")
    ok = True
    for row in (10240, 1024, 28, 33):
        for rows in ROWS:
            src = rng.integers(0, 256, (24, row), np.uint8)
            s, idx = Buf.of(src), rng.permutation(24)[:rows].astype(np.int64)
            ib, inv = Buf.of(idx), Buf(4, fill=0)
            o = Buf(24 * row, fill=0xaa)
            lib.run("tf_ds_card_gather_rows", rows, 256, u64(s.p), u64(o.p), u64(ib.p), u64(rows), u64(24), u64(row), u64(inv.p))
            got = o.down((24, row), np.uint8)
            ok &= np.array_equal(got[:rows], src[idx]) and bool((got[rows:] == 0xaa).all()) and inv.down(1, np.uint32)[0] == 0
            o = Buf(24 * row, fill=0xaa)
            lib.run("tf_ds_card_scatter_rows", rows, 256, u64(s.p), i64(row), u64(ib.p), u64(o.p), i64(row), i64(row), i32(rows))
            want = np.full((24, row), 0xaa, np.uint8)
            want[idx] = src[:rows]
            ok &= np.array_equal(o.down((24, row), np.uint8), want)
            if row % 16 == 0:
                o = Buf(rows * 2 * row, fill=0xaa)
                lib.run("tf_ds_card_copy_rows16", ((row // 16 + 255) // 256, rows), 256, u64(s.p), u64(row // 16), u64(o.p), u64(row // 8), u64(row // 16))
                got = o.down((rows, 2 * row), np.uint8)
                ok &= np.array_equal(got[:, :row], src[:rows]) and bool((got[:, row:] == 0xaa).all())
    bad = Buf.of(np.array([3, 24], np.int64))
    inv, o = Buf(4, fill=0), Buf(48)
    lib.run("tf_ds_card_gather_rows", 2, 256, u64(s.p), u64(o.p), u64(bad.p), u64(2), u64(24), u64(16), u64(inv.p))
    ok &= inv.down(1, np.uint32)[0] == 1
    src = rng.integers(0, 256, (3, 7, 40), np.uint8)
    s, o = Buf.of(src), Buf(3 * 5 * 24)
    lib.run("tf_ds_card_strided_copy", 3, 256, *[u64(v) for v in (s.p, o.p, 3, 5, 24, 280, 40, 120, 24)])
    ok &= np.array_equal(o.down((3, 5, 24), np.uint8), src[:, :5, :24])
    c = Buf(8 * 9, fill=0xff)
    for i in range(3):
        lib.run("tf_ds_card_clock", 1, 32, u64(c.p), u32(7 + i), u32(i == 0), u32(4))
    v = c.down(7, np.uint64)
    ok &= v[0] == 3 and list(v[2::2]) == [7, 8, 9] and v[1] <= v[3] <= v[5]
    report(bool(ok), "gather_rows (and its bad index), scatter_rows, copy_rows16, strided_copy, clock")


def far(lib):
    """Rows past 4 GiB of a buffer, on a sparse mapping: the place a 32-bit offset would reach holds other bytes."""
    G, P, N = 1 << 32, 1 << 21, 4096
    v = K.Sparse(2 * G, (0, G - P, 2 * G - P))
    ok = True
    # row 2,097,151 of 4,096 bytes: offset 2^33 - 4096, which a 32-bit offset takes to 2^32 - 4096
    a, b, z = (rng.integers(0, 256, N, np.uint8) for _ in range(3))
    v.put(2 * G - N, a), v.put(G - N, b), v.put(0, z)
    ib, inv, o = Buf.of(np.array([2097151], np.int64)), Buf(4, fill=0), Buf(2 * N)
    lib.run("tf_ds_card_gather_rows", 1, 256, u64(v.p), u64(o.p), u64(ib.p), u64(1), u64(2097152), u64(N), u64(inv.p))
    ok &= np.array_equal(o.down(N, np.uint8), a) and inv.down(1, np.uint32)[0] == 0
    lib.run("tf_ds_card_strided_copy", 2, 256, *[u64(q) for q in (v.p, o.p, 2, 1, N, 2 * G - N, N, N, N)])
    ok &= np.array_equal(o.down((2, N), np.uint8), np.stack([z, a]))
    c = rng.integers(0, 256, (2, N), np.uint8)
    cb = Buf.of(c)
    lib.run("tf_ds_card_scatter_rows", 1, 256, u64(cb.p), i64(N), u64(ib.p), u64(v.p), i64(N), i64(N), i32(1))
    ok &= np.array_equal(v.get(2 * G - N, N), c[0]) and np.array_equal(v.get(G - N, N), b)
    lib.run("tf_ds_card_copy_rows16", (1, 2), 256, u64(cb.p), u64(N // 16), u64(v.p), u64((2 * G - N) // 16), u64(N // 16))
    ok &= np.array_equal(v.get(0, N), c[0]) and np.array_equal(v.get(2 * G - N, N), c[1]) and np.array_equal(v.get(G - N, N), b)
    report(bool(ok), "gather, scatter, strided copy, copy_rows16 at offset 2^33 - 4096")


def checks():
    """route.h's launch checks, compiled for the CPU: a good launch passes, each stated limit broken alone is refused."""
    so = K.OUT / "valid.so"
    subprocess.run(["cc", "-O2", "-shared", "-fPIC", str(Path(__file__).with_name("valid.c")), "-o", str(so)], check=True)
    v = C.CDLL(str(so))
    A = 1 << 20
    good = {
        "gate_route": (K.GateRoute, dict(x=A, w=A, bias=A, pick=A, wts=A, scratch=A, xs=D, rows=4, topk=6, slots=7),
                       (dict(x=A + 8), dict(w=A + 8), dict(scratch=A + 8), dict(xs=D + 4), dict(rows=17), dict(slots=5), dict(slots=33))),
        "gate_parts": (K.GateParts, dict(x=A, w=A, s=A, xs=D, rows=4), (dict(s=A + 4), dict(xs=D + 1), dict(rows=0))),
        "gate_logits": (K.GateLogits, dict(x=A, w=A, lg=A + 4, xs=D, rows=4), (dict(x=A + 2), dict(w=A + 8), dict(xs=D + 4))),
        "route_parts": (K.RouteParts, dict(s=A, bias=A + 4, pick=A + 4, wts=A + 4, ne=384, topk=6, slots=7),
                        (dict(s=A + 4), dict(ne=513), dict(ne=5), dict(slots=257), dict(slots=5))),
        "swiglu_rot": (K.Swiglu, dict(g=A, u=A, suh=A + 8, h=A + 8, ld=2304, ldh=2304, rows=2, width=2304),
                       (dict(ld=2305), dict(ldh=2306), dict(suh=A + 2), dict(h=A + 4), dict(g=A + 8), dict(width=100))),
        "moe_add": (K.MoeAdd, dict(r0=A, out=A, n=5120), (dict(r0=A + 4), dict(out=A + 8), dict(n=5121))),
        "head_argmax": (K.Argmax, dict(logits=A, out=A + 4, scratch=A, ld=129280, n=129280, rows=4), (dict(scratch=A + 4), dict(n=0))),
        "head_topk": (K.Topk, dict(logits=A, out=A, scratch=A, ld=129280, stride=528, n=129280, rows=4, want=64),
                      (dict(out=A + 4), dict(stride=524), dict(stride=512), dict(want=65), dict(n=131073), dict(scratch=A + 4)))}
    bad = []
    for name, (S, a, breaks) in good.items():
        f = getattr(v, "v_" + name)
        bad += [name] * (not f(C.byref(S(**a)))) + [(name, b) for b in breaks if f(C.byref(S(**{**a, **b})))]
    report(not bad, "route.h's launch checks, on the CPU alone (no launch)", wrong=bad)


if __name__ == "__main__":
    lib = K.Lib()
    shared(lib)
    moe_add(lib)
    glue(lib)
    far(lib)
    checks()
    print("-- broken builds: each must fail")
    n = len(K.FAILS)
    shared(K.Lib("broken_limit"))
    m = len(K.FAILS)
    far(K.Lib("broken_offset"))
    p = len(K.FAILS)
    shared(K.Lib("broken_nostore"))
    q = len(K.FAILS)
    shared(K.Lib("broken_nan"))
    caught = m > n and p > m and q > p and len(K.FAILS) > q
    del K.FAILS[n:]
    report(caught, "the four broken builds were caught (one loses values, one stores a NaN)")
    K.finish()
