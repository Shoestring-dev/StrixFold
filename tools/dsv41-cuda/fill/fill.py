#!/usr/bin/env python3
"""The card's side of one layer for a prompt chunk of 2,048 rows, on real weights: PROMPT.md's launch order, step by step.

  fill.py check [--layers 0,1,2,5,8,14] [--arch 86|89] [--p0 N]
  fill.py time  [--layers 5,8] [--rows 1024,768,512]

check: the chunk in two parts of 1,024 rows, every output of every launch against the float64 reference (ref.py), each step from the
inputs the card itself had. Every launch's outputs are filled with 0xFF (NaN) or an impossible value just before it, every buffer has
guard bytes behind it, every comparison demands equal shapes, finite values on both sides and at least one element. Then the chunk cut
in other ways: every output and all the state left behind (ring, raw rows, pools) must have the same bits.

Inputs: made up. Layer 0 starts from real embedding rows, the others from embedding rows plus noise with the layer's output scales, and
from windows, latents and index keys through the layer's own projections and formats."""
import argparse, ctypes as C, subprocess, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import cuda as H, ref as X, weights as W                                                             # noqa: E402
from ref import R as RF, bf                                                                          # noqa: E402
from weights import D                                                                                # noqa: E402

ROOT = HERE.parents[2]
KD = H.CARD
SS = H.structs(ROOT / "zig/kernels/hip/dsv41/abi.h", KD / "dense.h", KD / "attn.h", KD / "mix_abi.h", KD / "index_abi.h", KD / "fill.h")
I32, I64, U64 = C.c_int32, C.c_int64, C.c_uint64
EPS, HEPS, SCALE, RING, RAW = 1e-20, 1e-6, 0.04419417382415922, 144, 64
F16, BF16, F32 = 0, 1, 2
b16 = lambda x: np.ascontiguousarray(RF.bf16(x).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
cdiv = lambda a, b: -(-a // b)
GUARD, IDX_ROWS = 4096, 256                                   # guard bytes a buffer; rows of an index scoring launch


class Fail(Exception):
    pass


class Buf(H.Buf):
    """a buffer with guard bytes behind it"""
    all = []

    def __init__(s, n, data=None):
        super().__init__(n + GUARD, None)
        s.size = n
        H.ck(H._l.cuMemsetD8_v2(U64(s.p + n), C.c_ubyte(0xA5), H.SZ(GUARD)))
        if data is not None: s.up(data)
        Buf.all.append(s)

    def poison(s, v=0xFF, at=0, n=None):
        n = s.size - at if n is None else n
        assert at + n <= s.size
        H.ck(H._l.cuMemsetD8_v2(U64(s.p + at), C.c_ubyte(v), H.SZ(n)))

    @classmethod
    def guards(cls):
        return all((b.down((GUARD,), np.uint8, b.size) == 0xA5).all() for b in cls.all)

    @classmethod
    def drop(cls):
        for b in cls.all: b.free()
        cls.all = []


def verdict(got, o, frac=0.01):
    """(passes, words) of a stored output against ref.Out: the same shape, something in it, finite on both sides, every error inside
    the bound, and for a rounded format at most `frac` of the values not the nearest one"""
    g, e, b = got.astype(np.float64) if got.dtype != np.uint16 else bf(got), np.asarray(o.exact, np.float64), np.asarray(o.bound, np.float64)
    if g.shape != e.shape or b.shape != e.shape or not g.size: return False, f"shapes {g.shape} {e.shape} {b.shape}"
    if not np.isfinite(g).all(): return False, f"{(~np.isfinite(g)).sum()} values not finite"
    if not (np.isfinite(e).all() and np.isfinite(b).all()): return False, "the reference is not finite"
    half = {"bf16": X.ulp_bf16, "f16": X.ulp_f16}.get(o.fmt)
    err = np.abs(g - e)
    allow = b + (0 if half is None else half(np.abs(e) + b) * .5 * (1 + 2 ** -6))
    ratio = float((err / np.maximum(allow, 1e-300)).max())
    off = 0. if o.fmt == "f32" else float((g != o.value).mean())
    return ratio <= 1 and (frac is None or off <= max(frac, 4 / err.size)), f"max error {ratio:.3f} of the bound, {100 * off:.3f} % not the nearest value"


class Kernels:
    """The kernels of one architecture, each built when it is first asked for. broken: (name, module, edits), that module's copy with them."""
    def __init__(s, arch, broken=None):
        s.arch, s.broken, s.m = int(arch), broken, {}
        H.OUT.mkdir(parents=True, exist_ok=True)
        so = H.OUT / "fill-shim.so"
        subprocess.run(["cc", "-O1", "-Wall", "-shared", "-fPIC", str(HERE / "shim.c"), "-o", str(so)], check=True)
        s.sh = C.CDLL(str(so))
        P = C.c_void_p
        s.sh.s_gemm_add.restype = C.POINTER(SS["tf_ds_exl3_glayer"])
        s.sh.s_gemm_add.argtypes = [P, P] + [C.c_int] * 5 + [U64] * 3 + [I64, U64, I64, C.c_int]
        s.sh.s_rot_add.argtypes = [P, P, C.c_int, C.c_int, U64, I64, C.c_int, U64, U64]

    def fn(s, mod, sym):
        if mod not in s.m:
            name, d = f"{mod}.{s.arch}.cubin", KD
            if s.broken and s.broken[1] == mod: name, d = f"{s.broken[0]}.{name}", H.variant(s.broken[0], s.broken[2])
            s.m[mod] = H.Module(H.nvcc(d / f"{mod}.cu", name, (s.arch,)))
        return s.m[mod].fn(sym)

    def grid(s, name, *a):
        g = SS["tf_ds_card_grid"]()
        getattr(s.sh, "s_" + name)(C.byref(g), *a)
        return (g.x, g.y, g.z), g.threads

    def ok(s, name, a):
        if not getattr(s.sh, "s_" + name)(C.byref(a)): raise Fail(f"{name}_ok refuses the arguments")


def args_of(name, **kw):
    a = SS[name]()
    for k, v in kw.items():
        if isinstance(v, (list, tuple)):
            for i, x in enumerate(v): getattr(a, k)[i] = x
        else: setattr(a, k, v)
    return a


class Layer:
    M, ROWS = 2048, 1024

    def __init__(s, st, l, k, p0, seed=1):
        s.st, s.l, s.k, s.p0, s.results, s.lx, s.times = st, l, k, p0, [], {}, None
        s.ratio, s.idx, s.kv, s.eng = W.RATIO[l], l in W.IDX_SRC, l in W.KV_SRC, l in W.ENGRAM
        M, R = s.M, s.ROWS
        put = lambda a: Buf(np.ascontiguousarray(a).nbytes, np.ascontiguousarray(a))
        s.lin = {}
        for n in W.linears(l):
            if n.startswith("ffn.shared"): continue
            tr, suh, svh, K, N, b = st.linear(l, n)
            s.lin[n] = dict(T=put(W.strips(tr)), suh=put(suh), svh=put(svh), K=K, N=N, K2=2 * b)
        s.pl = {n: put(st.plain(l, n)) for n in W.plain(l) if not n.startswith("engram")}
        if s.idx: s.pl["wproj"] = put(st.plain(l, "attn.indexer.weights_proj.weight").astype(np.float16))
        if s.eng:
            s.qk = (st.plain(l, "engram.q_weight") * st.plain(l, "engram.k_weight")).astype(np.float32)
            s.pl["qk"] = put(s.qk)
        s.woa_suh = put(np.concatenate([st.linear(l, f"attn.wo_a.slice.{i}")[1] for i in range(8)]))
        s.cosT, s.sinT = X.rope_tables(p0 + M + 8, s.ratio != 0)
        s.cos, s.sin = put(s.cosT), put(s.sinT)
        # inputs
        g = np.random.default_rng([seed, l])
        svh = {n: st.linear(l, n)[2].astype(np.float64) for n in ("attn.wo_b", "ffn.shared_experts.w2")}
        unit = lambda x: x / np.sqrt((x * x).mean(-1, keepdims=True))
        noise = lambda n, w: unit(X.fwht(g.standard_normal((n, D))) * svh[w])
        emb = lambda n: bf(st.embed(g.integers(0, 100000, n)))
        hidden = lambda n: emb(n) if l == 0 else unit(emb(n)) + noise(n, "attn.wo_b") + noise(n, "ffn.shared_experts.w2")
        attn_x = lambda n: X.rmsnorm(hidden(n), st.plain(l, "attn_norm.weight")).value
        s.pos = np.arange(p0, p0 + M, dtype=np.int64)
        if l == 0:
            s.emb = b16(emb(M))
            s.h, s.pre = np.repeat(bf(s.emb)[:, None], 4, 1), np.tile(np.float32([1, 0, 0, 0]), (M, 1))
            s.post, s.comb = np.zeros((M, 4), np.float32), np.zeros((M, 4, 4), np.float32)
        else:
            s.h = RF.bf16(np.stack([hidden(M) for _ in range(4)], 1) * (1 + .3 * g.random((M, 4, 1))))
            s.pre, s.post, s.comb = (o.value.astype(np.float32) for o in X.coef(s.h, *(st.plain(l, f"hc_ffn_{q}") for q in ("fn", "scale", "base"))))
        s.G = np.stack([noise(M, "ffn.shared_experts.w2") * .3, noise(M, "ffn.shared_experts.w2") * .2]).astype(np.float32)
        s.floor = max(p0 - 100, 0)                            # some of the first rows' windows end at it
        s.ring0 = np.zeros((RING, 512))
        wp = np.arange(max(p0 - RING, 0), p0)
        if wp.size:
            wkv = s.X("attn.wkv")
            s.ring0[wp % RING] = X.kv_row(wkv(wkv.rot(attn_x(wp.size)).value, "bf16").value, st.plain(l, "attn.kv_norm.weight"), s.cosT[wp], s.sinT[wp]).value
        s.vis, s.nk = (s.pos + 1) // 2, (p0 + M) // 2
        s.B = dict(h=put(b16(s.h)), pre=put(s.pre), post0=put(s.post), comb0=put(s.comb), G0=put(s.G[0]), G1=put(s.G[1]), pos=put(s.pos),
                   nil=put(np.full(M, -1, np.int64)), vis=put(s.vis), ring=put(b16(s.ring0)))
        if l == 0: s.B.update(emb=put(s.emb), ids=put(np.arange(M, dtype=np.int64)))
        if s.ratio:
            src = W.kv_source(l)
            cw, m = s.X("attn.compressor.wkv", src), 4096
            base = X.rmsnorm(RF.bf16(cw(cw.rot(attn_x(m)).value, "bf16").value), st.plain(src, "attn.compressor.norm.weight")).value
            cs, sn = X.rope_tables(m, True)
            _, codes, sc, _ = X.fp4_row(RF.bf16(X.rope(base, cs, sn).value), 16, True)
            tile = g.integers(0, m, s.nk)
            s.codes0, s.sc0 = codes[tile], sc[tile]
            if s.kv: s.codes0[p0 // 2:], s.sc0[p0 // 2:] = 0xFF, 0xFF     # the chunk's own groups: not there yet
            s.B.update(comp=put(s.codes0), comp_s=put(s.sc0), gpos=put(s.pos[::2].copy()), gt=put(s.pos[::2] // 2))
        if s.idx:
            ik, c_, s_, s.keys = s.X("attn.indexer.wk", src), [], [], np.empty((s.nk, 128), np.float32)
            bk = ik(ik.rot(base).value, "bf16").value[tile]
            for i in range(0, s.nk, 32768):
                q = bk[i:i + 32768]
                q = X.rmsnorm(q + .5 * np.sqrt((q * q).mean()) * g.standard_normal(q.shape), st.plain(src, "attn.indexer.k_norm.weight")).value
                p = np.arange(i, i + len(q)) * 2
                v, c, e, _ = X.fp4_row(X.rope(q, s.cosT[p], s.sinT[p]).value, 32, False)
                s.keys[i:i + 32768] = v; c_.append(c); s_.append(e)
            s.ikc0, s.iks0 = np.concatenate(c_), np.concatenate(s_)
            s.ikc0[p0 // 2:], s.iks0[p0 // 2:] = 0xFF, 0xFF
            s.raw0 = g.standard_normal((2, RAW, 512)).astype(np.float32)
            s.B.update(ikeys=put(s.ikc0), ikeys_s=put(s.iks0), raw_kv=put(s.raw0[0]), raw_gate=put(s.raw0[1]))
        elif s.ratio:
            top = np.full((M, 512), -1, np.int64)
            for r, v in enumerate(s.vis):
                n = min(int(v), 512)
                top[r, :n] = np.sort(g.choice(int(v), n, False))
            s.top_in = top
            s.B["top_in"] = put(top)
        if s.eng:
            s.eg = RF.bf16(g.standard_normal((M, 6144)) * .5)
            s.B.update(eg0=put(b16(s.eg[:, :3072])), eg1=put(b16(s.eg[:, 3072:])), ekv=Buf(R * 10 * D), xe=Buf(R * 12288))
        n = R
        sizes = dict(h1=n * 8 * D, h2=n * 8 * D, he=n * 8 * D, part=n * 40 * 128, pre_a=n * 16, pre_f=n * 16, post=n * 16, comb=n * 64, xA=n * 2 * D, xF=n * 2 * D,
                     xh=4 * n * 2 * D, qa=n * 2560, ykv=n * 1024, ckv=n * 2048, cgate=n * 2048, qr=n * 2560, xq=n * 2560, xiq=n * 2560, win=n * 1024, q=n * 65536, q0=n * 65536, xo=n * 65536,
                     o=n * 65536, u=n * 16384, xu=n * 16384, at=2 * n * 4 * D, lat2=n * 512, lat=n * 512, xl=n * 512, ikp=n * 128, iq=n * 8192, iq4=n * 8192, iw=n * 64, top=n * 4096, err=16)
        if s.idx: sizes.update(score=IDX_ROWS * cdiv(s.nk, 64) * 256, tmax=IDX_ROWS * (cdiv(s.nk, 64) + 3) * 4)
        for a, z in sizes.items(): s.B[a] = Buf(z)
        s.state = [a for a in ("ring", "comp", "comp_s", "ikeys", "ikeys_s", "raw_kv", "raw_gate") if a in s.B] if s.kv else ["ring"]
        s.state0 = {a: s.B[a].down((s.B[a].size,), np.uint8) for a in s.state}

    def X(s, n, l=None):
        l = s.l if l is None else l
        if (l, n) not in s.lx: s.lx[l, n] = X.Linear(s.st, l, n)
        return s.lx[l, n]

    def p(s, n, at=0):
        return s.B[n].p + at

    def dn(s, n, shape, dt, at=0):
        return s.B[n].down(shape, dt, at)

    def go(s, step, mod, sym, grid, *a, out=()):
        """out: the buffers the launch must fill, or (buffer, poison byte, offset, bytes)"""
        if s.times is None:
            for o in out: s.B[o].poison() if isinstance(o, str) else s.B[o[0]].poison(*o[1:])
        else:
            e = H.Event(); e.record()
        g, b = grid
        H.launch(s.k.fn(mod, sym), g, b, a, 0, sym)
        if s.times is not None:
            f = H.Event(); f.record(); s.times.append((step, e, f))

    def say(s, what, ok, txt=""):
        s.results.append((what, bool(ok)))
        if s.loud or not ok: print(("  PASS " if ok else "  FAIL ") + f"{what}: {txt}", flush=True)

    def cmp(s, what, got, o, frac=0.01):
        s.say(what, *verdict(got, o, frac))

    def gemm(s, step, ls, R, out):
        """ls: (linear, xh, ldx, y, ldy, dt, folds, (K, first K tile))"""
        a, g = SS["tf_ds_exl3_gargs"](), C.c_int(0)
        for w, xh, ldx, y, ldy, dt, f, part in ls:
            K, t0 = part or (w["K"], 0)
            L = s.k.sh.s_gemm_add(C.byref(a), C.byref(g), R, K, w["K"], w["N"], w["K2"], w["T"].p + t0 * 128 * w["K2"], w["svh"].p, xh, ldx, y, ldy, dt)
            for n, v in f.items(): setattr(L.contents, n, v)
        if g.value <= 0: raise Fail(f"{step}: fill_gemm_add refuses the arguments")
        s.go(step, "fill_gemm", f"tf_ds_card_fill_gemm_k{ls[0][0]['K2']}", ((g.value,), 256), a, out=out)

    def struct(s, step, name, a, grid, out, mod=None, sym=None):
        if "fill" in name: s.k.ok(name, a)
        s.go(step, mod or {"fill_mix": "fill_mix", "fill_finish": "fill_mix"}.get(name, "fill_attn"), sym or "tf_ds_card_" + name, grid, a, out=out)

    def site(s, site, r0, R, np_, x, xo, g, post, comb, pre_in, pre_out, out, rots):
        a = args_of("tf_ds_card_fill_mix_args", x=x, xo=s.p(xo) if np_ else 0, g=g if np_ else [0, 0], post=post, comb=comb, pre_in=pre_in, fn=s.pl[f"hc_{site}_fn"].p, part=s.p("part"),
                    out=s.p(out), rows=R, np=np_)
        s.struct(site + ".mix", "fill_mix", a, s.k.grid("fill_mix_grid" if np_ else "fill_mix0_grid", R), ("part", out) + ((xo,) if np_ and s.p(xo) != x else ()), sym="tf_ds_card_fill_mix" + ("" if np_ else "0"))
        if s.ref: s.part_bits(site, bf(s.dn(xo, (R, 4, D), np.uint16)) if np_ else s.streams, R, np_)
        a = args_of("tf_ds_card_fill_finish_args", part=s.p("part"), scale=s.pl[f"hc_{site}_scale"].p, base=s.pl[f"hc_{site}_base"].p, nw=s.pl[f"{site}_norm.weight"].p, out=s.p(out), pre_out=s.p(pre_out),
                    post=s.p("post"), comb=s.p("comb"), rot_s=[s.lin[n]["suh"].p for n in rots], rot_o=[s.p("xh", i * R * 2 * D) for i in range(len(rots))], eps=EPS, hc_eps=HEPS, rows=R, iters=20)
        s.struct(site + ".finish", "fill_finish", a, s.k.grid("fill_finish_grid", R), (pre_out, "post", "comb") + (("xh",) if rots else ()))

    def part_bits(s, site, x, R, np_):
        """the partial dots against the HIP kernel's order of sums, bit for bit, on two rows (extended precision, rounded at every step)"""
        rows = [0, R - 1]
        got = s.dn("part", (R, 40, 32), np.float32)
        if not np.isfinite(got[:, :, :25]).all(): return s.say(site + " partial dots", False, "not finite")
        f32, LD = lambda v: v.astype(np.float32), np.longdouble
        xs, fn = x[rows].reshape(len(rows), 40, 512).astype(LD), s.st.plain(s.l, f"hc_{site}_fn").reshape(24, 40, 512).astype(LD)
        if np_:
            e = np.zeros((len(rows), 40, 24), np.float32)
            for c in range(512): e = f32(xs[:, :, None, c] * fn[:, :, c].T[None] + e.astype(LD))
        else:
            v = f32(xs[:, :, None] * fn.transpose(1, 0, 2)[None]).astype(np.float32)
            p = xs[:, :, None] * fn.transpose(1, 0, 2)[None]
            q = f32(p[..., 0::2] + v[..., 1::2].astype(LD))                       # fma(x0, f0, x1 f1)
            t = (q[..., 0::2] + q[..., 1::2]).reshape(*q.shape[:3], 4, 32)        # tiles, lanes
            for b in (8, 4, 2, 1, 16):
                lane = np.arange(32)
                t = t + t[..., lane ^ b]
            e = t[..., 0, 0]
            for k in range(1, 4): e = e + t[..., k, 0]
        n = int((got[rows][:, :, :24] != e).sum())
        s.say(site + " partial dots = HIP's order", n == 0, f"{n} of {e.size} differ in a bit")

    def coefs(s, site, x, pre, out, R, pre_out):
        for k, o in zip((pre_out, "post", "comb"), X.coef(x, *(s.st.plain(s.l, f"hc_{site}_{q}") for q in ("fn", "scale", "base")))): s.cmp(f"{site} {k}", s.dn(k, o.exact.shape, np.float32), o)
        s.cmp(f"{site} x", s.dn(out, (R, D), np.uint16), X.collapse_norm(x, pre, s.st.plain(s.l, f"{site}_norm.weight")))
        return bf(s.dn(out, (R, D), np.uint16))

    inplace = False

    def part(s, r0, R, ref=False):
        """rows r0 .. r0 + R - 1 of the chunk; ref: every step against float64"""
        s.ref = ref
        l, k, pl, lin, sl = s.l, s.k, s.pl, s.lin, slice(r0, r0 + R)
        P = lambda n: s.st.plain(l, n)
        at = lambda n, b: s.p(n, r0 * b)
        cs, sn, start = s.cosT[s.pos[sl]], s.sinT[s.pos[sl]], s.p0 + r0
        x, po, co, g, np_ = at("h", 8 * D), at("post0", 16), at("comb0", 64), [at("G0", 4 * D), at("G1", 4 * D)], 2
        streams = "h1"
        if l == 0:
            s.go("embed", "mix", "tf_ds_card_embed_init", ((5 * R,), 256), args_of("tf_ds_card_embed_args", emb=at("emb", 2 * D), ids=s.p("ids"), h=s.p("he"), pre=s.p("pre_f"), rows=R), out=("he", "pre_f"))
            if ref:
                s.say("embedding streams", np.array_equal(s.dn("he", (R, 4, D), np.uint16), b16(s.h[sl])) and np.array_equal(s.dn("pre_f", (R, 4), np.float32), s.pre[sl]))
            x, np_, streams = s.p("he"), 0, "he"
        if s.eng:
            w = lin["engram.wkv"]
            a = args_of("tf_ds_card_fill_engram_rot_args", x=[at("eg0", 6144), at("eg1", 6144)], suh=w["suh"].p, xh=s.p("xe"), rows=R)
            s.struct("engram rot", "fill_engram_rot", a, k.grid("fill_engram_rot_grid", R), ("xe",), mod="fill_gemm")
            s.gemm("engram wkv", [(w, s.p("xe"), 6144, s.p("ekv"), 5 * D, BF16, {}, None)], R, ["ekv"])
            if ref:
                xe, v = s.dn("xe", (R, 6144), np.float16), s.dn("ekv", (R, 5 * D), np.uint16)
                s.cmp("rotated for engram.wkv", xe, s.X("engram.wkv").rot(s.eg[sl])); s.cmp("engram.wkv", v, product(s.X("engram.wkv"), xe, "bf16"))
                s.ekv = bf(v).reshape(R, 5, D)
            a = args_of("tf_ds_card_engram_args", h=x, kv=s.p("ekv"), qk=pl["qk"].p, out=s.p("he"), g=g + [0, 0], post=po, comb=co, eps=EPS, rows=R, np=2)
            s.go("engram", "mix", "tf_ds_card_engram_gate", ((R,), 256), a, out=("he",))
            if ref: s.engram(sl, R)
            x, np_, streams = s.p("he"), 0, "he"
        s.streams = bf(s.dn("he", (R, 4, D), np.uint16)) if ref and not np_ else None
        ins = ["attn.wq_a", "attn.wkv"] + (["attn.compressor.wkv", "attn.compressor.wgate"] if s.kv else [])
        s.site("attn", r0, R, np_, x, "h1", g, po, co, at("pre", 16), "pre_a", "xA", ins)
        xh = lambda i: s.p("xh", i * R * 2 * D)
        if ref:
            if np_: s.cmp("streams posted", s.dn("h1", (R, 4, D), np.uint16), X.post(s.h[sl], [s.G[0, sl], s.G[1, sl]], s.post[sl], s.comb[sl]))
            h1 = bf(s.dn(streams, (R, 4, D), np.uint16))
            xA = s.coefs("attn", h1, s.pre[sl], "xA", R, "pre_a")
            mid = [s.dn(n, z, np.float32) for n, z in (("pre_a", (R, 4)), ("post", (R, 4)), ("comb", (R, 4, 4)))]
            xhs = [s.dn("xh", (R, D), np.float16, i * R * 2 * D) for i in range(len(ins))]
            for i, n in enumerate(ins): s.cmp("rotated for " + n, xhs[i], s.X(n).rot(xA))
        outs = [("qa", BF16), ("ykv", BF16), ("ckv", F32), ("cgate", F32)]
        s.gemm("wq_a, wkv" + (", c_wkv, c_wgate" if s.kv else ""), [(lin[n], xh(i), D, s.p(outs[i][0]), lin[n]["N"], outs[i][1], {}, None) for i, n in enumerate(ins)], R, [o[0] for o in outs[:len(ins)]])
        I = {}
        if ref:
            for i, n in enumerate(ins):
                o, dt = outs[i]
                got = s.dn(o, (R, lin[n]["N"]), np.uint16 if dt == BF16 else np.float32)
                s.cmp(n, got, product(s.X(n), xhs[i], "bf16" if dt == BF16 else "f32")); I[o] = bf(got) if dt == BF16 else got
        s.go("q_kv_norm", "attn", "tf_ds_card_q_kv_norm", k.grid("q_kv_norm_grid", R), args_of("tf_ds_card_q_kv_norm_args", x=s.p("qa"), w=pl["attn.q_norm.weight"].p, out=s.p("qr"), s0=lin["attn.wq_b"]["suh"].p,
             h0=s.p("xq"), s1=lin["attn.indexer.wq_b"]["suh"].p if s.idx else 0, h1=s.p("xiq") if s.idx else 0, y=s.p("ykv"), wk=pl["attn.kv_norm.weight"].p, cos=s.cos.p, sin=s.sin.p, pos=at("pos", 8), kout=s.p("win"),
             ring=s.p("ring"), slots=s.p("nil"), xs=1280, rows=R, eps=EPS), out=("qr", "xq", "win") + (("xiq",) if s.idx else ()))
        if ref:
            got = s.dn("qr", (R, 1280), np.uint16)
            s.cmp("q normed", got, X.rmsnorm(I["qa"], P("attn.q_norm.weight")))
            s.cmp("rotated for wq_b", s.dn("xq", (R, 1280), np.float16), s.X("attn.wq_b").rot(bf(got)))
            if s.idx: s.cmp("rotated for idx wq_b", s.dn("xiq", (R, 1280), np.float16), s.X("attn.indexer.wq_b").rot(bf(got)))
            s.cmp("window rows", bf(s.dn("win", (R, 512), np.uint16)), window(I["ykv"], P("attn.kv_norm.weight"), cs, sn))
        if s.kv: s.keys_part(r0, R, I)
        end = (start + R) // 2
        if s.idx: s.index_part(r0, R, end, xA if ref else None, cs, sn)
        fold = dict(rcos=s.cos.p, rsin=s.sin.p, rpos=at("pos", 8), rhd=512, rrd=64)
        if ref:                                               # once without its RoPE, to judge the product by itself
            s.gemm("", [(lin["attn.wq_b"], s.p("xq"), 1280, s.p("q0"), 32768, BF16, {}, None)], R, ["q0"])
            q0 = s.dn("q0", (R, 32768), np.uint16); s.cmp("attn.wq_b", q0, product(s.X("attn.wq_b"), s.dn("xq", (R, 1280), np.float16), "bf16"))
        s.gemm("wq_b + RoPE", [(lin["attn.wq_b"], s.p("xq"), 1280, s.p("q"), 32768, BF16, fold, None)], R, ["q"])
        if ref: q = s.dn("q", (R, 64, 512), np.uint16); s.cmp("q roped", q, X.rope(bf(q0).reshape(R, 64, 512), cs[:, None], sn[:, None])); q = bf(q)
        nidx = 0 if not s.ratio else 512
        top = s.p("top") if s.idx else at("top_in", 4096) if s.ratio else 0
        a = args_of("tf_ds_card_fill_attn_args", q=s.p("q"), win=s.p("win"), ring=s.p("ring"), codes=s.p("comp") if nidx else 0, scales=s.p("comp_s") if nidx else 0, idx=top, sink=pl["attn.attn_sink"].p, cos=s.cos.p, sin=s.sin.p,
                    suh=s.woa_suh.p, xh=s.p("xo"), out=s.p("o") if ref else 0, start=start, floor=s.floor, rows=R, heads=64, ring_size=RING, n_idx=nidx, scale=SCALE)
        s.struct("attention", "fill_attn", a, k.grid("fill_attn_grid", R, 64), ("xo", "o"))
        if ref: xo = s.attention(r0, R, q, nidx, cs, sn)
        a = args_of("tf_ds_card_fill_ring_args", win=s.p("win"), ring=s.p("ring"), start=start, rows=R, ring_size=RING)
        s.struct("ring", "fill_ring", a, k.grid("fill_ring_grid", R), ())
        b, fo = lin["attn.wo_b"], lambda i: dict(rsuh=lin["attn.wo_b"]["suh"].p, rxh=s.p("xu"), ldr=8192, roff=1024 * i)
        s.gemm("wo_a", [(lin[f"attn.wo_a.slice.{i}"], s.p("xo", i * R * 8192), 4096, s.p("u", i * 2048), 8192, BF16, fo(i), None) for i in range(8)], R, ["u", "xu"])
        s.gemm("wo_b", [(b, s.p("xu", i * 8192), 8192, s.p("at", i * R * 4 * D), D, F32, {}, (4096, 256 * i)) for i in range(2)], R, ["at"])
        if ref:
            u, xu, ha = s.dn("u", (R, 8, 1024), np.uint16), s.dn("xu", (R, 8192), np.float16), s.dn("at", (2, R, D), np.float32)
            for i in range(8): s.cmp(f"attn.wo_a.slice.{i}", u[:, i], product(s.X(f"attn.wo_a.slice.{i}"), xo[i], "bf16"))
            whole = s.X("attn.wo_b"); s.cmp("rotated for attn.wo_b", xu, whole.rot(bf(u).reshape(R, 8192)))
            if whole.w is None: whole.mul(xu[:1])
            for i in range(2):
                hl = X.Linear.__new__(X.Linear); hl.K, hl.N, hl.svh, hl.w = 4096, D, whole.svh, whole.w[4096 * i:4096 * (i + 1)]
                s.cmp(f"attn.wo_b, rank {i}'s half", ha[i], product(hl, xu[:, 4096 * i:4096 * (i + 1)]))
        s.site("ffn", r0, R, 2, s.p(streams), streams if s.inplace else "h2", [s.p("at"), s.p("at", R * 4 * D)], s.p("post"), s.p("comb"), s.p("pre_a"), "pre_f", "xF", [])
        if ref:
            s.cmp("streams posted (ffn)", s.dn("h2", (R, 4, D), np.uint16), X.post(h1, list(ha), mid[1], mid[2]))
            s.coefs("ffn", bf(s.dn("h2", (R, 4, D), np.uint16)), mid[0], "xF", R, "pre_f")
        return end

    def engram(s, sl, R):
        a = args_of("tf_ds_card_hc_args", x=s.p("h", sl.start * 8 * D), xo=s.p("h2"), g=[s.p("G0", sl.start * 4 * D), s.p("G1", sl.start * 4 * D), 0, 0], post=s.p("post0", sl.start * 16), comb=s.p("comb0", sl.start * 64), rows=R, np=2)
        s.go("", "mix", "tf_ds_card_hc_post", ((5 * R,), 256), a, out=("h2",))   # the post alone, for the gate's reference
        got = s.dn("h2", (R, 4, D), np.uint16)
        s.cmp("streams posted (Engram)", got, X.post(s.h[sl], [s.G[0, sl], s.G[1, sl]], s.post[sl], s.comb[sl]))
        h, kv, qk = bf(got), s.ekv, s.qk.astype(np.float64)
        rs = 1 / np.sqrt((h ** 2).mean(-1) + EPS) / np.sqrt((kv[:, :4] ** 2).mean(-1) + EPS) / np.sqrt(D)
        t = h * qk * kv[:, :4]
        dot = t.sum(-1) * rs
        f = lambda v: 1 / (1 + np.exp(-np.sign(v) * np.sqrt(np.maximum(np.abs(v), 1e-6))))
        db = 32 * X.U * np.sqrt(D) * np.sqrt((t ** 2).sum(-1)) * rs + X.gamma(32) * np.abs(dot)
        gt, dg = f(dot), np.maximum(np.abs(f(dot + db) - f(dot)), np.abs(f(dot - db) - f(dot))) + X.gamma(16)
        e = h + gt[..., None] * kv[:, 4:5]
        s.cmp("Engram gate", s.dn("he", (R, 4, D), np.uint16), X.out(e, X.gamma(4) * np.abs(e) + dg[..., None] * np.abs(kv[:, 4:5]), "bf16"))

    def store(s, step, kv, d, nw, lat, c, r0, F, out):
        g0 = (s.p0 + r0) // 2
        sz = 32 if d == 512 else 4
        s.go(step, "attn", "tf_ds_card_kv_store", s.k.grid("kv_store_grid", F, d), args_of("tf_ds_card_kv_store_args", kv=kv, w=s.pl[nw].p, lat=lat, cos=s.cos.p, sin=s.sin.p, gpos=s.p("gpos", r0 * 4), codes=s.p(c), scales=s.p(c + "_s"),
             target=s.p("gt", r0 * 4), rows=F, d=d, eps=EPS), out=out + ((c, 0xFF, g0 * d // 2, F * d // 2), (c + "_s", 0xFF, g0 * sz, F * sz)))

    def stored(s, what, lat, c, d, r0, F):
        gp, sz = s.pos[r0:r0 + 2 * F:2], 32 if d == 512 else 4
        g0 = int(gp[0] // 2)
        v = RF.fp4_unpack(s.dn(c, (F, d // 2), np.uint8, g0 * d // 2), s.dn(c + "_s", (F, sz), np.uint8, g0 * sz), 16 if d == 512 else 32, d == 512)
        s.cmp(what, v, X.fp4_out(X.rope(lat, s.cosT[gp], s.sinT[gp]), 16 if d == 512 else 32, d == 512), 0.001)
        return v

    def keys_part(s, r0, R, I):
        F, P, w = R // 2, lambda n: s.st.plain(s.l, n), s.lin["attn.indexer.wk"]
        a = args_of("tf_ds_card_fill_compress_args", kv=s.p("ckv"), gate=s.p("cgate"), lat=s.p("lat2"), raw_kv=s.p("raw_kv"), raw_gate=s.p("raw_gate"), start=s.p0 + r0, rows=R, raw_rows=RAW)
        s.struct("compress", "fill_compress", a, s.k.grid("fill_compress_grid", R), ("lat2",))
        s.store("latent store", s.p("lat2"), 512, "attn.compressor.norm.weight", s.p("lat"), "comp", r0, F, ("lat",))
        a, n = SS["tf_ds_exl3_rargs"](), C.c_int(0)
        s.k.sh.s_rot_add(C.byref(a), C.byref(n), F, 512, s.p("lat"), 512, BF16, w["suh"].p, s.p("xl"))
        s.go("i_wk rot", "dense", "tf_ds_card_rot_many", ((cdiv(n.value, 4),), 128), a, out=("xl",))
        s.gemm("i_wk", [(w, s.p("xl"), 512, s.p("ikp"), 128, BF16, {}, None)], F, ["ikp"])
        s.store("index key store", s.p("ikp"), 128, "attn.indexer.k_norm.weight", 0, "ikeys", r0, F, ())
        if not s.ref: return
        lat2 = s.dn("lat2", (F, 512), np.uint16); s.cmp("pairs compressed", lat2, X.compress2(I["ckv"].reshape(F, 2, 512), I["cgate"].reshape(F, 2, 512)))
        n = min(R, RAW); q = s.pos[r0 + R - n:r0 + R] % RAW
        s.say("raw rows", all(np.array_equal(s.dn(b, (RAW, 512), np.float32)[q], I[y][R - n:]) for b, y in (("raw_kv", "ckv"), ("raw_gate", "cgate"))))
        lat = s.dn("lat", (F, 512), np.uint16); s.cmp("latents normed", lat, X.rmsnorm(bf(lat2), P("attn.compressor.norm.weight")))
        s.stored("latents stored", bf(lat), "comp", 512, r0, F)
        xl = s.dn("xl", (F, 512), np.float16); s.cmp("rotated for idx wk", xl, s.X("attn.indexer.wk").rot(bf(lat)))
        ik = s.dn("ikp", (F, 128), np.uint16); s.cmp("attn.indexer.wk", ik, product(s.X("attn.indexer.wk"), xl, "bf16"))
        s.keys[(s.p0 + r0) // 2:(s.p0 + r0) // 2 + F] = s.stored("index keys stored", X.rmsnorm(bf(ik), P("attn.indexer.k_norm.weight")).value, "ikeys", 128, r0, F)

    def index_part(s, r0, R, end, xA, cs, sn):
        P = lambda n: s.st.plain(s.l, n)
        s.gemm("i_wq_b", [(s.lin["attn.indexer.wq_b"], s.p("xiq"), 1280, s.p("iq"), 4096, BF16, {}, None)], R, ["iq"])
        s.go("i_rope_qd", "attn", "tf_ds_card_rope_qd", s.k.grid("rope_qd_grid", R), args_of("tf_ds_card_rope_qd_args", x=s.p("iq"), out=s.p("iq4"), cos=s.cos.p, sin=s.sin.p, pos=s.p("pos", r0 * 8), rows=R), out=("iq4",))
        s.go("i_wts", "index", "tf_ds_card_index_wts", ((R, 4), 256), s.p("xA"), I64(D), s.pl["wproj"].p, s.p("iw"), 0.015625, out=("iw",))
        if s.ref:
            iq = s.dn("iq", (R, 4096), np.uint16); s.cmp("attn.indexer.wq_b", iq, product(s.X("attn.indexer.wq_b"), s.dn("xiq", (R, 1280), np.float16), "bf16"))
            iq4 = bf(s.dn("iq4", (R, 32, 128), np.uint16)); s.cmp("index query", iq4, X.rope_qd(bf(iq).reshape(R, 32, 128), cs, sn), 0.001)
            s.cmp("index weights", s.dn("iw", (R, 32), np.uint16), idx_weights(xA, P("attn.indexer.weights_proj.weight")))
            iw, ok, same, n, worst = bf(s.dn("iw", (R, 32), np.uint16)), 0, 0, 0, 0.
        ld, sms = cdiv(end, 64) * 64, H.SMS
        s.B["err"].poison(0)
        if s.times is None: s.B["top"].poison(0xFE)
        for q in range(0, R, IDX_ROWS):
            n_, v = min(IDX_ROWS, R - q), s.p("vis", (r0 + q) * 8)
            s.go("i_score", "index", "tf_ds_card_index_score_t2", ((min(2 * sms, cdiv(end, 256)), cdiv(n_, 4)), 128), args_of("tf_ds_card_index_args", q=s.p("iq4", q * 8192), k=s.p("ikeys"), ks=s.p("ikeys_s"), w=s.p("iw", q * 64), vis=v,
                 out=s.p("score"), tmax=s.p("tmax"), err=s.p("err"), rows=n_, n=end, rb=4), out=("score",))
            s.go("i_select", "index", "tf_ds_card_index_select", ((n_,), 1024), args_of("tf_ds_card_index_select_args", score=s.p("score"), tmax=s.p("tmax"), vis=v, out=s.p("top", q * 4096), rows=n_, n=end, k=512))
            if not s.ref: continue
            for r in sorted({0, 1, n_ // 2, n_ - 1}):
                vis = int(s.vis[r0 + q + r]); n += 1
                if not vis:                                   # position 0: no key yet
                    ok += bool((s.dn("top", (512,), np.int64, (q + r) * 4096) == -1).all()); continue
                sf, b = X.scores(iq4[q + r], iw[q + r], s.keys[:vis].astype(np.float64))
                sc = s.dn("score", (vis,), np.float32, r * ld * 4).astype(np.float64)
                e = float((np.abs(sc - sf) / np.maximum(b, 1e-300)).max()) if np.isfinite(sc).all() else np.inf
                worst = max(worst, e)
                t, want = s.dn("top", (512,), np.int64, (q + r) * 4096), min(vis, 512)
                if (t[:want] < 0).any() or (t[:want] >= vis).any() or not (t[want:] == -1).all(): continue
                a, c = X.top_allowed(sf.astype(np.float32).astype(np.float64), b, 512, t[:want]); ok += a; same += c
        if s.ref:
            t = s.dn("top", (R, 512), np.int64); v = s.vis[r0:r0 + R]
            s.say("index scores", worst <= 1 and s.dn("err", (1,), np.int32)[0] == 0, f"{n} rows, max error {worst:.3f} of the fp32 bound")
            s.say("selection", ok == n and ids_ok(t, v), f"every row's ids rise, then padding; of the sampled rows, {same} of {n} rows are the float64 choice, {ok} within the scores' bound")

    def attention(s, r0, R, q, nidx, cs, sn):
        ring, win = bf(s.dn("ring", (RING, 512), np.uint16)), bf(s.dn("win", (R, 512), np.uint16))
        start = s.p0 + r0
        if nidx:
            ids = s.dn("top", (R, 512), np.int64) if s.idx else s.top_in[r0:r0 + R]
            c, sc = s.dn("comp", s.codes0.shape, np.uint8), s.dn("comp_s", s.sc0.shape, np.uint8)

        def keys():
            for r in range(R):
                p = np.arange(max(start + r - 127, s.floor), start + r + 1)
                kk = [np.where((p >= start)[:, None], win[np.maximum(p - start, 0)], ring[p % RING])]
                if nidx: i = np.minimum(ids[r][ids[r] >= 0], len(c) - 1); kk.append(RF.fp4_unpack(c[i], sc[i], 16, True))
                yield np.concatenate(kk)
        o = X.attention(q, keys(), s.st.plain(s.l, "attn.attn_sink").astype(np.float64), cs, sn)
        got = s.dn("o", (R, 64, 512), np.uint16); s.cmp("attention", got, o, None)
        xo, v = s.dn("xo", (8, R, 4096), np.float16), bf(got).reshape(R, 8, 4096)
        for i in range(8): s.cmp(f"rotated for attn.wo_a.slice.{i}", xo[i], s.X(f"attn.wo_a.slice.{i}").rot(v[:, i]))
        return xo

    def reset(s):
        for a, v in s.state0.items(): s.B[a].up(v)

    OUT = dict(h2=8 * D, xF=2 * D, pre_f=16, post=16, comb=64, qa=2560, ykv=1024, xq=2560, win=1024, q=65536, u=16384, xu=16384)

    def chunk(s, cuts, ref=False):
        """the chunk in parts of `cuts` rows: {output: every row's bytes}, and the state left behind"""
        assert sum(cuts) == s.M
        s.reset()
        got, r0 = {}, 0
        names = dict(s.OUT, **({"ekv": 10 * D} if s.eng else {}), **({"iq4": 8192, "iw": 64, "top": 4096} if s.idx else {}))
        for R in cuts:
            s.part(r0, R, ref)
            st = "h2" if not s.inplace else "h1" if s.l and not s.eng else "he"
            for n, b in names.items(): got.setdefault(n, []).append(s.dn(st if n == "h2" else n, (R, b), np.uint8))
            got.setdefault("at", []).append(s.dn("at", (2, R, 4 * D), np.uint8).transpose(1, 0, 2))
            got.setdefault("xo", []).append(s.dn("xo", (8, R, 8192), np.uint8).transpose(1, 0, 2))
            r0 += R
        got = {n: np.concatenate(v) for n, v in got.items()}
        got.update({"state " + a: s.dn(a, (s.B[a].size,), np.uint8) for a in s.state})
        return got


def product(l, xh, fmt="f32"):
    """ref.Linear's product with its bound scaled by the size the running sums reach, not by what is left of them: where a row's sum
    over K cancels (layer 14's compressor.wgate: partial sums nine times the result) the errors are the partial sums'"""
    e, b = l.mul(xh)
    x = np.asarray(xh, np.float64)
    walk = np.concatenate([(x * x) @ np.square(l.w[:, a:a + 8192].astype(np.float64)) for a in range(0, l.N, 8192)], 1).reshape(len(x), -1, 128).mean(-1)
    return X.out(e, np.maximum(b, 16 * X.U * np.sqrt(l.K) * np.repeat(np.sqrt(walk), 128, -1) * np.abs(l.svh.astype(np.float64))), fmt)


def window(y, w, cs, sn):
    """ref.py's kv_row, wider at the few pairs where the normed value lies so close to a bf16 midpoint that it may round to either
    side (a pair whose rotation cancels then moves by more than an FP8 step)"""
    o, n = X.kv_row(y, w, cs, sn), X.rmsnorm(y, w)
    near = np.abs(np.abs(n.exact - n.value) - X.ulp_bf16(n.exact) / 2) <= n.bound
    dx = np.where(near, X.ulp_bf16(n.exact), 0)
    r = X.rope(n.value, cs, sn, dx)
    return o._replace(bound=o.bound + np.where(X.rope(n.value, cs, sn).bound < r.bound, 2 * r.bound, 0))


def ids_ok(t, vis):
    """Every row of t: min(vis, 512) different keys below vis in rising order, then -1."""
    used = np.arange(t.shape[1]) < np.minimum(vis, t.shape[1])[:, None]
    return bool(np.where(used, (t >= 0) & (t < vis[:, None]), t == -1).all() and ((np.diff(t, axis=1) > 0) | ~used[:, 1:]).all())


def idx_weights(x, wp):
    """ref.py's idx_weights with a bound that holds where a sum cancels to less than its own error: |bf16(a) - bf16(b)| <= |a - b| + ulp"""
    w = wp.astype(np.float16).astype(np.float64)
    e, b = x @ w.T, 16 * X.U * np.sqrt(D) * np.sqrt((x * x) @ (w * w).T)
    near = np.abs(np.abs(e - RF.bf16(e)) - X.ulp_bf16(e) / 2) <= b
    return X.out(RF.bf16(e) * X.IDX_SCALE, np.where(near, b + X.ulp_bf16(np.abs(e) + b), 0) * X.IDX_SCALE, "bf16")


CUTS = [(768, 640, 640), (512, 512, 1024), (384, 256, 384, 1024), (128, 1000, 896, 24)]


def check(st, l, k, p0, loud=True, cuts=CUTS):
    s = Layer(st, l, k, p0)
    s.loud = loud
    a = s.chunk((1024, 1024), True)
    b0 = s.chunk((1024, 1024))
    bad = [n for n in a if not np.array_equal(a[n], b0[n])]
    s.say("a second run has the same bits", not bad, ", ".join(bad))
    for c in cuts:
        b = s.chunk(c)
        bad = [n for n in a if a[n].shape != b[n].shape or not np.array_equal(a[n], b[n])]
        s.say(f"cut {c}: the same bits as (1024, 1024)", not bad, "differ: " + ", ".join(bad) if bad else f"{len(a)} outputs and states")
    s.inplace = True
    b = s.chunk((640, 1024, 384))
    s.inplace = False
    bad = [n for n in a if not np.array_equal(a[n], b[n])]
    s.say("the ffn mix in place (xo = x): the same bits", not bad, ", ".join(bad))
    keep = {n: s.B[n] for n in ("G0", "G1", "eg0", "eg1", "emb") if n in s.B}      # what the engine leaves in the slab
    for n, d in keep.items():
        s.B[n] = H.Host(d.size); s.B[n].a[:] = d.down((d.size,), np.uint8)
    b = s.chunk((768, 640, 640))
    bad = [n for n in a if not np.array_equal(a[n], b[n])]
    s.say("partials, hash rows and embeddings read from host memory: the same bits", not bad, ", ".join(bad))
    s.B.update(keep)
    s.say("guard bytes", Buf.guards())
    n = sum(ok for _, ok in s.results)
    mem = sum(b.size for b in Buf.all) / 2 ** 20
    Buf.drop()
    return n, len(s.results), mem, [w for w, ok in s.results if not ok]


def timing(st, l, k, p0, rows, reps=7):
    s = Layer(st, l, k, p0)
    s.loud = False
    for R in rows:
        runs = []
        for i in range(reps + 1):
            s.reset(); s.times = []
            s.part(0, R)
            H.sync()
            t = {}
            for n, e, f in s.times: t[n] = t.get(n, 0) + f.us_since(e)
            t["all, first start to last end"] = s.times[-1][2].us_since(s.times[0][1])
            if i: runs.append(t)
        print(f"layer {l}, {R} rows, sm_{k.arch}: " + ", ".join(f"{n} {np.median([r[n] for r in runs]):.0f}" for n in runs[0]) + " us", flush=True)
    s.times = None
    Buf.drop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("check", "time")); ap.add_argument("--layers", default="0,1,2,5,8,14"); ap.add_argument("--arch", default=H.SM[0])
    ap.add_argument("--p0", type=int, default=261746); ap.add_argument("--rows", default="1024,768,512"); ap.add_argument("--quiet", action="store_true")
    o = ap.parse_args()
    st, k, bad, total = W.Store(), Kernels(o.arch), 0, 0
    for l in map(int, o.layers.split(",")):
        t0 = time.time()
        if o.what == "time": timing(st, l, k, o.p0, [int(r) for r in o.rows.split(",")]); continue
        n, m, mem, fails = check(st, l, k, o.p0, not o.quiet)
        bad, total = bad + m - n, total + m
        print(f"layer {l}, positions {o.p0} .. {o.p0 + Layer.M - 1}, sm_{o.arch}: {n} of {m} checks pass, {mem:.0f} MiB, {time.time() - t0:.0f} s" + (", FAILED: " + "; ".join(fails) if fails else ""), flush=True)
    if total: print(f"{total - bad} of {total} checks pass")
    sys.exit(bad != 0)
