"""index.cu against fp64 scores, gfx1151's arithmetic (ref.cu) and numpy's selection. t_index.py [scores|rows|select|far|tiny|iota|sets|wts|all] [index fatbin] [ref.cu's fatbin]
wts needs TF_CARD_WEIGHTS (../extract.py)."""
import contextlib
import io
import sys
import time
from pathlib import Path

import numpy as np

from common import *

bad = 0
STAT = []


def check(ok, what):
    global bad
    if not ok:
        bad += 1
        print("FAIL", what, flush=True)
    return ok


def ref_scores(r, cand=False, sides=0x55):
    n = 16384 if cand else r.n
    o, m, h, x = Buf(r.rows * n * 8), Buf(r.rows * n * 8), Buf(r.rows * n * 8), Buf.of(np.zeros(4, np.uint32))
    b = r.b
    cu.launch(REF, (cdiv(n, 256), r.rows, 1), 256, [RefArgs(b["q"].p, r.d.k.p, r.d.ks.p, b["w"].p, b["vis"].p, b["base"].p, b["pool"].p if cand else 0,
                                                            o.p, m.p, h.p, x.p, r.rows, n, sides, 0)])
    return o.down((r.rows, n), np.float64), m.down((r.rows, n), np.float64), h.down((r.rows, n, 2), np.float32), int(x.down(1, np.uint32)[0])


def grade(r, what, cand=False):
    """The scores against fp64 and gfx1151, the ids (and pool) against numpy's from the same scores, ids against gfx1151's."""
    s, ids = r.got(cand)
    e, bnd, h, inexact = ref_scores(r, cand)
    slots = e.shape[1]
    live = np.isfinite(e)
    worst = worst_h = over = over_h = same = keys = diff_ids = diff_sides = 0
    pool = r.b["pool"].down((r.rows, 2048), np.int32) if cand else None
    for i in range(r.rows):
        m = live[i]
        keys += m.sum()
        got, ref = s[i, :slots][m], e[i][m]
        if not check(np.isfinite(got).all(), what + f" row {i}: {(~np.isfinite(got)).sum()} scores of visible keys are not finite"):
            continue
        top = (np.abs(ref).max() if m.any() else 0) or 1.0
        if m.any():
            eo, eh, b = np.abs(got - ref), np.abs(h[i, m, 0] - ref), np.maximum(bnd[i][m], 1e-300)
            worst, worst_h, over, over_h = max(worst, eo.max() / top), max(worst_h, eh.max() / top), max(over, (eo / b).max()), max(over_h, (eh / b).max())
        same += (got.view(np.uint32) == h[i, m, 0].view(np.uint32)).sum()
        if cand:
            cols = np.where(pool[i] < 0, 1 << 40, pool[i].astype(np.int64))[np.arange(slots) // 8] * 8 + np.arange(slots) % 8
            check(np.isneginf(s[i][~m]).all(), what + f" row {i}: a slot without a key is not -inf")
            want, wh = top_ref(okey(got), cols[m], K), [top_ref(okey(h[i, m, v]), cols[m], K) for v in (0, 1)]
        else:
            lim = int(min(r.vis[i], r.n))
            end = min(cdiv(lim, 64) * 64, slots)
            check(np.isneginf(s[i, lim:end]).all(), what + f" row {i}: masked slots")
            check((s[i, cdiv(lim, 64) * 64:].view(np.uint32) == 0x5A5A5A5A).all(), what + f" row {i}: wrote past its tiles")
            want, wh = ids_ref(s[i], r.vis[i], r.n), [ids_ref(h[i, :, v], r.vis[i], r.n) for v in (0, 1)]
        check((ids[i] == want).all(), what + f" row {i}: {(ids[i] != want).sum()} ids differ from the same scores' top-k")
        diff_ids += len(set(wh[0]) ^ set(ids[i])) // 2
        diff_sides += len(set(wh[0]) ^ set(wh[1])) // 2
    check(over <= 1, what + f": error {over} of the bound")
    STAT.append((what, keys, same, diff_ids, r.rows * K, worst, worst_h, over, over_h, diff_sides))
    print(f"{what}: {keys} keys; error / row's largest score {worst:.1e} (gfx1151 {worst_h:.1e}), / the HIP test's bound {over:.4f} ({over_h:.4f}); bits equal to gfx1151 {same / max(keys, 1):.6f}; "
          f"its inexact dots {inexact}; ids not in gfx1151's set {diff_ids} of {r.rows * K} (its two fma sides among themselves {diff_sides})", flush=True)
    return s, ids


def full(k, r, what, rb=0, pool=False, t4=None, sms=128):
    r.poison()
    f, g, blk, a = k.score_launch(r.score_args(rb, bmax=pool), t4=t4, sms=sms)
    cu.launch(f, g, blk, a)
    r.select(k, pool=pool)
    s, ids = grade(r, what)
    tm = r.b["tmax"].down((r.rows, (r.nt + 3) & ~3), np.int32)
    for i in range(r.rows):
        last = cdiv(int(min(r.vis[i], r.n)), 64)
        check((tm[i, last:(last + 3) & ~3] == -(1 << 31)).all(), what + f" row {i}: tmax after its last tile")
    if pool:
        p = r.b["pool"].down((r.rows, 2048), np.int32)
        for i in range(r.rows):
            check((p[i] == pool_ref(s[i], r.vis[i], r.n)).all(), what + f" row {i}: pool")
        f, g, blk, a = k.score_launch(r.score_args(1, cand=True))
        r.b["out"].fill(0x5A)
        cu.launch(f, g, blk, a)
        r.select(k, cand=True)
        grade(r, what + " cand", cand=True)
    return s, ids


def three(rows, vis, n, gap=7):
    """Rows of three streams at different positions and pool places: each row one more visible key than its stream's last."""
    st = [i * 3 // rows for i in range(rows)]
    vis = [max(1, v) for v in (vis, vis * 2 // 3, vis // 5)]
    return [min(n, vis[s] + i) for i, s in enumerate(st)], [[0, 700000 + gap, POOL - n][s] for s in st]


def scores(k):
    for kind, seed in (("normal", 1), ("spread", 2), ("ties", 3)):
        d = Data(kind, seed)
        for n, vis in ((512, 300), (1024, 1000), (4096, 4001), (8192, 5000), (16384, 16384), (65536, 38007), (131072, 76011), (524288, 278003)):
            for rows in ((1, 4) if kind != "normal" else (1, 3, 8)):
                v, b = three(rows, vis, n) if rows == 3 else ([min(n, vis + i) for i in range(rows)], [12345] * rows)
                full(k, Round(d, rows, n, v, b), f"{kind} n={n} vis={vis} rows={rows}", pool=n > 16384)
        check(d.err.down(1, np.int32)[0] == 0, "err set by fp4 queries")
    d.q[1, 3, 17] = bf16(0.3)
    full_err = Round(d, 2, 4096, [4000, 4000], [0, 0])
    f, g, blk, a = k.score_launch(full_err.score_args())
    cu.launch(f, g, blk, a)
    check(d.err.down(1, np.int32)[0] == 1, "err not set by a query that is no fp4")


def far(k):
    d = Data("normal", 5)
    n = 1048527
    for rows, vis, base in ((1, [n], [POOL - n]), (4, [n, n - 1, 900001, 65], [POOL - n, POOL - n + 1, POOL - 900001, POOL - 65])):
        full(k, Round(d, rows, n, vis, base), f"far end n={n} rows={rows}", pool=True)


def rows_(k):
    """A row's bits whatever the other rows, rb, keys a thread and grid; 20 repeats."""
    d = Data("normal", 7)
    for n, vis in ((4096, 3900), (16384, 15001), (131072, 76011)):
        v, b = three(16, vis, n)
        pool = n > 16384

        def run(pick, rb=0, t4=None, gx=None):
            r = Round(d, len(pick), n, np.array(v)[pick], np.array(b)[pick], pick)
            r.poison()
            f, g, blk, a = k.score_launch(r.score_args(rb), t4=t4, gx=gx)
            cu.launch(f, g, blk, a)
            r.select(k, pool=pool)
            out = [*r.got(), r.b["pool"].down((r.rows, 2048), np.int32) if pool else np.zeros((r.rows, 1))]
            if pool:
                f, g, blk, a = k.score_launch(r.score_args(1, cand=True))
                cu.launch(f, g, blk, a)
                r.select(k, cand=True)
                out += r.got(True)
            return out

        def same(x, pick, y):
            return all(p[pick].tobytes() == q.tobytes() for p, q in zip(x, y))   # raw bits: a NaN differs from a zero

        ref = run(list(range(16)))
        runs = 0
        for m in (1, 2, 3, 4, 6, 8, 16):
            for pick in (list(range(m)), list(range(16 - m, 16)), list(np.random.default_rng(m).permutation(16)[:m])):
                check(same(ref, pick, run(pick)), f"n={n} rows {pick}: bits depend on the rows")
                runs += 1
        for kw in (dict(rb=1), dict(rb=3), dict(t4=True), dict(t4=False), dict(gx=1), dict(gx=5), dict(gx=68)):
            check(same(ref, slice(None), run(list(range(16)), **kw)), f"n={n} {kw}: bits depend on the geometry")
        for _ in range(20):
            check(same(ref, slice(None), run(list(range(16)))), f"n={n}: a repeat differs")
        print(f"rows n={n}: {runs} row choices, 7 geometries, 20 repeats", flush=True)


def select(k):
    """The selection alone on made scores: few values, all equal, infinities, zeros of both signs, few visible keys, 2 M keys."""
    g = np.random.default_rng(11)
    d = Data("ties", 1, npool=1024)
    ninf = -np.inf
    made = {
        "normal": lambda n: g.standard_normal(n), "equal": lambda n: np.full(n, 0.25), "few": lambda n: g.integers(-3, 4, n) * 0.5,
        "zeros": lambda n: np.where(g.random(n) < 0.5, -0.0, 0.0), "rare": lambda n: np.where(g.random(n) < 300 / n, g.random(n), 0.0),
        "neg": lambda n: -np.exp(g.uniform(-40, 40, n)), "inf": lambda n: np.where(g.random(n) < 0.5, ninf, g.integers(0, 3, n)),
        "up": lambda n: np.arange(n), "down": lambda n: -np.arange(n), "clump": lambda n: np.where(np.arange(n) < 700, 5.0, g.random(n)),
    }
    done = 0
    for n in (64, 512, 513, 4096, 16384, 32768, 32769, 32832, 131072, 131073, 300000, 1048527, 2097152):
        for name, f in made.items():
            rows, nt = 3, cdiv(n, 64)
            vis = [n, max(1, n - 1 - int(g.integers(0, n))), min(n, int(g.integers(1, 700)))]
            r = Round(d, rows, n, vis, [0] * rows)
            s = np.full((rows, nt * 64), 7e7, np.float32)                 # past the visible keys: larger than any score
            t, b = np.full((rows, (nt + 3) & ~3), 0x7FFFFFFF, np.int32), np.full((rows, nt * 8), 0x7FFFFFFF, np.int32)
            for i in range(rows):
                m = vis[i]
                s[i, :m] = f(m)
                o = np.full(nt * 64, -(1 << 31), np.int32)
                o[:m] = okey(s[i, :m])
                b[i, :cdiv(m, 8)] = o.reshape(-1, 8).max(1)[:cdiv(m, 8)]
                t[i, :cdiv(m, 64)] = o.reshape(-1, 64).max(1)[:cdiv(m, 64)]
            for x, y in (("out", s), ("tmax", t), ("bmax", b)):
                r.b[x].up(y)
            r.b["ids"].fill(0x5A)
            r.select(k, pool=True)
            ids, p = r.b["ids"].down((rows, K), np.int64), r.b["pool"].down((rows, 2048), np.int32)
            for i in range(rows):
                check((ids[i] == ids_ref(s[i], vis[i], n)).all(), f"select {name} n={n} vis={vis[i]}: ids")
                check((p[i] == pool_ref(s[i], vis[i], n)).all(), f"select {name} n={n} vis={vis[i]}: pool")
                done += 2
    print(f"select: {done} made rows", flush=True)


def tiny(k):
    """Queries at every scale fp4_qd can give from its least, 2^-126, against keys scaled back up, one block or all four; then a block
    past the range, which must set err."""
    g = np.random.default_rng(21)
    d = Data("normal", 9, npool=4096, distinct=4096)
    codes = d.k.down((4096, 64), np.uint8)
    for lift in (True, False):
        for e in (*range(-131, -112), -60, 0, 60, 100):
            up = np.exp2(e) * (1 if lift else np.where(np.arange(128) < 32, 1, 0))            # False: the other blocks are zeros
            q, _, _ = refs.fp4_quant_rows(g.standard_normal((64, 128)) * up, 32, False)
            d.q[:2] = bf16(q).reshape(2, 32, 128)
            d.w[:2] = bf16(np.float32(g.standard_normal((2, 32))))
            d.k.up(codes)
            d.ks.up(np.clip(127 - e + g.integers(-2, 3, (4096, 4)), 1, 250).astype(np.uint8))
            r = Round(d, 2, 4096, [4000, 4096], [0, 0])
            with contextlib.redirect_stdout(io.StringIO()):
                s, _ = full(k, r, f"tiny 2^{e} lift={lift}")
            live = (d.q[0] & 0x7FFF).any()                             # fp4_qd rounds what is below 2^-128 to zeros
            check((s[0, :4000] != 0).mean() > 0.99 if live else not s[0, :4000].any(), f"tiny 2^{e} lift={lift}: scores are {'' if live else 'not '}zero")
    # the far ends of both scales: 2^-119 against 2^120 at weight 1 is 2
    d.q[0], d.w[0] = 0, 0
    d.q[0, 0, 0], d.w[0, 0] = bf16(2.0 ** -119), bf16(1.0)
    one = np.zeros((4096, 64), np.uint8)
    one[:, 0] = 2
    d.k.up(one)
    d.ks.up(np.full((4096, 4), 247, np.uint8))
    r = Round(d, 1, 512, [300], [0])
    with contextlib.redirect_stdout(io.StringIO()):
        s, _ = full(k, r, "2^-119 by 2^120")
    check((s[0, :300] == 2).all(), f"2^-119 by 2^120 is {s[0, 0]}, not 2")
    check(d.err.down(1, np.int32)[0] == 0, "err set by an fp4_qd scale")
    for big, want in ((2.0 ** 108, 0), (2.0 ** 109, 1)):
        d.q[0, 0, 0] = bf16(big)
        f, gr, blk, a = k.score_launch(Round(d, 1, 512, [300], [0]).score_args())
        cu.launch(f, gr, blk, a)
        check(d.err.down(1, np.int32)[0] == want, f"err at 2^{np.log2(big):.0f} is not {want}")
    print("tiny: 46 query scales from 2^-131, 2^-119 by 2^120, the range's top", flush=True)


def iota(k):
    """iota_vis: out[r, j] = j below vis[r], else -1, for every row length the launcher uses it for, whatever the grid."""
    g, done = np.random.default_rng(23), 0
    for nb in (1, 31, 64, 255, 256, 257, 500, 512):
        for rows in (1, 2, 3, 8, 16):
            vis = np.concatenate([[nb, 0, 1, nb - 1, nb + 9, 2097152, -3], g.integers(0, nb + 1, 16)]).astype(np.int64)
            vis = vis[g.permutation(len(vis))[:rows]]
            want = np.where(np.arange(nb) < vis[:, None], np.arange(nb), -1)
            for gx in {cdiv(nb, 256), 1, 3}:
                o = Buf((rows + 1) * nb * 8)
                o.fill(0x5A)
                v = Buf.of(vis)
                cu.launch(k.iota, (gx, rows, 1), 256, [v.p, o.p, C.c_int(nb)])
                got = o.down((rows + 1, nb), np.int64)
                check(np.array_equal(got[:rows], want), f"iota nb={nb} rows={rows} grid {gx}: {(got[:rows] != want).sum()} ids")
                check((got[rows] == 0x5A5A5A5A5A5A5A5A).all(), f"iota nb={nb} rows={rows} grid {gx}: wrote past its rows")
                done += 1
    print(f"iota: {done} launches", flush=True)


def sets(k, seeds=12):
    """How often a selection's ids differ from gfx1151's: many queries over 131,072 keys, full scans and the pool's."""
    for kind in ("normal", "spread"):
        at = len(STAT)
        for seed in range(100, 100 + seeds):
            r = Round(Data(kind, seed, npool=1 << 18), 16, 131072, [131072 - 5 * i for i in range(16)], [7919 * i for i in range(16)])
            with contextlib.redirect_stdout(io.StringIO()):
                full(k, r, f"sets {kind}", pool=True)
        x = STAT[at:]
        rows, n, d, side = sum(s[4] for s in x) // K, sum(s[4] for s in x), sum(s[3] for s in x), sum(s[9] for s in x)
        print(f"sets {kind}: {rows} row selections: {d} of {n} ids are not in gfx1151's set; its two fma sides differ in {side}; "
              f"score bits equal {sum(s[2] for s in x) / sum(s[1] for s in x):.4f}; worst error / bound {max(s[7] for s in x):.4f} (gfx1151 {max(s[8] for s in x):.4f})", flush=True)


def wts(k):
    """index_wts with layers 2 and 20's real projection (fp16) against fp64: bf16 values and their distance."""
    w = cu.Weights()
    g = np.random.default_rng(3)
    x = bf16(np.float32(g.standard_normal((16, 5120)) * np.exp(g.uniform(-3, 3, 5120))))
    xf = (x.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    for li in (2, 20):
        p = w(f"layers.{li}.attn.indexer.weights_proj.weight|torch.float32").astype(np.float16)
        exact = xf @ p.astype(np.float64).T
        bound = 30 * 2.0 ** -24 * (np.abs(xf) @ np.abs(p.astype(np.float64)).T)
        full_ = None
        for rows in (16, 1, 2, 3, 4, 6, 8):
            xb, pb, o = Buf.of(x[16 - rows:]), Buf.of(p), Buf(rows * 64)
            cu.launch(k.wts, (rows, 4, 1), 256, [U(xb.p), C.c_int64(5120), U(pb.p), U(o.p), C.c_float(2.0 ** -6)])
            got = o.down((rows, 32), np.uint16)
            full_ = got if full_ is None else full_
            check((got == full_[16 - rows:]).all(), f"wts rows={rows}: bits depend on the rows")
        v = (full_.astype(np.uint32) << 16).view(np.float32).astype(np.float64) * 64
        ulp = np.exp2(np.floor(np.log2(np.abs(exact))) - 7)
        check((np.abs(v - exact) <= bound + ulp / 2 * 1.0001).all(), f"wts layer {li}: error")
        print(f"wts layer {li}: {(refs.bf16(exact) == v).mean():.4f} of the values are the rounded fp64 ones, worst {np.abs((v - exact) / ulp).max():.3f} ulp", flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    KS = Kernels(sys.argv[2] if len(sys.argv) > 2 else None)
    RM = cu.Module(sys.argv[3] if len(sys.argv) > 3 else cu.nvcc(Path(__file__).with_name("ref.cu"), "ref.fatbin"))
    REF = RM.fn("ref_scores")
    for name, f in dict(scores=scores, far=far, rows=rows_, select=select, tiny=tiny, iota=iota, sets=sets, wts=wts).items():
        if what in (name, "all"):
            t = time.time()
            f(KS)
            print(f"-- {name}: {time.time() - t:.0f} s")
    print("FAILED" if bad else "PASSED", bad)
    sys.exit(bad > 0)
