"""Index inputs, launches of index.cu by index_abi.h's geometry, and the selection's reference."""
import ctypes as C
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cuda as cu  # noqa: E402
from cuda import U64 as U  # noqa: E402

sys.path.insert(0, str(cu.ROOT / "tools/dsv41-hip/tri"))
import refs  # noqa: E402

POOL, K, I32 = 2097152, 512, C.c_int32
_t = cu.structs(cu.CARD / "index_abi.h")
Args, SelArgs = _t["tf_ds_card_index_args"], _t["tf_ds_card_index_select_args"]


class Buf(cu.Buf):
    def __init__(s, n, data=None, fill=None):
        super().__init__(n, data, fill)


class RefArgs(C.Structure):
    _fields_ = [(x, U) for x in "q k ks w vis base cblk out64 bound hip inexact".split()] + [(x, I32) for x in "rows n sides pad".split()]


def cdiv(a, b):
    return -(-a // b)


def bf16(x):
    return (np.asarray(x, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def okey(s):
    b = (np.asarray(s, np.float32) + np.float32(0)).view(np.int32)
    return np.where(b < 0, b ^ 0x7FFFFFFF, b)


class Kernels:
    def __init__(s, path=None):
        s.m = cu.Module(path or cu.nvcc(cu.CARD / "index.cu", "index.fatbin"))
        for n in "score_t4 score_t2 cand select wts".split():
            setattr(s, n, s.m.fn("tf_ds_card_index_" + n))
        s.iota = s.m.fn("tf_ds_card_iota_vis")

    def score_launch(s, a, sms=128, t4=None, gx=None):
        """The launch of a (Args): its geometry from rows, n, rb."""
        if a.cblk:
            return s.cand, (gx or 64, a.rows, 1), 128, [a]
        t4 = bool(t4)
        a.rb = min(a.rb, 8 if t4 else 4) or (1 if a.n <= 16384 else 2 if a.n <= 65536 else 4)   # rb 0: index_abi.h's
        g = gx or (min(sms, cdiv(a.n, 512)) if t4 else min(2 * sms, cdiv(a.n, 256)))
        return (s.score_t4, (g, cdiv(a.rows, a.rb), 1), 256, [a]) if t4 else (s.score_t2, (g, cdiv(a.rows, a.rb), 1), 128, [a])


class Data:
    """A pool of keys and up to 16 queries. kind: 'normal' rows, 'spread' (each 32-block its own 2^-6 .. 2^6), 'ties' (few distinct keys)."""

    def __init__(s, kind="normal", seed=1, npool=POOL, distinct=1 << 18):
        g = np.random.default_rng(seed)
        distinct = 97 if kind == "ties" else distinct
        spread = lambda n: np.repeat(np.exp2(g.uniform(-6, 6, (n, 4))), 32, 1) if kind == "spread" else np.exp(g.uniform(-1, 1, (n, 1)))
        mean = g.standard_normal(128) * 0.5
        codes, sc = np.empty((distinct, 64), np.uint8), np.empty((distinct, 4), np.uint8)
        for a in range(0, distinct, 1 << 15):
            n = min(distinct, a + (1 << 15)) - a
            _, c, e = refs.fp4_quant_rows((g.standard_normal((n, 128)) + mean) * spread(n), 32, False)
            codes[a:a + n], sc[a:a + n] = refs.fp4_pack(c), e
        ix = g.integers(0, distinct, npool)
        if kind != "ties":                                      # the rest of the pool: the same rows elsewhere at other scales
            rep = np.arange(npool) // distinct
            ix = (np.arange(npool) + rep * 12345) % distinct      # (no period: a wrapped offset reads other codes)
            sc = (sc[ix].astype(np.int64) + (rep[:, None] * np.array([1, 2, 3, 5]) % 3 - 1) * (rep[:, None] > 0)).astype(np.uint8)
            s.ks = Buf.of(sc)
        else:
            s.ks = Buf.of(sc[ix])
        s.k = Buf.of(codes[ix])
        d, _, _ = refs.fp4_quant_rows((g.standard_normal((16 * 32, 128)) + 0.3 * mean) * spread(16 * 32), 32, False)
        s.q = bf16(d).reshape(16, 32, 128)
        s.w = bf16(np.float32(g.standard_normal((16, 32)) * 0.4 / 64 + 0.01))
        s.err = Buf.of(np.zeros(4, np.int32))


class Round:
    """rows' buffers for n keys a row; ids and scores come back as numpy."""

    def __init__(s, data, rows, n, vis, base, pick=None):
        pick = list(range(rows)) if pick is None else pick
        s.d, s.rows, s.n, s.nt = data, rows, n, cdiv(n, 64)
        s.vis, s.base = np.asarray(vis, np.int64)[:rows], np.asarray(base, np.int64)[:rows]
        s.b = dict(q=Buf.of(data.q[pick]), w=Buf.of(data.w[pick]), vis=Buf.of(s.vis), base=Buf.of(s.base), out=Buf(rows * max(s.nt * 64, 16384) * 4),
                   tmax=Buf(rows * (s.nt + 3) * 4), bmax=Buf(rows * s.nt * 32), ids=Buf(rows * K * 8), pool=Buf(rows * 2048 * 4))

    def poison(s):
        for k in ("out", "tmax", "bmax", "ids"):
            s.b[k].fill(0x5A)

    def score_args(s, rb=0, bmax=True, cand=False):
        b = s.b
        return Args(b["q"].p, s.d.k.p, s.d.ks.p, b["w"].p, b["vis"].p, b["base"].p, b["out"].p, b["tmax"].p, b["bmax"].p if bmax else 0,
                    b["pool"].p if cand else 0, s.d.err.p, s.rows, s.n, rb, 0)

    def sel_args(s, pool=False, cand=False):
        b = s.b
        return SelArgs(b["out"].p, b["tmax"].p, b["bmax"].p, b["vis"].p, b["pool"].p if cand else 0, b["ids"].p, b["pool"].p if pool else 0, s.rows, s.n, K, 0)

    def select(s, k, pool=False, cand=False):
        cu.launch(k.select, (s.rows * (2 if pool else 1), 1, 1), 1024, [s.sel_args(pool, cand)])

    def got(s, cand=False):
        w = 16384 if cand else s.nt * 64
        return s.b["out"].down((s.rows, w), np.float32), s.b["ids"].down((s.rows, K), np.int64)


def top_ref(keys, cols, k):
    """The columns of the k largest keys (ties: the lower column), ascending, -1 after."""
    out = np.full(k, -1, np.int64)
    if len(keys) > k:
        kth = np.partition(keys, len(keys) - k)[len(keys) - k]
        up = cols[keys > kth]
        cols = np.concatenate([up, np.sort(cols[keys == kth])[:k - len(up)]])
    out[:len(cols)] = np.sort(cols)
    return out


def ids_ref(score, vis, n):
    m = min(int(vis), n)
    return top_ref(okey(score[:m]), np.arange(m), K)


def pool_ref(score, vis, n):
    m = min(int(vis), n)
    nb = cdiv(m, 8)
    s = np.full(nb * 8, okey(-np.inf), np.int64)
    s[:m] = okey(score[:m])
    b = s.reshape(nb, 8).max(1)
    b[(m - 1) // 8] = 0x7F800000
    ids = top_ref(b, np.arange(nb), 2048)
    return np.where((ids >= 0) & (b[np.maximum(ids, 0)] > okey(-np.inf)), ids, -1).astype(np.int32)
