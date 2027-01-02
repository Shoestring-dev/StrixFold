"""The head's selection on [R, 129280] logits: head_argmax against sampling.argmax's definition, argmax_rows and
argmax_half + head_merge; head_topk against sampling.topCandidates' set and order, its flag, and the host's merge of two
halves (round.zig mergeCandidates). Exact, ties and NaNs included; row invariance; repeats; broken builds."""
import ctypes as C
import subprocess
import sys

import numpy as np

import card as K
from card import Buf, ROWS, report

rng = np.random.default_rng(41)
N = 129280
u64, i64, u32, i32 = C.c_uint64, C.c_int64, C.c_uint32, C.c_int32


def head_argmax(lib, x, scr=None):
    R, n = x.shape
    b, o = Buf.of(x), Buf(R * 4, fill=0xff)
    scr = scr or Buf(R * 16, fill=0)
    lib.run("tf_ds_card_head_argmax", ((n + 4095) // 4096, R), 256, K.Argmax(logits=b.p, out=o.p, scratch=scr.p, ld=n, n=n, rows=R))
    return o.down(R, np.uint32)


def glue_argmax(lib, x):
    R, n = x.shape
    b, o = Buf.of(x), Buf(R * 4)
    lib.run("tf_ds_card_argmax_rows", R, 1024, u64(b.p), u64(n), i32(n), u64(o.p))
    return o.down(R, np.uint32)


def halves_argmax(lib, x):
    R, n = x.shape
    b, p, o = Buf.of(x), Buf(2 * R * 8), Buf(R * 4)
    for k in range(2):
        lib.run("tf_ds_card_argmax_half", R, 1024, u64(b.p + k * (n // 2) * 4), u64(n), i32(n // 2), i32(k == 0), u64(p.p + k * R * 8))
    lib.run("tf_ds_card_head_merge", (R + 31) // 32, 32, u64(p.p), u32(R), u32(2), u32(n // 2), u64(o.p))
    return o.down(R, np.uint32)


def ref_argmax(x):
    r = []
    for v in x:
        if v[0] != v[0]:
            r.append(0)
        else:
            w = np.where(np.isnan(v), -np.inf, v)
            m = w.max()
            r.append(int(np.flatnonzero((w == m) & ~np.isnan(v))[0]))
    return np.array(r, np.uint32)


def head_topk(lib, x, want=64, first=1, scr=None, name="tf_ds_card_head_topk"):
    R, n = x.shape
    tiles, stride = (n + 4095) // 4096, 8 + want * 8 + 8
    b, o = Buf.of(x), Buf(R * stride, fill=0xee)
    scr = scr or Buf(R * (16 + tiles * 64 * 8), fill=0)
    lib.run(name, (tiles, R), 1024, K.Topk(logits=b.p, out=o.p, scratch=scr.p, ld=n, stride=stride, n=n, rows=R, want=want, first=first))
    return o.down((R, stride), np.uint8)


def parse(raw, want):
    flag = raw[:, :8].copy().view(np.uint64)[:, 0]
    p = raw[:, 8:8 + want * 8].copy().view(np.uint32).reshape(len(raw), want, 2)
    return flag, p[:, :, 0].copy().view(np.float32), p[:, :, 1]


def ref_topk(v, want):
    ok = np.flatnonzero(~np.isnan(v))
    k = ok[np.lexsort((ok, -(v[ok].astype(np.float64) + 0.0)))][:want]
    ids = np.full(want, 0xffffffff, np.uint32)
    val = np.full(want, -np.inf, np.float32)
    ids[:len(k)], val[:len(k)] = k, v[k]
    return ids, val


def cases(n):
    f = np.float32
    c = {"normal": rng.standard_normal((4, n)) * 3, "a few values (ties)": np.round(rng.standard_normal((4, n)) * 2) / 2,
         "all equal": np.full((2, n), 1.25), "signed zeros": np.where(rng.random((2, n)) < .5, -0.0, 0.0),
         "all -inf": np.full((1, n), -np.inf), "infinities": np.where(rng.random((2, n)) < 1e-4, np.inf, rng.standard_normal((2, n))),
         "tiny": rng.standard_normal((2, n)) * 1e-42, "one bit apart": (np.full(n, 1065353216, np.int32) + rng.integers(0, 3, (2, n), np.int32)).view(f)}
    c = {k: np.asarray(v, f) for k, v in c.items()}
    few = -np.abs(rng.standard_normal((3, n))) - 0.1          # fewer positives than wanted: the select's first digit takes some,
    few[0, 1] = 4                                             # the next lower bin the rest
    few[1, rng.integers(0, n, 9)] = 3
    few[2, :7] = [4, 1e-3, 1e-9, 2, 1e5, 1e20, 5]
    c["few positives"] = np.asarray(few, f)
    x = np.asarray(rng.standard_normal((6, n)), f)
    x[0, 0] = np.nan
    x[1, min(20, n - 1)] = np.nan
    x[2, rng.integers(0, n, n // 3)] = np.nan
    x[3] = np.nan
    x[3, n // 2:n // 2 + 5] = [1, 3, 3, -np.inf, 2][:len(x[3, n // 2:n // 2 + 5])]
    x[4] = np.nan
    x[5, n - 1] = 100
    c["NaNs"] = x
    return c


def main(lib):
    for n in (N, 64640, 4098, 130):
        bad = {k: 0 for k in ("head_argmax", "argmax_rows", "half + merge")}
        t = dict(ids=0, values=0, flag=0, merge=0)
        rows = 0
        for name, x in cases(n).items():
            rows += len(x)
            ref = ref_argmax(x)
            bad["head_argmax"] += int((head_argmax(lib, x) != ref).sum())
            bad["argmax_rows"] += int((glue_argmax(lib, x) != ref).sum())
            bad["half + merge"] += int((halves_argmax(lib, x) != ref).sum())
            for want in (1, 20, 64):
                raw = head_topk(lib, x, want)
                flag, val, ids = parse(raw, want)
                halves = [parse(head_topk(lib, x[:, k * (n // 2):(k + 1) * (n // 2)], want, first=k == 0), want) for k in range(2)]
                for r in range(len(x)):
                    i, v = ref_topk(x[r], want)
                    t["ids"] += not np.array_equal(ids[r], i)
                    t["values"] += not np.array_equal(val[r].view(np.uint32), v.view(np.uint32))
                    t["flag"] += bool(flag[r]) != bool(np.isnan(x[r, :want]).any())
                    # what the host makes of two ranks' lists today
                    if n % 2 == 0 and want <= n // 2:
                        hi = np.concatenate([halves[k][2][r].astype(np.int64) + k * (n // 2) for k in range(2)])
                        hv = np.concatenate([halves[k][1][r] for k in range(2)]).astype(np.float64)
                        used = np.concatenate([halves[k][2][r] for k in range(2)]) != 0xffffffff
                        hi, hv = hi[used], hv[used]
                        q = np.lexsort((hi, -hv))[:want]
                        t["merge"] += not np.array_equal(hi[q], i[i != 0xffffffff]) or bool(halves[0][0][r]) != bool(flag[r])
        report(not any(bad.values()), f"argmax, n {n}, {rows} rows", **bad)
        report(not any(t.values()), f"head_topk, n {n}, {rows} rows x want 1, 20, 64 (best first; = the merge of two halves)", **t)
    x = np.asarray(np.round(rng.standard_normal((16, N)) * 64) / 64, np.float32)
    a, k = head_argmax(lib, x), head_topk(lib, x)
    d = 0
    for rows in ROWS:
        for at in {0, 16 - rows}:
            y = x[at:at + rows]
            d += int((head_argmax(lib, y) != a[at:at + rows]).sum()) + int((head_topk(lib, y) != k[at:at + rows]).sum())
    report(d == 0, f"row invariance, rows {ROWS}", differing=d)
    sa, sk = Buf(16 * 16, fill=0), Buf(16 * (16 + 32 * 512), fill=0)
    d = sum(int((head_argmax(lib, x, sa) != a).sum()) + int((head_topk(lib, x, scr=sk) != k).sum()) for _ in range(20))
    report(d == 0 and not sa.down(64, np.uint32).any(), "20 repeats on one scratch, argmax's zero after", differing=d)


def head_finite(lib, x, n, out=None):
    """The kernel's word for the rows x [R, ld], of which the first n columns are logits."""
    b, out = Buf.of(x), out or Buf(4, fill=0)
    lib.run("tf_ds_card_head_finite", ((n + 4095) // 4096, len(x)), 256, K.Finite(logits=b.p, out=out.p, ld=x.shape[1], n=n, rows=len(x)))
    return int(out.down(1, np.uint32)[0])


def finite(lib):
    """head_finite: 0 for finite logits, else 2^31 - (row * 2^17 + column) of the first NaN or infinity in row order."""
    word = lambda r, c: 2 ** 31 - (r * 2 ** 17 + c)
    odd = [np.array(v, np.uint32).view(np.float32) for v in (0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000, 0x7f800001)]   # both infinities, three NaNs
    wrong, n_cases = [], 0
    for n, ld in ((N, N), (N, N + 64), (131072, 131072), (4096, 4100), (4097, 4097), (1, 4)):
        for R in (1, 3, 16):
            x = np.asarray(rng.standard_normal((R, ld)) * 20, np.float32)
            x[rng.integers(0, R, 40), rng.integers(0, n, 40)] = np.resize(np.array([3.4028235e38, -3.4028235e38, 1e-45, 0.0], np.float32), 40)
            x[:, n:] = np.nan                                     # past the logits: not the kernel's to read
            places = [[], [(0, 0)], [(R - 1, n - 1)], [(R - 1, 0), (0, n - 1)], [(R // 2, n // 2), (R - 1, n // 3)],
                      [(int(r), int(c)) for r, c in zip(rng.integers(0, R, 50), rng.integers(0, n, 50))]]
            for i, at in enumerate(places):
                y = x.copy()
                for j, (r, c) in enumerate(at):
                    y[r, c] = odd[(i + j) % len(odd)]
                got, want = head_finite(lib, y, n), word(*min(at)) if at else 0
                n_cases += 1
                if got != want:
                    wrong.append((n, R, i, got, want))
            for v in odd:
                y = x.copy()
                y[R - 1, n // 2] = v
                n_cases += 1
                if head_finite(lib, y, n) != word(R - 1, n // 2):
                    wrong.append((n, R, hex(int(v.view(np.uint32)))))
    keep = Buf(4, fill=0)
    x = np.zeros((2, N), np.float32)
    x[1, 7] = np.nan
    seen = [head_finite(lib, x, N, keep), head_finite(lib, np.zeros((2, N), np.float32), N, keep)]
    x[0, 9] = np.inf
    seen.append(head_finite(lib, x, N, keep))
    report(not wrong and seen == [word(1, 7), word(1, 7), word(0, 9)], "head_finite: the first NaN or infinity, 0 for none, kept over launches", cases=n_cases, wrong=wrong[:4])


def late_want(name):
    """Logits [4, -1, -1], want 2: the first digit takes one key, a lower bin the other."""
    _, val, ids = parse(head_topk(K.Lib(name), np.array([[4, -1, -1]], np.float32), 2), 2)
    report(list(ids[0]) == [0, 1], f"[4, -1, -1], want 2, {name}", ids=[int(i) for i in ids[0]], values=[float(v) for v in val[0]])


if __name__ == "__main__":
    if sys.argv[1:] == ["want"]:
        late_want("broken_want")
        sys.exit(0)
    late_want("broken_turns")
    main(K.Lib())
    finite(K.Lib())
    main(K.Lib("broken_turns"))
    print("-- (above again: the select's lanes in two turns, which must change nothing)")
    print("-- broken builds: each must fail")
    n = len(K.FAILS)
    main(K.Lib("broken_headtie"))
    m = len(K.FAILS)
    main(K.Lib("broken_topk"))
    t = len(K.FAILS)
    finite(K.Lib("broken_finite"))
    # may fault (it selects too much or too little), which ends a process's context: one of its own
    want = subprocess.run([sys.executable, __file__, "want"], capture_output=True, text=True).stdout
    print(want, end="")
    caught = m > n and t > m and len(K.FAILS) > t and "[FAIL]" in want
    del K.FAILS[n:]
    report(caught, "the four broken builds were caught")
    K.finish()
