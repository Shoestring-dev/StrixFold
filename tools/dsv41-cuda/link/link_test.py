"""The card's link kernels alone (link.cu): poll, publish and the state's copies on a slab the host plays with.
usage: link_test.py [--arch 86]     bytes, bounds, order, epochs over the wrap, waits that end, faults; the builds broken on purpose; then, on the
CPU alone, the refusals of the *_ok checks. --broken NAME: one of those builds, which has to end as FAILED
Needs no weights. The waits that expire are timed: TF_CARD_LOCK, if set, is taken for them."""
import argparse, ctypes as C, re, subprocess, sys, tempfile, threading, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cuda as H  # noqa: E402
from cuda import CARD, SLAB  # noqa: E402

D, U32, U64 = 5120, C.c_uint32, C.c_uint64
bad = 0


def say(ok, what):
    global bad
    bad += not ok
    print(("ok    " if ok else "FAILED"), what, flush=True)


def defines():
    t = re.sub(r"//[^\n]*", "", SLAB.read_text())
    return {k: int(v, 0) for k, v in re.findall(r"#define TF_DS_CARD_(\w+)\s+(0x[0-9A-Fa-f]+|\d+)u?\s*$", t, re.M)}


K = defines()
SHIM = """#include "link.h"
#define F(ret, name, sig, call) void s_##name sig { *o = tf_ds_card_##name call; }
F(int, poll_sum, (tf_ds_card_poll_args* o, uint64_t s, uint64_t t, uint64_t w, uint32_t e, uint32_t g, uint32_t l, uint32_t R, uint64_t d), (s, t, w, e, g, l, R, d))
F(int, poll_engram, (tf_ds_card_poll_args* o, uint64_t s, uint64_t t, uint64_t w, uint32_t e, uint32_t g, uint32_t l, uint32_t j, uint32_t a, uint32_t R, uint64_t d), (s, t, w, e, g, l, j, a, R, d))
F(int, publish_x, (tf_ds_card_publish_args* o, uint64_t s, uint64_t t, uint32_t e, uint32_t g, uint32_t l, uint32_t R, uint64_t x, uint64_t p, uint64_t w), (s, t, e, g, l, R, x, p, w))
F(int, publish_taps, (tf_ds_card_publish_args* o, uint64_t s, uint64_t t, uint32_t e, uint32_t g, uint32_t a, uint32_t R, uint64_t x), (s, t, e, g, a, R, x))
F(int, publish_head, (tf_ds_card_publish_args* o, uint64_t s, uint64_t t, uint32_t e, uint32_t g, uint32_t a, uint32_t R, uint32_t h, uint64_t x), (s, t, e, g, a, R, h, x))
F(int, spans_image, (tf_ds_card_spans_args* o, uint64_t s, uint32_t b, int c, uint32_t slot, const uint64_t* r, const uint64_t* w), (s, b, c, slot, r, w))
F(int, spans_pool, (tf_ds_card_spans_args* o, uint64_t s, uint32_t b, int c, uint64_t base, uint64_t f, uint64_t t, const uint64_t* p), (s, b, c, base, f, t, p))
int ok_poll(const tf_ds_card_poll_args* a) { return tf_ds_card_poll_ok(a); }
int ok_publish(const tf_ds_card_publish_args* a) { return tf_ds_card_publish_ok(a); }
int ok_spans(const tf_ds_card_spans_args* a) { return tf_ds_card_spans_ok(a); }
int grid_publish(const tf_ds_card_publish_args* a) { return tf_ds_card_publish_grid(a); }
int grid_spans(const tf_ds_card_spans_args* a) { return tf_ds_card_spans_grid(a); }
"""


BROKEN = {"noflag": ("*gp<volatile uint32_t>(a.slab + a.flag) = a.epoch;", ""),     # published, and nobody told: the deadline ends the wait for it
          "nostore": ("copy_part<uint4>(a.slab + q.dst, q.src, q.bytes);", "copy_part<uint4>(a.slab + q.dst, q.src, q.bytes - 16);")}
FLAG_S = 10                                                    # the longest a flag may take; a launch needs milliseconds


class Link:
    def __init__(s, arch, broken=None):
        s.tmp = tempfile.TemporaryDirectory()
        t = Path(s.tmp.name)
        (t / "s.c").write_text(SHIM)
        subprocess.run(["gcc", "-O1", "-shared", "-fPIC", f"-I{CARD}", str(t / "s.c"), "-o", str(t / "s.so")], check=True)
        subprocess.run(["nvcc", "-O3", "--fmad=false", "--ftz=false", "-std=c++20", "-cubin", f"-arch=sm_{arch}", str((H.variant("link-" + broken, [BROKEN[broken]]) if broken else CARD) / "link.cu"), "-o", str(t / "l.cubin")], check=True)
        s.so, s.T, s.m = C.CDLL(str(t / "s.so")), H.structs(SLAB, CARD / "link.h"), H.Module(t / "l.cubin")
        s.host = H.Host(K["SLAB_BYTES"] + 4096)               # page-aligned inside
        s.off = -s.host.p % 4096
        s.p, s.a = s.host.p + s.off, s.host.a[s.off:s.off + K["SLAB_BYTES"]]
        s.state = H.Buf(64)
        s.reset()

    def reset(s):
        s.a[:K["X_OFF"]] = 0
        s.state.fill(0)

    def make(s, kind, name, *v, **kw):
        a = s.T[f"tf_ds_card_{kind}_args"]()
        getattr(s.so, "s_" + name)(C.byref(a), *v)
        for k, x in kw.items():
            setattr(a, k, x)
        return a

    def ok(s, kind, a):
        return getattr(s.so, "ok_" + kind)(C.byref(a))

    def go(s, kind, a):
        assert s.ok(kind, a), kind
        g = 1 if kind == "poll" else getattr(s.so, "grid_" + kind)(C.byref(a))
        if g:
            H.launch(s.m.fn("tf_ds_card_" + kind), (g,), 256, [a], name=kind)

    def word(s, off):
        return s.a[off:off + 4].view(np.uint32)

    def flag(s, kind, g=0, i=0):
        return s.word(K[kind] + g * 4096 + i * 64)

    def fault(s, by=3):
        return [int(x) for x in s.a[K["FAULT_OFF"] + 64 * (by - 1):][:8].view(np.uint32)]


def u64(*v):
    return [U64(int(x)) for x in v]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", type=int, default=H.SM[-1])
    p.add_argument("--broken", choices=BROKEN)
    opt = p.parse_args()
    L = Link(opt.arch, opt.broken)
    rng = np.random.default_rng(3)
    S, ST, W = U64(L.p), U64(L.state.p), U64(2_000_000_000)
    dev = H.Buf(16 * 129280 * 4)
    noise = rng.integers(0, 256, dev.n, np.uint8)
    data = slice(K["X_OFF"], None)

    # publish: exactly its bytes, then its flag; everything else untouched
    good = True
    for e, (g, l, R) in enumerate([(0, 0, 1), (1, 39, 8), (0, 7, 3), (1, 5, 5)], 10):
        L.a[data] = 0x5a
        x, pk, wt = H.of(noise[:R * 10240]), H.of(noise[-R * 24:]), H.of(noise[5000:5000 + R * 24])
        L.go("publish", L.make("publish", "publish_x", S, ST, U32(e), U32(g), U32(l), U32(R), *u64(x.p, pk.p, wt.p)))
        H.sync()
        want = np.full(L.a.size, 0x5a, np.uint8)
        for off, v in ((K["X_OFF"], noise[:R * 10240]), (K["PICK_OFF"], noise[-R * 24:]), (K["WTS_OFF"], noise[5000:5000 + R * 24])):
            want[off + g * K["X_STEP"]:][:v.size] = v
        good &= np.array_equal(L.a[data], want[data]) and L.flag("PUB_OFF", g, l)[0] == e and np.count_nonzero(L.a[:K["X_OFF"]].view(np.uint32)) == 1
        L.reset()
        for b in (x, pk, wt):
            b.free()
    say(good, "publish x, picks, weights: the slab holds exactly these bytes and one flag, 1 to 8 rows")
    dev.up(noise)
    good = True
    for name, off, row, extra, R, start in (("taps", "TAPS_OFF", 30720, (), 8, 8), ("taps", "TAPS_OFF", 30720, (), 1, 0), ("head", "LOGITS_OFF", 517120, (0,), 8, 8),
                                            ("head", "LOGITS_OFF", 517120, (0,), 7, 0), ("head", "TOK_OFF", 4, (1,), 5, 5), ("head", "CAND_OFF", 528, (3,), 8, 8)):
        for rep in range(20):
            L.a[data] = 0x5a
            a = L.make("publish", "publish_" + name, S, ST, U32(7 + rep), U32(rep & 1), U32(start), U32(R), *map(U32, extra), U64(dev.p))
            f = L.flag("TAPSF_OFF" if name == "taps" else "HEADF_OFF", rep & 1)
            L.go("publish", a)
            end = time.monotonic() + (1 if opt.broken else FLAG_S)
            while f[0] != 7 + rep and time.monotonic() < end:        # what is there when the flag is up, not after the kernel's end
                pass
            if f[0] != 7 + rep:
                say(False, f"publish {name}: its flag is not up in time")
                return True
            v = L.a[K[off] + start * row:][:R * row].copy()
            H.sync()
            want = np.full(L.a.size, 0x5a, np.uint8)
            want[K[off] + start * row:][:R * row] = noise[:R * row]
            good &= np.array_equal(v, noise[:R * row]) and np.array_equal(L.a[data], want[data])
        good &= not L.state.down((16,), np.uint32).any()
        L.reset()
    say(good, "publish taps, logits (up to 32 blocks), tokens, candidates: whole when the flag is up, 20 times each; the counters are 0 at rest")

    # poll: the host raises the flag late, over the epoch's wrap too
    good = True
    for e, before in ((1, 0), (2**31, 2**31 - 1), (2**32 - 1, 2**32 - 2), (0, 2**32 - 1), (1, 0), (3, 2**32 - 5)):
        for g, l, R in ((0, 3, 1), (1, 39, 8)):
            L.flag("RET_OFF", g, l)[0] = before
            at = K["SUM_OFF"] + g * K["P_STEP"]
            L.a[at:at + 8 * 20480] = 0x11
            dev.fill(0)
            L.go("poll", L.make("poll", "poll_sum", S, ST, W, U32(e), U32(g), U32(l), U32(R), U64(dev.p)))
            time.sleep(.003)
            v = np.roll(noise, e & 1023)[:R * 20480]
            L.a[at:at + v.size] = v
            L.flag("RET_OFF", g, l)[0] = e
            H.sync()
            got = dev.down((9 * 20480,), np.uint8)
            good &= np.array_equal(got[:v.size], v) and not got[v.size:].any() and L.fault()[0] == 0
    say(good, "poll the sum: waits for its epoch, also over 2^31 and 2^32, then copies exactly R rows")
    L.reset()
    v = noise[:16 * 12288]
    L.a[K["ENGRAM_OFF"] + K["ENGRAM_STEP"]:][:v.size] = v
    L.flag("ENGRAMF_OFF", 0, 1)[0] = 5
    dev.fill(0)
    L.go("poll", L.make("poll", "poll_engram", S, ST, W, U32(5), U32(1), U32(14), U32(1), U32(9), U32(7), U64(dev.p)))
    H.sync()
    say(np.array_equal(dev.down((7 * 12288,), np.uint8), v[9 * 12288:16 * 12288]), "poll Engram rows 9 .. 15 of its second layer")

    # the state: image and pool pieces out and back in, other slots and rows untouched
    ring = [H.of(rng.integers(0, 256, 4 * 147456, np.uint8)) for _ in range(40)]
    raw = [H.of(rng.integers(0, 256, 4 * 131072, np.uint8)) for _ in range(6)]
    n = 40000
    plane = [H.of(rng.integers(0, 256, n // r * w, np.uint8)) for r in (2, 2, 2, 1) for w in (256, 32, 64, 4)]
    rows = [(r, w) for r in (2, 2, 2, 1) for w in (256, 32, 64, 4)]
    A = lambda b: (U64 * len(b))(*[x.p for x in b])
    get = lambda b: b.down((b.n,), np.uint8)
    good = True
    for buf, slot in ((0, 0), (1, 3)):
        old = [get(b) for b in ring + raw]
        L.a[data] = 0x5a
        L.go("spans", L.make("spans", "spans_image", S, U32(buf), 0, U32(slot), A(ring), A(raw)))
        H.sync()
        at, sz = K["STATE_OFF"] + buf * K["STATE_STEP"], 40 * [147456] + 6 * [131072]
        want = np.concatenate([o[slot * z:][:z] for o, z in zip(old, sz)])
        good &= np.array_equal(L.a[at:at + want.size], want) and (L.a[at + want.size:at + K["STATE_STEP"]] == 0x5a).all() and (L.a[K["X_OFF"]:K["STATE_OFF"]] == 0x5a).all()
        to = slot ^ 1                                                 # back into another slot
        L.go("spans", L.make("spans", "spans_image", S, U32(buf), 1, U32(to), A(ring), A(raw)))
        H.sync()
        for b, o, z in zip(ring + raw, old, sz):
            o[to * z:][:z] = o[slot * z:][:z]
            good &= np.array_equal(get(b), o)
    say(good, "a slot's image out and into another slot: bytes and order, every other slot and the rest of the slab untouched")
    good = True
    for buf, base, a, b, to in ((0, 0, 0, 8192, 20000), (1, 1002, 510, 1023, 30000), (0, 6, 2, 3, 12000), (1, 8, 4, 4, 9000), (0, 2, 8190, 16381, 20002)):
        old = [get(p) for p in plane]
        L.go("spans", L.make("spans", "spans_pool", S, U32(buf), 0, *u64(base, a, b), A(plane)))
        H.sync()
        want = np.concatenate([o[(base + a) // r * w:][:(b // r - a // r) * w] for o, (r, w) in zip(old, rows)])
        good &= np.array_equal(L.a[K["STATE_OFF"] + buf * K["STATE_STEP"]:][:want.size], want)
        L.go("spans", L.make("spans", "spans_pool", S, U32(buf), 1, *u64(to, a, b), A(plane)))
        H.sync()
        for p, o, (r, w) in zip(plane, old, rows):
            m = (b // r - a // r) * w
            o[(to + a) // r * w:][:m] = o[(base + a) // r * w:][:m]
            good &= np.array_equal(get(p), o)
    say(good, "pool rows of 5 ranges (8,192 positions, odd ends, one row, none) out and into another extent; the rest untouched")

    # the waits that end
    with H.alone():
        L.reset()
        poll = lambda ms, l=9, g=1: L.make("poll", "poll_sum", S, ST, U64(int(ms * 1e6)), U32(77), U32(g), U32(l), U32(2), U64(dev.p))
        dev.fill(0)
        t = time.time()
        L.go("poll", poll(200))
        L.go("poll", poll(200, 10))
        L.go("publish", L.make("publish", "publish_x", S, ST, U32(77), U32(0), U32(3), U32(1), *u64(dev.p, dev.p, dev.p)))
        H.sync()
        t = time.time() - t
        f3 = L.fault()
        say(.19 < t < .26 and f3[:2] == [1 | 2 << 8 | 1 << 16 | 9 << 24, 77] and L.flag("PUB_OFF", 0, 3)[0] == 0 and not dev.down((40960,), np.uint8).any(),
            f"nobody raises the flag: a wait of 200 ms ends after {t * 1e3:.1f} ms with its fault line (group 1, layer 9); the next poll and publish do nothing")
        L.reset()
        t = time.time()
        threading.Timer(.05, lambda: L.word(K["FAULT_OFF"] + 64).__setitem__(0, 1 | 1 << 8)).start()
        L.go("poll", poll(3000))
        H.sync()
        t = time.time() - t
        say(.04 < t < .1 and L.fault()[:2] == [7 | 2 << 8 | 1 << 16 | 9 << 24, 77] and L.state.down((1,), np.uint32)[0] == 2, f"the iGPU's line set after 50 ms: a wait of 3 s returned after {t * 1e3:.1f} ms, its own line STOPPED with the flag")
        L.reset()
        L.word(K["FAULT_OFF"] + 128)[0] = 2
        L.go("poll", poll(3000))
        H.sync()
        say(L.fault()[0] == 2 and L.state.down((1,), np.uint32)[0] == 2, "a fault the host put on the card's line stays")
        L.reset()
        ends = []
        for k in range(20):                                          # two streams expire together: one line, whole
            L.reset()
            s2 = H.VP()
            H.ck(H._l.cuStreamCreate(C.byref(s2), 0))
            main_, H.STREAM = H.STREAM, s2
            L.go("poll", poll(20, 11, 0))
            H.STREAM = main_
            L.go("poll", poll(20, 12, 1))
            H.sync()
            ends.append(tuple(L.fault()[:2]))
            H._l.cuStreamDestroy_v2(s2)
        ok = {(1 | 2 << 8 | 11 << 24, 77), (1 | 2 << 8 | 1 << 16 | 12 << 24, 77)}
        say(set(ends) <= ok, f"two streams expire together, 20 times: the line is always one of the two, whole ({ends.count(min(ok))} and {ends.count(max(ok))})")

    if opt.broken:
        print("RESULT:", "FAIL" if bad else "PASS")
        return bool(bad)
    for name, by in (("noflag", "its flag is not up in time"), ("nostore", "publish x, picks, weights")):
        r = subprocess.run([sys.executable, __file__, "--arch", str(opt.arch), "--broken", name], capture_output=True, text=True)
        say(r.returncode != 0 and any(x.startswith("FAILED") and by in x for x in r.stdout.splitlines()), f"broken on purpose, {name}: caught ({by})")

    # refusals: the header's functions on the CPU, no launch
    L.reset()
    P = lambda **k: L.ok("poll", L.make("poll", "poll_sum", S, ST, W, U32(1), U32(0), U32(0), U32(8), U64(dev.p), **k))
    B = lambda i=None, **q: (lambda a: ([setattr(a.part[i], k, v) for k, v in q.items()] if i is not None else None, L.ok("publish", a))[1])(
        L.make("publish", "publish_x", S, ST, U32(1), U32(0), U32(0), U32(8), *u64(dev.p, dev.p, dev.p)))
    say(P() and B() and not any([P(slab=L.p + 64), P(state=0), P(dst=dev.p + 8), P(src=K["DESC_OFF"]), P(src=K["SLAB_BYTES"] - 16), P(bytes=0), P(bytes=24), P(flag=K["DESC_OFF"]), P(flag=K["PUB_OFF"] + 4),
                                 P(fault=0), P(wait_ns=0), P(wait_ns=2**60), B(0, bytes=0), B(1, src=dev.p + 2), B(2, dst=K["PUB_OFF"]), B(0, dst=2**32 - 16)]), "CPU only: the *_ok checks take a right launch and refuse 15 wrong ones")
    big = L.make("spans", "spans_pool", S, U32(0), 0, *u64(0, 0, 8194), A(plane))
    odd = L.make("spans", "spans_pool", S, U32(0), 0, *u64(1, 0, 8), A(plane))
    say(big.n == 0 and odd.n == 0 and L.so.grid_spans(C.byref(big)) == 0, "CPU only: a piece over 8,192 positions or an odd base gives an empty list")
    print("RESULT:", "FAIL" if bad else "PASS")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
