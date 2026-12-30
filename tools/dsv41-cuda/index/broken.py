"""Variants of index.cu with one fault each: t_index.py must fail on every one. Prints which part caught it."""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cuda as cu  # noqa: E402

FAULTS = {
    "ties to the higher column": ("i = g + min(e, c.ties);\n        at[j] = up | (eq & (int)(e < c.ties)) ? i : -1;",
                                  "from = (int)(sum >> 16) - c.ties, i = g + max(e - from, 0);\n        at[j] = up | (eq & (int)(e >= from)) ? i : -1;", "select"),
    "the tile floor one value too high": ("floor = cut.ties ? cut.v : cut.v + 1;", "floor = cut.v + 1;", "select"),
    "the newest block not pinned": ("c == newest ? 0x7F800000 :", "", "select"),
    "keys kept for a row that sees more of them": ("if (have != base || upto < min(lim, (int64_t)(T + 1) * TILE))", "if (have != base)", "scores"),
    "pool rows past 1 M wrap": ("(base + t[i]) * (ID / 2)", "((base + t[i]) & 0xFFFFF) * (ID / 2)", "far"),
    "a head pair swapped": ("__fmul_rn(d[2][e], w[2][y])", "__fmul_rn(d[3][e], w[2][y])", "scores"),
    "a visible key's score is NaN": ("const float v = t[i] < lim ? sc[i] :", "const float v = t[i] < lim ? (t[i] == 3 ? __uint_as_float(0x7FC00000u) : sc[i]) :", "scores"),
    "small query blocks dropped": ("const float inv = __int_as_float((257 - E) << 23);", "const float inv = E > 8 ? __int_as_float((257 - E) << 23) : 0.f;", "tiny"),
    "tmax not padded": ("for (int x = T + 1; x & 3; ++x) tm[x] = DEAD;", ";", "scores"),
    "a sum that depends on the grid": ("sc[2 * o + x] = __fadd_rn(p[0], p[1]);", "sc[2 * o + x] = __fadd_rn(p[0], p[1]) * (1.f + 1e-7f * (gridDim.x & 1));", "rows"),
    "the short index sees one key more": ("= j < v ? (int64_t)j : -1;", "= j <= v ? (int64_t)j : -1;", "iota"),
    "the short index never stores a column": ("j < nb; j += gridDim.x * blockDim.x) out[", "j < nb; j += gridDim.x * blockDim.x) if (j != 40) out[", "iota"),
}


REF = cu.nvcc(Path(__file__).with_name("ref.cu"), "ref.fatbin")


def one(i):
    name, (a, b, part) = list(FAULTS.items())[i]
    f = cu.nvcc(cu.variant(f"index-broken{i}", [(a, b)]) / "index.cu", f"index-broken{i}.fatbin")
    r = subprocess.run([sys.executable, Path(__file__).with_name("t_index.py"), part, f, REF], capture_output=True, text=True)
    fails = r.stdout.count("FAIL ")
    first = next((x for x in r.stdout.splitlines() if x.startswith("FAIL ")), r.stderr[-300:])
    return name, part, r.returncode != 0 and fails > 0, fails, first


with ThreadPoolExecutor(4) as p:
    out = list(p.map(one, range(len(FAULTS))))
for name, part, ok, n, first in out:
    print("caught" if ok else "MISSED", f"{name}: t_index.py {part}, {n} failures, first: {first[:150]}")
sys.exit(not all(o[2] for o in out))
