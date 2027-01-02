"""extract.py on small made-up rank caches: the right pair in either order, then each way a file can be wrong. Needs no card and no weights."""
import contextlib, io, json, random, struct, sys, tempfile
from pathlib import Path

import extract as X

random.seed(5)


def rows(rank):
    """A cache's tensors as [key, dtype, shape, bytes]: all that extract.py needs, 8 bytes each, and some it must leave out."""
    pair = {"attn.wq_b": "({a}, {b})|None", "attn.wo_b": "None|({a}, {b})", "engram.wkv": "None|({a}, {b})", "shared_experts.w2": "None|({a}, {b})", "head": "({a}, {b})|None",
            "shared_experts.w1": "({a}, {b})|None", "shared_experts.w3": "({a}, {b})|None"}
    out = [["layers.3.ffn.experts.7.w1|(0, 8)|None|tr", "int16", [4], random.randbytes(8)], ["mtp.0.norm.weight|None", "bfloat16", [2, 2], random.randbytes(8)]]
    for name, part in sorted(set(X.needed(rank)) | {(n, p) for n, p in X.needed(0) if "slice" not in n}):
        where = next((v for k, v in pair.items() if name.endswith(k) and "indexer" not in name), "None|None").format(a=8 * rank, b=8 * rank + 8)
        out.append([f"{name}|{where}|{part}" if part else f"{name}|None", "float16", [2, 2], random.randbytes(8)])
    random.shuffle(out)
    return out


def write(path, tensors, change=None, footer=None, data=b""):
    ix, blob = [], b""
    for key, dtype, shape, b in tensors:
        ix.append([key, dtype, shape, len(blob), len(b)])
        blob += b
    if change:
        change(ix)
    blob += data
    path.write_bytes(blob + json.dumps(ix).encode() + (footer(len(blob)) if footer else struct.pack("<Q8s", len(blob), X.MAGIC)))
    return path


def run(a, b, out):
    """extract.py's words when it refuses, or None."""
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            X.main([a, b], out)
    except SystemExit as e:
        return str(e)


def main():
    bad = n = 0
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        R = rows(0), rows(1)
        good = [write(t / f"{'ab'[r]}.cache", R[r]) for r in (0, 1)]
        for order in (good, good[::-1]):
            out = t / f"out{n}"
            ok = run(*order, out) is None and sorted(p.name for p in out.iterdir()) == ["rank0.bin", "rank0.json", "rank1.bin", "rank1.json"]
            for r in (0, 1):
                blob, have = (out / f"rank{r}.bin").read_bytes(), {k: blob_ for k, _d, _s, blob_ in R[r]}
                kept = json.loads((out / f"rank{r}.json").read_text())
                ok &= all(blob[at:at + size] == have[k] for k, _d, _s, at, size in kept) and len(kept) == len(X.needed(r)) and not any("experts.7" in k or "mtp" in k for k, *_ in kept)
            n, bad = n + 1, bad + (not ok)
            print("ok    " if ok else "FAILED", f"the two caches, {'rank 0' if order is good else 'rank 1'} first: every tensor's bytes under its rank's name")

        def at(i, j, v):
            def f(ix): ix[i][j] = v
            return f
        lost = [x for x in R[1] if not x[0].startswith("layers.17.attn.wo_b|")]
        half = [x for x in R[0] if x[0].startswith("layers.5.attn.wq_b|")]
        cases = {
            "rank 0's cache twice": (good[0], "one of each rank"),
            "a truncated file": ((R[1],), "no rank cache"),
            "an empty file": (None, "shorter than its footer"),
            "an index past the file's end": ((R[1], None, lambda e: struct.pack("<Q8s", e + 1 << 40, X.MAGIC)), "cannot start"),
            "an index that starts inside a tensor": ((R[1], None, lambda e: struct.pack("<Q8s", e - 3, X.MAGIC)), "no JSON"),
            "a dtype no loader has": ((R[1], at(9, 1, "complex64")), "dtype complex64"),
            "a shape of another size": ((R[1], at(9, 2, [2, 3])), "its shape needs 12"),
            "a negative dimension": ((R[1], at(9, 2, [-2, -2])), "shape [-2, -2]"),
            "a dimension that is true": ((R[1], at(9, 2, [True, 4])), "shape [True, 4]"),
            "five dimensions": ((R[1], at(9, 2, [1, 1, 1, 2, 2])), "shape [1, 1, 1, 2, 2]"),
            "a tensor over the one before": ((R[1], at(9, 3, 64)), "ends at 72"),
            "a tensor past the data": ((R[1], lambda ix: ix.append(["x", "uint8", [8], ix[-1][3] + 8, 8])), "the data at"),
            "a key twice": ((R[1], at(9, 0, R[1][8][0])), "twice"),
            "a row of four": ((R[1], lambda ix: ix[9].pop()), "is not [key"),
            "a tensor missing": ((lost,), "lacks 3 tensors the tests need: layers.17.attn.wo_b (tr)"),
            "a half of the other rank": ((R[1] + half,), "halves of both ranks"),
        }
        out = t / "out0"
        for i, (what, (made, why)) in enumerate(cases.items()):
            before = {p.name: p.read_bytes() for p in out.iterdir()}
            f = made if isinstance(made, Path) else t / f"bad{i}"
            if made is None:
                f.write_bytes(b"")
            elif not isinstance(made, Path):
                write(f, *made)
                if what == "a truncated file":
                    f.write_bytes(f.read_bytes()[:-100])
            said = [run(good[0], f, out), run(f, good[0], out)]
            ok = all(s and why in s for s in said) and before == {p.name: p.read_bytes() for p in out.iterdir()}
            n, bad = n + 1, bad + (not ok)
            print("ok    " if ok else "FAILED", f"{what}: refused, the files of an earlier run as they were" if ok else f"{what}: {said}")
        # a cache cut short after its index was read, so in the middle of the copy; and an output that is a cache
        real, before = X.index, {p.name: p.read_bytes() for p in out.iterdir()}
        X.index = lambda p: [[k, d, s, at_ + (1 << 30) * (p == good[1]), size] for k, d, s, at_, size in real(p)]
        ok = "ends inside" in (run(*good, out) or "") and before == {p.name: p.read_bytes() for p in out.iterdir()}
        X.index = real
        (t / "own").mkdir()
        own = write(t / "own/rank1.bin", R[1])
        ok &= "one of the caches" in (run(good[0], own, t / "own") or "") and [p.name for p in (t / "own").iterdir()] == ["rank1.bin"]
        n, bad = n + 1, bad + (not ok)
        print("ok    " if ok else "FAILED", "a failure in the middle of the copy leaves the earlier files and no others; a cache is never replaced")
    print(f"extract, CPU only: {n} cases, {bad} failed")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
