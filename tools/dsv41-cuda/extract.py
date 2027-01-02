#!/usr/bin/env python3
"""The kernel tests' weights from the two rank caches (tf-dsv41-rank-cache's files, on this machine).
usage: python3 extract.py CACHE CACHE OUT_DIR        the two ranks' files in either order: which is which is read from what they hold
Writes rank0.bin, rank1.bin (the tensors back to back) and rank0.json, rank1.json ([key, dtype, shape, offset, bytes] each), about 6.5 GB:
every tensor of rank 0 but the experts and the drafter's; of rank 1 the ones that differ from rank 0's (its halves of the split tensors and
its slices of wo_a). The caches are only read. Both indexes are checked, as rank_cache.zig does, before anything is written, and files
from an earlier run stay as they are until the new ones are whole."""
import json, os, re, struct, sys
from pathlib import Path

MAGIC = b"TFDSRK01"                              # the footer: the index's offset (u64), then this
SIZE = {"bfloat16": 2, "float16": 2, "float32": 4, "int16": 2, "int32": 4, "int64": 8, "uint8": 1, "float8_e4m3fn": 1}
LAYERS, SOURCE, INDEX, ENGRAM = range(40), (2, 8, 14, 20), (2, 8, 14, 20, 24, 28, 32, 36), (1, 14)
uint = lambda v: type(v) is int and 0 <= v < 1 << 64


def refuse(f, why):
    raise SystemExit(f"{f}: {why}")


def index(path):
    """The file's rows, each checked: rank_cache.zig's open and parseIndex."""
    with open(path, "rb") as f:
        n = f.seek(0, os.SEEK_END)
        if n < 16:
            refuse(path, "no rank cache: shorter than its footer")
        f.seek(n - 16)
        end, magic = struct.unpack("<Q8s", f.read(16))
        if magic != MAGIC:
            refuse(path, f"no rank cache (its last bytes are {magic!r})")
        if end > n - 16 or n - 16 - end > 1 << 30:
            refuse(path, f"its index cannot start at byte {end} of {n}")
        f.seek(end)
        try:
            rows = json.loads(f.read(n - 16 - end))
        except ValueError as e:
            refuse(path, f"its index is no JSON ({e})")
    if type(rows) is not list:
        refuse(path, "its index is no list")
    at, seen = 0, set()
    for r in rows:
        if type(r) is not list or len(r) != 5 or type(r[0]) is not str or type(r[1]) is not str or type(r[2]) is not list:
            refuse(path, f"an index row that is not [key, dtype, shape, offset, bytes]: {str(r)[:120]}")
        key, dtype, shape, off, size = r
        if dtype not in SIZE:
            refuse(path, f"{key}: dtype {dtype}")
        if len(shape) > 4 or not all(map(uint, [*shape, off, size])):
            refuse(path, f"{key}: shape {shape}, offset {off}, {size} bytes")
        want = SIZE[dtype]
        for d in shape:
            want *= d
        if want != size or off != at or off + size > end:
            refuse(path, f"{key}: {size} bytes at {off}, but its shape needs {want}, the tensor before it ends at {at} and the data at {end}")
        if key in seen:
            refuse(path, f"{key} is there twice")
        seen.add(key)
        at = off + size
    return rows


def halves(key):
    """The ranks a key can belong to: its half of a split tensor or its slices of wo_a; none for a tensor both have."""
    s = re.search(r"\.attn\.wo_a\.slice\.(\d+)\|", key)
    if s:
        return {int(s[1]) // 4}
    return {0 if a == "0" else 1 for a in re.findall(r"\|\((\d+), \d+\)", key)}


def rank_of(path, rows):
    said = {}
    for key, *_ in rows:
        if wanted(key, 0):
            for r in halves(key):
                said.setdefault(r, key)
    if len(said) != 1:
        refuse(path, "holds halves of both ranks: " + ", ".join(said.values()) if said else "holds no half of a split tensor, so its rank is not to be told")
    return next(iter(said))


def wanted(key, rank):
    if ".ffn.experts." in key or key.startswith("mtp."):
        return False
    return rank == 0 or bool(halves(key))


def needed(rank):
    """(name, part) of every tensor the kernels of a round use; part: an EXL3 tensor's tr, suh, svh, else None."""
    l = lambda which, names: [f"layers.{i}.{n}" for i in which for n in names]
    split = ["head", *l(LAYERS, ["attn.wq_b", "attn.wo_b", *(f"attn.wo_a.slice.{4 * rank + g}" for g in range(4)), *(f"ffn.shared_experts.w{i}" for i in (1, 2, 3))]),
             *l(ENGRAM, ["engram.wkv"])]
    whole = [*l(LAYERS, ["attn.wq_a", "attn.wkv"]), *l(SOURCE, ["attn.compressor.wkv", "attn.indexer.wk"]), *l(SOURCE[:3], ["attn.compressor.wgate"]), *l(INDEX, ["attn.indexer.wq_b"])]
    plain = ["embed.weight", "norm.weight", *l(LAYERS, ["attn_norm.weight", "ffn_norm.weight", "attn.q_norm.weight", "attn.kv_norm.weight", "attn.attn_sink", "ffn.gate.weight", "ffn.gate.bias",
             *(f"hc_{s}_{p}" for s in ("attn", "ffn") for p in ("fn", "scale", "base"))]), *l(SOURCE, ["attn.compressor.norm.weight", "attn.indexer.k_norm.weight"]),
             *l(INDEX, ["attn.indexer.weights_proj.weight"]), *l(ENGRAM, ["engram.k_weight", "engram.q_weight"])]
    return [(n, p) for n in (split + whole if rank == 0 else split) for p in ("tr", "suh", "svh")] + [(n, None) for n in (plain if rank == 0 else [])]


def complete(path, rows, rank):
    have = {(k.split("|")[0], k.split("|")[-1] if k.endswith(("|tr", "|suh", "|svh")) else None) for k, *_ in rows}
    gone = [n + (f" ({p})" if p else "") for n, p in needed(rank) if (n, p) not in have]
    if gone:
        refuse(path, f"rank {rank}'s cache lacks {len(gone)} tensors the tests need: {', '.join(gone[:5])}{' ...' if len(gone) > 5 else ''}")


def extract(cache, rows, rank, bin_, json_):
    kept, at = [], 0
    with open(cache, "rb") as f, open(bin_, "xb") as o:
        for key, dtype, shape, off, n in rows:
            if not wanted(key, rank):
                continue
            f.seek(off)
            left = n
            while left:
                b = f.read(min(left, 1 << 24))
                if not b:
                    refuse(cache, f"ends inside {key}")
                o.write(b)
                left -= len(b)
            kept.append([key, dtype, shape, at, n])
            at += n
    with open(json_, "x") as o:
        o.write(json.dumps(kept))
    print(f"rank {rank}, from {cache}: {len(kept)} tensors, {at} bytes")


def main(caches, out):
    got = {}
    for c in caches:                             # everything that may be refused, before the first byte is written
        rows = index(c)
        r = rank_of(c, rows)
        if r in got:
            refuse(c, f"rank {r}'s cache, as {got[r][0]} is: one of each rank is needed")
        complete(c, rows, r)
        got[r] = c, rows
    out.mkdir(parents=True, exist_ok=True)
    names = [f"rank{r}.{x}" for r in (0, 1) for x in ("bin", "json")]
    for n in names:
        if any((out / n).exists() and os.path.samefile(c, out / n) for c in caches):
            refuse(out / n, "is one of the caches")
    part = {n: out / f"{n}.{os.getpid()}.part" for n in names}
    try:
        for r in (0, 1):
            extract(*got[r], r, part[f"rank{r}.bin"], part[f"rank{r}.json"])
        for n in names:
            os.replace(part[n], out / n)
    finally:
        for p in part.values():
            p.unlink(missing_ok=True)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(sys.argv[1:3], Path(sys.argv[3]))
