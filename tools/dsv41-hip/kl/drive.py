#!/usr/bin/env python3
"""drive.py BASE TEXTS.json OUT MODEL: one run of the KL check (docs/KL-CHECK.md), on rank 0's box, to a server started with
FORCE=TEXTS.json FORCE_OUT=OUT. Each text's prompt is sent as a completion, the texts of one group (at most 32) at the same time.
Then OUT is looked through for positions nobody wrote. With prompt_texts.py's texts OUT is PREFILL_KL's comma list, and the texts
go one at a time, all of them once for every file. Python's own library only."""
import json
import os
import re
import struct
import sys
import threading
import time
import urllib.request

META, FORMAT, HEAD = 64, 3, 4096  # forced.zig's Meta and its files' "forced"
GROUP = 32  # the most texts of one group
START_S, GROUP_S = 30, 900  # the longest wait for a group's threads, and for all its replies


def send(base, model, t, gate, bad):
    body = dict(model=model, prompt=t["prompt"], max_tokens=len(t["tokens"]), temperature=0, ignore_eos=True, return_token_ids=True)
    req = urllib.request.Request(base + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        gate.wait(START_S)
    except threading.BrokenBarrierError:
        bad.append(f"{t['name']}: not sent, its group did not start whole")
        return
    t0 = time.time()
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=600) as f:
            r = json.load(f)
        got = (r.get("tensorfold") or {}).get("token_ids") or r["choices"][0].get("token_ids")
        if got != t["tokens"]:
            bad.append(f"{t['name']}: the reply is not the text: is the server's FORCE this file?")
    except Exception as e:
        bad.append(f"{t['name']}: {type(e).__name__}: {e}" + (f" {e.read()[:300]}" if hasattr(e, "read") else ""))
    print(f"{t['name']}: prompt {len(t['prompt'])}, {len(t['tokens']) - 1} positions, {time.time() - t0:.1f} s", flush=True)


def together(base, model, texts, bad):
    """The texts' requests at the same time; back when all have their reply or GROUP_S is over."""
    gate = threading.Barrier(len(texts))
    threads = [threading.Thread(target=send, args=(base, model, t, gate, bad), daemon=True) for t in texts]
    try:
        for x in threads:
            x.start()
    except RuntimeError as e:
        gate.abort()  # (those that wait there would wait for the others)
        bad.append(f"{len(texts)} requests at the same time: {e}")
    end = time.monotonic() + GROUP_S
    for x, t in zip(threads, texts):
        if x.ident is not None:
            x.join(max(0, end - time.monotonic()))
            if x.is_alive():
                bad.append(f"{t['name']}: no reply after {GROUP_S} s")


def written(path):
    """What is wrong with OUT and OUT.full: their sizes, records nobody wrote or with a logit that is not finite. And the right ones."""
    with open(path, "rb") as f:
        line = f.read(HEAD)
        h = json.loads(line)
        if h.get("forced") != FORMAT:
            return [f"{path}: format {h.get('forced')}, not {FORMAT}: the server is another version"], 0
        n, size = h["records"], META + h["k"] * (4 if h["ref"] else 8)
        whole = (n + h["full_every"] - 1) // h["full_every"] * h["vocab"] * 4
        for p, want in ((path, HEAD + n * size), (path + ".full", HEAD + whole)):
            if os.path.getsize(p) != want:
                return [f"{p}: {os.path.getsize(p)} bytes, not {want}"], 0
        with open(path + ".full", "rb") as g:
            if g.read(HEAD) != line:
                return [f"{path}.full is of another run"], 0
        done = [struct.unpack_from("<I", f.read(size))[0] for _ in range(n)]
    right = done.count(1)
    bad = [] if right == n else [f"{path}: {done.count(0)} positions never written, {n - right - done.count(0)} with a logit that is not finite"]
    return bad, right


def main(base, texts, out, model):
    if not re.fullmatch(r"http://127\.0\.0\.1:\d+", base):
        sys.exit("BASE is a test server on this box: http://127.0.0.1:PORT")
    with open(texts) as f:
        file = json.load(f)
    bad, t0 = [], time.time()
    outs = out.split(",")
    if file.get("window"):
        groups = [(o, [t]) for o in outs for t in file["texts"]]
    else:
        groups = [(out, [t for t in file["texts"] if t["group"] == g]) for g in sorted({t["group"] for t in file["texts"]})]
    most = max(len(now) for _, now in groups)
    if most > GROUP:
        sys.exit(f"{texts}: a group of {most} texts, at most {GROUP} are sent at the same time")
    for i, (o, now) in enumerate(groups):
        if i == 0 or o != groups[i - 1][0]:
            print(f"---- {o}", flush=True)
        together(base, model, now, bad)
        if bad:
            break
    right = 0
    for o in outs:
        wrong, n = written(o)
        bad += wrong
        right += n
    print(f"{'FAILED: ' + '; '.join(bad) if bad else 'ALL POSITIONS WRITTEN'} ({right} in {time.time() - t0:.0f} s)", flush=True)
    return bool(bad)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
