#!/usr/bin/env python3
"""Makes the texts of the prompt-reading part of the KL check: prompt_texts.py TOKENIZER.json RAW_DIR OUT_DIR
-> prompt-quick.json, prompt-normal.json. The sources are texts.py's (docs/KL-CHECK.md); none is in this repository.

Every text is one prompt, read by the prompt pass, whose last 128 rows are recorded, and a short continuation that goes
through decode rounds of 16 rows. The texts are sent one at a time, in the file's order.

What the lengths are for: the pass cuts a prompt at multiples of 2,048, and only chunks of 1,024 rows or more are nudged, so
nearly every prompt here has a last chunk of 1,024 to 2,047 rows and a few have a short one (`tail`), whose window reads the
chunks before it only through the kept rows. A chain's later turns go on from its earlier ones' kept state; a branch goes on
from the long prompt's, and some branches end by saying again a passage from its beginning, middle or end, so that what the
read stored there is looked up.
"""
import hashlib
import json
import os
import random
import sys

from texts import gutenberg, numbers

CHUNK, WINDOW, LEAST = 2048, 128, 1024
STDLIB = ("tarfile", "argparse", "typing", "inspect", "doctest")


def sums():
    """Made-up lists of numbers with an order in them."""
    r = random.Random(20261230)
    out = ["Readings of six meters, every quarter of an hour; the last column is their sum.\n\ntime,m1,m2,m3,m4,m5,m6,sum\n"]
    v = [r.randint(100, 900) for _ in range(6)]
    for i in range(260):
        v = [max(0, x + r.randint(-9, 9)) for x in v]
        out.append(f"{i // 4 % 24:02d}:{i % 4 * 15:02d},{','.join(map(str, v))},{sum(v)}\n")
    return "".join(out) + "\n"


def kept(n):
    """Where a prompt of n tokens leaves its last kept state (lanes.zig fillStart: last_end)."""
    return min(n - WINDOW, n - 1) // CHUNK * CHUNK


def plan(quick):
    """[name, kind, source, offset, prompt tokens, continuation], and for a prompt that goes on from another: its name."""
    kinds = ("code", "english", "spanish", "french", "numbers", "header", "novel")
    # prompt lengths of the single reads: last chunks of 1,024 rows and more, but for the two short tails
    if quick:
        lengths = [1100, 1300, 1500, 1900, 1200, 1700, 1250, 2350, 1400, 1150]
        single, rest = 64, dict(long=10000, chain=(3400, 5600), branches=("early",))
    else:
        lengths = [1100, 1300, 1500, 1900, 3300, 1200, 1700, 1250, 2350, 1400, 3500, 1150, 5400, 1600, 1350, 3900, 1800, 1050, 1450, 5900, 1550, 4500, 1750, 1220, 3700, 1650, 1120, 2000, 7700, 1380, 1180]
        single, rest = 80, dict(long=57000, chain=(9900, 13800, 17900), branches=("early", "middle", "late", "new"))
    out = []
    for i, n in enumerate(lengths):
        k = kinds[i % len(kinds)]
        out.append(dict(name=f"{k}-{n}" + ("-tail" if n % CHUNK < LEAST else ""), kind=k, n=n, more=single))
    for i, n in enumerate(rest["chain"]):
        out.append(dict(name=f"chain-{i + 1}", kind="spanish", chain=True, n=n, more=96, on=f"chain-{i}" if i else None))
    out.append(dict(name="long", kind="novel", long=True, n=rest["long"], more=160 if quick else 320))
    for i, b in enumerate(rest["branches"]):
        out.append(dict(name=f"branch-{b}", kind="novel", branch=b, new=1200 + 100 * i, more=96, on="long"))
    return out


def main(tokenizer, raw, out):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer)
    ids = lambda s: tok.encode(s, add_special_tokens=False).ids
    bos = tok.token_to_id("<｜begin▁of▁sentence｜>")
    if bos is None:
        sys.exit(f"{tokenizer} is not DeepSeek-V4.1's tokenizer")
    lib = os.path.dirname(os.__file__)
    source = dict(
        code=sum((ids(open(os.path.join(lib, m + ".py")).read()) for m in STDLIB), []),
        english=ids(gutenberg(raw, 2413)), spanish=ids(gutenberg(raw, 15532)), french=ids(gutenberg(raw, 17489)),
        numbers=ids(sums() + numbers()), header=ids(open("/usr/include/linux/videodev2.h").read()), novel=ids(gutenberg(raw, 1342)))
    first = dict(code=3000, english=5000, spanish=60000, french=7000, numbers=0, header=1500, novel=100000)
    os.makedirs(out, exist_ok=True)
    for name, planned, every in (("prompt-quick", plan(True), 23), ("prompt-normal", plan(False), 61)):
        texts, by, read, used = [], {}, 0, dict.fromkeys(source, 0)
        for p in planned:
            s = source[p["kind"]]
            if p.get("branch"):
                base = by[p["on"]]
                k, new = kept(len(base["prompt"])), p["new"]
                if p["branch"] == "new":  # another chapter
                    tail = s[90000:90000 + new + p["more"]]
                else:  # something new, then a passage of the long prompt again, and on through it
                    at = {"early": 1500, "middle": k // 2 + 700, "late": k - 1500}[p["branch"]]
                    again = 300
                    tail = s[90000 + 3000 * len(texts) % 5000:][:new - again] + base["prompt"][at:at + again + p["more"]]
                prompt, tokens = base["prompt"][:k] + tail[:new], tail[new:]
            else:
                at = 2000 if p.get("long") else 75000 if p.get("chain") else first[p["kind"]] + used[p["kind"]]
                body = s[at:at + p["n"] - 1 + p["more"]]
                prompt, tokens = [bos] + body[:p["n"] - 1], body[p["n"] - 1:]
                k = kept(len(by[p["on"]]["prompt"])) if p.get("on") else 0
                if not (p.get("long") or p.get("chain")):
                    used[p["kind"]] += p["n"] + p["more"]
            if len(tokens) != p["more"]:
                sys.exit(f"{p['name']}: this machine's {p['kind']} text is too short: {len(s)} tokens")
            if p.get("on"):
                old = by[p["on"]]["prompt"]
                assert prompt[:k] == old[:k] and len(prompt) - k >= LEAST
            t = {"name": p["name"], "kind": p["kind"], "family": by[p["on"]]["family"] if p.get("on") else p["name"], "prompt": prompt, "tokens": tokens, "rows": [16], "from": k}
            texts.append(t)
            by[t["name"]] = t
            read += len(prompt) - k
        for i, t in enumerate(texts):  # no prompt may find another's kept state by accident
            for o in texts[:i]:
                same = next((j for j, (a, b) in enumerate(zip(t["prompt"], o["prompt"])) if a != b), min(len(t["prompt"]), len(o["prompt"])))
                assert min(same // CHUNK * CHUNK, kept(len(o["prompt"]))) <= t["from"], (t["name"], o["name"])
        body = json.dumps(dict(k=1024, full_every=every, window=WINDOW, texts=texts), separators=(",", ":"))
        open(os.path.join(out, name + ".json"), "w").write(body)
        decode = sum(len(t["tokens"]) - 1 for t in texts)
        rounds = sum((len(t["tokens"]) + 14) // 16 for t in texts)
        sec = read / 1475 + rounds * 0.072 + len(texts) * 0.15
        print(f"{name}: {len(texts)} reads in {len({t['family'] for t in texts})} families, {read} rows read, {WINDOW * len(texts)} window and {decode} decode positions; about {sec:.0f} s a pass; {len(body) / 1e6:.1f} MB, sha256 {hashlib.sha256(body.encode()).hexdigest()[:16]}")
        if name == "prompt-normal":
            for t in texts:
                print(f"   {t['name']:<20}{len(t['prompt']):>7} from {t['from']:<6}{tok.decode(t['prompt'][-10:])!r} -> {tok.decode(t['tokens'][:10])!r}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
