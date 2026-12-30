#!/usr/bin/env python3
"""Makes the fixed texts of the KL check (the FORCE file): texts.py TOKENIZER.json RAW_DIR OUT_DIR -> quick.json, normal.json.

RAW_DIR holds Project Gutenberg's plain text files as gN.txt (docs/KL-CHECK.md: which, and how to get them). The rest is this
machine's own: a file of Python's library, a header of the kernel's, and made-up numbers. None of it is in this repository.

A text goes on from its prompt, both cut from one place in the source, so that what follows is ordinary. Texts of one `group`
are sent at the same time. The rows of the rounds go through a cycle, so every size meets every part of every text.
"""
import hashlib
import json
import os
import random
import sys

CYCLE = [16, 8, 16, 1, 6, 16, 4, 8, 16, 6, 1, 4]  # a stream alone
PAIR = [8, 8, 6, 8, 3, 8, 1]  # each of two streams: at most 16 rows together


def gutenberg(raw, n):
    s = open(os.path.join(raw, f"g{n}.txt"), encoding="utf-8-sig").read().replace("\r", "")
    return s.split("*** START OF", 1)[1].split("***", 1)[1].split("*** END OF", 1)[0]


def numbers():
    r = random.Random(20261229)
    out = ["Sales by region, in units and in dollars; the last column is units times price.\n\nregion,month,units,price,total\n"]
    for i in range(70):
        u, p = r.randint(3, 980), r.randint(2, 60)
        out.append(f"{r.choice(['north', 'south', 'east', 'west'])},2026-{1 + i % 12:02d},{u},{p},{u * p}\n")
    out.append("\nWorked sums:\n")
    for i in range(400):
        a, b = r.randint(12, 9999), r.randint(3, 999)
        out.append((f"{a} + {b} = {a + b}\n", f"{a} - {b} = {a - b}\n", f"{a} * {b % 90 + 2} = {a * (b % 90 + 2)}\n", f"{a} mod {b} = {a % b}\n")[i % 4])
    return "".join(out)


def main(tokenizer, raw, out):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer)
    ids = lambda s: tok.encode(s, add_special_tokens=False).ids
    bos = tok.token_to_id("<｜begin▁of▁sentence｜>")
    if bos is None:
        sys.exit(f"{tokenizer} is not DeepSeek-V4.1's tokenizer")
    import tarfile
    source = {
        "code": ids(open(tarfile.__file__).read()), "english": ids(gutenberg(raw, 2413)), "spanish": ids(gutenberg(raw, 15532)), "french": ids(gutenberg(raw, 17489)),
        "numbers": ids(numbers()), "header": ids(open("/usr/include/linux/videodev2.h").read()), "novel": ids(gutenberg(raw, 1342)),
    }
    # name, source, from, prompt tokens, positions quick, positions normal, group, rows
    parts = [
        ("code", "code", 9000, 300, 400, 2000, 0, CYCLE), ("english", "english", 30000, 250, 300, 1500, 1, CYCLE), ("spanish", "spanish", 20000, 250, 200, 1200, 2, CYCLE),
        ("french", "french", 40000, 250, 0, 800, 3, CYCLE), ("numbers", "numbers", 0, 200, 200, 1000, 4, CYCLE),
        ("pair-header", "header", 5000, 200, 200, 750, 5, PAIR), ("pair-english", "english", 90000, 200, 200, 750, 5, PAIR), ("long", "novel", 2000, 31000, 500, 2000, 6, CYCLE),
    ]
    os.makedirs(out, exist_ok=True)
    for name, col, every in (("quick", 4, 23), ("normal", 5, 61)):
        texts = []
        for p in parts:
            n = p[col]
            if n == 0:
                continue
            s = source[p[1]][p[2]:p[2] + p[3] + n + 1]
            if len(s) != p[3] + n + 1:
                sys.exit(f"{p[0]}: this machine's {p[1]} text is too short: {len(source[p[1]])} tokens, {p[2] + p[3] + n + 1} needed")
            texts.append(dict(name=p[0], group=p[6], prompt=[bos] + s[:p[3]], tokens=s[p[3]:], rows=p[7]))
        body = json.dumps(dict(k=1024, full_every=every, texts=texts), separators=(",", ":"))
        open(os.path.join(out, name + ".json"), "w").write(body)
        rounds = 0
        for g in {t["group"] for t in texts}:
            left, i = [len(t["tokens"]) - 1 for t in texts if t["group"] == g], 0
            rows = next(t["rows"] for t in texts if t["group"] == g)
            while any(x > 0 for x in left):
                left, i, rounds = [x - rows[i % len(rows)] for x in left], i + 1, rounds + 1
        print(f"{name}: {sum(len(t['tokens']) - 1 for t in texts)} positions, {rounds} rounds; prompts {sum(len(t['prompt']) for t in texts)} tokens; sha256 {hashlib.sha256(body.encode()).hexdigest()[:16]}")
        if name == "normal":
            for t in texts:
                print(f"   {t['name']:<13}{tok.decode(t['prompt'][-12:])!r} -> {tok.decode(t['tokens'][:14])!r}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
