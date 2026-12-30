#!/usr/bin/env python3
"""Does a changed decode path say anything else of the next word than a harmless rounding does? Reads the FORCE_OUT files of
servers that went through the same fixed texts, each with its own conversation state. docs/KL-CHECK.md explains it.

  kl.py A B C1 C2 [C3 ...] [--texts texts.json] [--tokenizer tokenizer.json] [--json OUT]
      A: the reference. B: the build or setting under test. C1, C2 ..: A nudged by a rounding (NUDGE=2, one seed each).
      B, C1 ... were made with FORCE_REF=A.
  kl.py --selftest [N]     made-up logits of each kind and the answer each must get; N noise-only trials for the false alarms

KL(a||x) = sum p log(p/q) over A's k likeliest tokens and one lump of all the others; the lump can only make it smaller, and
by how much is measured on the positions whose whole logits were kept.

The answer never rests on a fixed limit: it asks whether B stands out among the nudged runs. If B is only another rounding,
then in every block of BLOCK neighbouring positions (neighbours go together, they are alike) it is chance which of the runs
is called B. So the names are drawn anew in every block, 20,000 times, and p is how often B looks at least as bad then as it
really does. Six such questions; DIFFERENT needs one with p under 1 % after Holm's correction for asking six. SAME does not
prove equality: the interval of the ratio says how large an excess would have gone unseen. The same questions are asked about
each nudged run against the others, which must come out SAME.

This takes the blocks for independent. An error that lasts through a whole text breaks that: then p and the interval look
surer than they are. The report shows each whole text's own ratio, and the ratio without it, to see whether one text decides.

SAME needs MIN_TEXTS texts, MIN_POSITIONS positions, two nudged runs, an answer to every question, enough of
each list kept and a control that says SAME.
Without them the answer is NOT ENOUGH. Exit code 0: SAME, 1: DIFFERENT or LOOK, 2: BROKEN, 3: NOT ENOUGH.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import zlib

import numpy as np

HEAD = 4096
META = np.dtype([("done", "<u4"), ("text", "<u4"), ("j", "<u4"), ("round", "<u4"), ("rows", "u1"), ("row", "u1"), ("width", "u1"), ("at", "u1"), ("streams", "u1"), ("pad", "u1", 3),
                 ("ms", "<f4"), ("target", "<u4"), ("target_lp", "<f4"), ("top", "<u4", 2), ("top_lp", "<f4", 2), ("rest", "<f4"), ("resumed", "<u4"), ("ids", "<u4")])
FORMAT = 3
BLOCK, DRAWS, ALPHA = 100, 20000, 0.01
MIN_TEXTS, MIN_POSITIONS = 5, 1500
EXIT = {"SAME": 0, "DIFFERENT": 1, "LOOK": 1, "BROKEN": 2, "NOT ENOUGH": 3}
QUESTIONS = ("typical size", "sum", "highest 1 %", "growth along a text", "the text's likelihood", "one kind of row")


class Broken(Exception):
    pass


def load(path):
    with open(path, "rb") as f:
        try:
            h = json.loads(f.read(HEAD))
            k, new = h["k"], h["forced"] == FORMAT
            missing = new and {"run", "a", "how", "sequence", "ref", "vocab", "records", "full_every", "texts_sha256"} - set(h)
        except (ValueError, KeyError, TypeError):
            raise Broken(f"{path} is not a FORCE_OUT file") from None
    if missing:
        raise Broken(f"{path} is not a FORCE_OUT file: it lacks {', '.join(sorted(missing))}")
    if not new:
        raise Broken(f"{path} was made by another version of the server: format {h['forced']}, not {FORMAT}")
    rec = np.dtype([("m", META)] + ([] if h["ref"] else [("ids", "<u4", k)]) + [("lp", "<f4", k)])
    size, n = os.path.getsize(path), h["records"]
    if size != HEAD + n * rec.itemsize or n == 0:
        raise Broken(f"{path}: {size} bytes, not the {HEAD + n * rec.itemsize} of {n} records")
    r = np.fromfile(path, dtype=rec, offset=HEAD)
    m = r["m"]
    # (float32: a sure token's log chance may come out a rounding above 0)
    log = np.column_stack([r["lp"], m["target_lp"], m["top_lp"]])
    listed = np.exp(np.minimum(r["lp"].astype(float), 1)).sum(1)
    chances = np.isfinite(log).all(1) & (log <= 1e-5).all(1) & (m["rest"] >= 0) & (listed <= 1 + 1e-4) & (np.abs(listed + m["rest"] - 1) <= 1e-3)
    checks = [("never written", m["done"] == 0), ("with a logit that is not finite", m["done"] == 2), ("with an unknown mark", m["done"] > 2), ("with a chance that is none", ~chances),
              ("with a token past the vocabulary", (m["target"] >= h["vocab"]) | (m["top"] >= h["vocab"]).any(1))]
    if not h["ref"]:
        s = np.sort(r["ids"], axis=1)
        checks.append(("with tokens that are none, or twice the same", (s[:, -1] >= h["vocab"]) | (s[:, 1:] == s[:, :-1]).any(1)))
        checks.append(("whose tokens are not the ones that were written", crc(r["ids"]) != m["ids"]))
    for what, wrong in checks:
        bad = np.flatnonzero(wrong)
        if len(bad):
            raise Broken(f"{path}: {len(bad)} positions {what}, the first is record {bad[0]}")
    if sequence(m) != h["sequence"]:
        raise Broken(f"{path}: its records are not the texts' positions and tokens, each once and in their order")
    return h, r


def sequence(m):
    """The crc32 of every record's text, position and target, which the server took from the texts' file at its start."""
    return zlib.crc32(np.column_stack([m["text"], m["j"], m["target"]]).astype("<u4").tobytes())


def crc(ids):
    """Each record's crc32 of its tokens in their order, as forced.zig stores it."""
    ids = np.ascontiguousarray(ids, "<u4")
    return np.array([zlib.crc32(x) for x in ids], "<u4")


def same_run(path, h, a, g, x):
    """x was made against this very run a: of the same texts, and each record of the tokens a has there, in a's order."""
    if not g["ref"] or any(g.get(k) != h.get(k) for k in ("texts_sha256", "k", "vocab", "records", "full_every", "window")):
        raise Broken(f"{path} is not of the same texts as the first file, or was made without FORCE_REF")
    if any((x["m"][k] != a["m"][k]).any() for k in ("text", "j", "target")):
        raise Broken(f"{path}: other positions or target tokens than A's")
    if g["a"] != h["run"]:
        raise Broken(f"{path} was made against another run than this A: FORCE_REF was run {g['a'][:8]}, A is run {h['run'][:8]}")
    bad = np.flatnonzero(x["m"]["ids"] != a["m"]["ids"])
    if len(bad):
        raise Broken(f"{path} was made against another run than this A: {len(bad)} positions have other tokens, the first is record {bad[0]}")


def seeds(paths, heads, runs):
    """The nudged runs are nudged, each with a seed of its own, and no two of them say the same."""
    seen = {}
    for i, (p, h) in enumerate(zip(paths, heads)):
        if not re.fullmatch(r"nudge=[12]/\d+|\d+", h["how"]):
            raise Broken(f"{p} is no nudged run: its server was started with {h['how'] or 'no nudge'}")
        seed = h["how"].split("/")[-1]
        if seed in seen:
            raise Broken(f"{p} and {seen[seed]} have the same nudge, seed {seed}")
        seen[seed] = p
        for q, x in zip(paths[:i], runs):
            if (x["lp"] == runs[i]["lp"]).all():
                raise Broken(f"{p} and {q} are equal in every value kept: two nudged runs never are")


def texts_of(path, h):
    """The texts' file, which must be the one the runs were made with."""
    with open(path, "rb") as f:
        body = f.read()
    if hashlib.sha256(body).hexdigest() != h["texts_sha256"]:
        raise Broken(f"{path} is not the file these runs were made with")
    return json.loads(body)["texts"]


def kl_terms(lp, lq):
    """p log(p/q) - p + q: never negative, exact to the last digits where p and q are close, finite where they are far apart."""
    d = lp - lq
    p = np.exp(lp)
    return np.where(np.abs(d) < 1, p * (d + np.expm1(-np.clip(d, -1, 1))), p * d - p + np.exp(lq))


def kl(a, x):
    p, q = a["m"]["rest"].astype(float), x["m"]["rest"].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lump = np.where(p > 0, p * (np.log(p) - np.log(q)), 0) - p + q
    return kl_terms(a["lp"].astype(float), x["lp"].astype(float)).sum(1) + lump


def tv(a, x):
    return 0.5 * (np.abs(np.exp(a["lp"].astype(float)) - np.exp(x["lp"].astype(float))).sum(1) + np.abs(a["m"]["rest"].astype(float) - x["m"]["rest"]))


def logsoftmax(v):
    v = v.astype(float)
    v = v - v.max(1, keepdims=True)
    return v - np.log(np.exp(v).sum(1, keepdims=True))


def times(b, c, digits=2):
    """b / c as text."""
    return f"{b / c:.{digits}f}" if c > 0 else "no noise" if b > 0 else "-"


def lost(paths, h, runs, kls):
    """What the lump hides, from the whole logits: for each run its KL's sum there, exact and as stored."""
    n = (h["records"] + h["full_every"] - 1) // h["full_every"]
    at = np.arange(n) * h["full_every"]
    out = [[0.0, 0.0, 0.0] for _ in kls]
    files = []
    for p in paths:
        if os.path.getsize(p + ".full") != HEAD + 4 * n * h["vocab"]:
            raise Broken(f"{p}.full: {os.path.getsize(p + '.full')} bytes, not the {HEAD + 4 * n * h['vocab']} of {n} rows")
        with open(p, "rb") as f, open(p + ".full", "rb") as g:
            if f.read(HEAD) != g.read(HEAD):
                raise Broken(f"{p}.full is not of the same run as {p}: another first line")
        files.append(np.memmap(p + ".full", dtype="<f4", mode="r", offset=HEAD))
    for i in range(0, n, 16):
        rows = slice(i * h["vocab"], min(i + 16, n) * h["vocab"])
        whole = []
        for f, p, r in zip(files, paths, runs):
            v = np.array(f[rows]).reshape(-1, h["vocab"])
            if not np.isfinite(v).all():
                raise Broken(f"{p}.full has a logit that is not finite")
            v = logsoftmax(v)
            here = at[i:i + 16]
            tokens = np.column_stack([runs[0]["ids"][here], r["m"]["target"][here]]).astype(int)
            if np.abs(np.take_along_axis(v, tokens, 1) - np.column_stack([r["lp"][here], r["m"]["target_lp"][here]])).max() > 1e-3:
                raise Broken(f"{p}.full is not of the same run as {p}")
            whole.append(v)
        for o, v, k in zip(out, whole[1:], kls):
            exact = kl_terms(whole[0], v).sum(1)
            stored = k[at[i:i + 16]]
            o[0] += exact.sum()
            o[1] += stored.sum()
            o[2] = max(o[2], float((exact - stored).max()))
    return n, out


def blocks_of(m):
    """Each position's block (whole ones, the last of a text takes its rest) and each block's quarter of its text."""
    ids, quarter = np.zeros(len(m), int), []
    n = 0
    for t in np.unique(m["text"]):
        at = np.flatnonzero(m["text"] == t)
        c = max(1, len(at) // BLOCK)
        b = np.minimum(np.arange(len(at)) // BLOCK, c - 1) if c > 1 else np.zeros(len(at), int)
        ids[at] = n + b
        quarter += [int(4 * (np.flatnonzero(b == i).mean() + 0.5) / len(at)) for i in range(c)]
        n += c
    return ids, np.array(quarter)


def questions(kls, lls, m, seed=1):
    """Run 0 against the others. {question: (value, p)}; every value is larger the worse run 0 is."""
    rng = np.random.default_rng(seed)
    ids, quarter = blocks_of(m)
    n, runs = quarter.size, len(kls)
    add = lambda v, mask=None: np.bincount(ids if mask is None else ids[mask], weights=v if mask is None else v[mask], minlength=n)
    who = np.vstack([np.zeros((1, n), int), rng.integers(runs, size=(DRAWS, n))])  # the run called B in each block; first as it is
    cols = np.arange(n)

    def against(x):
        """[draws, blocks]: the called run's value less the mean of the others'."""
        total = x.sum(0)
        table = np.stack([x[r] - (total - x[r]) / (runs - 1) for r in range(runs)])
        return table[who, cols]

    tiny = 1e-9 * max(float(np.mean(kls[1:])), 1e-30)
    s = np.stack([add(k) for k in kls])
    logs = against(np.log(s + tiny))
    stats = {"typical size": logs.mean(1), "sum": against(s).sum(1)}
    high = np.quantile(np.concatenate(kls), 0.99)
    stats["highest 1 %"] = against(np.stack([add((k > high).astype(float)) for k in kls])).sum(1)
    if (quarter == 0).any() and (quarter == 3).any():
        stats["growth along a text"] = logs[:, quarter == 3].mean(1) - logs[:, quarter == 0].mean(1)
    stats["the text's likelihood"] = -against(np.stack([add(v) for v in lls])).sum(1)
    worst, where = np.full(DRAWS + 1, -np.inf), None
    for name, key in (("rows", m["rows"]), ("row", m["row"]), ("text", m["text"])):
        for v in np.unique(key):
            mask = key == v
            c = np.stack([add(k, mask) for k in kls])
            on = np.bincount(ids[mask], minlength=n) > 0
            if on.sum() < 5:
                continue
            d = against(np.log(c + tiny))[:, on]
            z = d.sum(1) / np.sqrt((d ** 2).sum(1) + 1e-30)
            if z[0] > worst[0]:
                where = f"{name} {v}"
            worst = np.maximum(worst, z)
    if where:
        stats[f"one kind of row ({where})"] = worst
    return {k: (float(v[0]), float((1 + (v[1:] >= v[0] - 1e-12 * abs(v[0])).sum()) / (1 + DRAWS))) for k, v in stats.items() if np.isfinite(v).all()}, n


def unasked(got, wanted):
    return [q for q in wanted if not any(k == q or k.startswith(q + " (") for k in got)]


def settled(word, bad, control, thin):
    """The answer with what it rests on: too little of it, or a test that finds a difference between two nudged runs, is no SAME."""
    if control == "DIFFERENT":
        thin = thin + ["the control says DIFFERENT: the test finds a difference between two nudged runs"]
    return ("NOT ENOUGH", thin) if thin and word != "DIFFERENT" else (word, bad)


def two_sided(kls, lls, names, ask):
    """The nudged runs against each other, each in b's place once, at a share of ALPHA."""
    why = []
    for i, name in enumerate(names):
        turn = [i] + [k for k in range(len(kls)) if k != i]
        why += [f"{name}: {q}" for q in ask([kls[k] for k in turn], [lls[k] for k in turn], ALPHA / len(kls))[3]]
    return ("DIFFERENT" if why else "SAME"), why


def holm(ps):
    order, out, most = sorted(ps, key=ps.get), {}, 0.0
    for i, k in enumerate(order):
        most = max(most, min(1.0, (len(ps) - i) * ps[k]))
        out[k] = most
    return out


def ratio(b, c, ids, seed=2, stat=np.mean, draws=2000):
    """stat(b) / stat(c) and its 95 % interval, whole blocks drawn again."""
    rng = np.random.default_rng(seed)
    at = [np.flatnonzero(ids == i) for i in np.unique(ids)]
    got = []
    for _ in range(draws):
        w = np.concatenate([at[i] for i in rng.integers(len(at), size=len(at))])
        got.append(stat(b[w]) / max(stat(c[w]), 1e-30))
    return stat(b) / max(stat(c), 1e-30), *np.quantile(got, (0.025, 0.975))


def answer(kls, lls, m, alpha=ALPHA):
    got, n = questions(kls, lls, m)
    adjusted = holm({k: p for k, (_, p) in got.items()})
    bad = [k for k, p in adjusted.items() if p < alpha]
    return ("DIFFERENT" if bad else "SAME"), got, adjusted, bad, n


def report(paths, texts=None, tokenizer=None):
    say = print
    h, a = load(paths[0])
    if h["ref"]:
        raise Broken(f"{paths[0]} was made with FORCE_REF: it cannot be A")
    if h["how"] not in ("", "-"):
        raise Broken(f"{paths[0]} is no A: its server was started with {h['how']}")
    others, heads = [], []
    for p in paths[1:]:
        g, x = load(p)
        same_run(p, h, a, g, x)
        others.append(x)
        heads.append(g)
    seeds(paths[2:], heads[1:], others[1:])
    names = ["b"] + [f"c{i + 1}" for i in range(len(others) - 1)]
    m = a["m"]
    file = texts_of(texts, h) if texts else None
    label = [t["name"] for t in file] if texts else [f"text {i}" for i in range(int(m["text"].max()) + 1)]
    kls = [kl(a, x) for x in others]
    lls = [x["m"]["target_lp"].astype(float) for x in others]
    if not all(np.isfinite(k).all() for k in kls):
        raise Broken("a KL that is not finite: a run gives no chance at all to what A's thinks possible")
    if min(k.mean() for k in kls[1:]) < 1e-9:
        raise Broken("a nudged run equals A: was NUDGE on?")
    if kls[0].max() == 0:
        say("b EQUALS a in every value kept: bit for bit alike, or what is under test never acted (see its log)")
    say(f"{len(a)} positions of {len(label)} texts, {len(np.unique(m['round']))} rounds; {h['k']} tokens a position kept, the others' chance: median {np.median(m['rest']):.1e}, 99 % {np.quantile(m['rest'], 0.99):.1e}, largest {m['rest'].max():.1e}")
    for x, name in zip(others, names):
        moved = (x["m"]["rows"] != m["rows"]) | (x["m"]["row"] != m["row"])
        if moved.any():
            say(f"   {name}: {moved.sum()} positions ran in a round of other rows, or at another row, than in A (two streams did not start alike)")

    pick = lambda f: "".join(f"{f(k):>11.2e}" for k in kls)
    say(f"\nKL(a||x), nats{'':<12}" + "".join(f"{n:>11}" for n in names))
    for name, f in [("mean", np.mean)] + [(f"{q:g} %", lambda k, q=q: np.quantile(k, q / 100)) for q in (50, 90, 99)] + [("largest", np.max)]:
        say(f"  {name:<24}" + pick(f))
    say(f"  {'total variation, mean':<24}" + "".join(f"{tv(a, x).mean():>11.2e}" for x in others))
    n_full, e = lost(paths, h, [a] + others, kls)
    say(f"\nkept too little? On {n_full} positions with whole logits the stored KL is below the exact one by " + ", ".join(f"{100 * (1 - s / x if x else 0):.3f} % ({n}; at most {w:.1e} nats)" for n, (x, s, w) in zip(names, e)))
    share = max((x - s) / n_full for x, s, _ in e) / np.mean([k.mean() for k in kls[1:]])
    say(f"   that is {100 * share:.3f} % of the noise's mean KL" + ("" if share < 0.05 else "   TOO MUCH: raise k in the texts' file"))
    say(f"   b's sum / the nudged runs' there: exact {times(e[0][0], np.mean([x[0] for x in e[1:]]), 4)}, stored {times(e[0][1], np.mean([x[1] for x in e[1:]]), 4)}")

    noise = np.mean(kls[1:], 0)
    length = np.bincount(m["text"])[m["text"]]
    quarter = np.minimum(4 * m["j"] // length, 3)
    out = {}
    for title, key, show in (("quarter of a text", quarter, lambda v: f"{v + 1}"), ("text", m["text"], lambda v: label[v]), ("rows a round", m["rows"], str), ("row in the round", m["row"], str)):
        say(f"\n{title:<26}{'positions':>10}" + "".join(f"{'mean ' + n:>11}" for n in names) + f"{'b / c':>8}" + "".join(f"{'50 % ' + n:>11}" for n in names) + f"{'b / c':>8}")
        for v in np.unique(key):
            w = key == v
            half = [np.median(k[w]) for k in kls]
            say(f"  {show(int(v)):<24}{w.sum():>10}" + "".join(f"{k[w].mean():>11.2e}" for k in kls) + f"{times(kls[0][w].mean(), noise[w].mean()):>8}" + "".join(f"{x:>11.2e}" for x in half) + f"{times(half[0], np.mean(half[1:])):>8}")
            out[f"{title} {show(int(v))}"] = [float(k[w].mean()) for k in kls]

    say(f"\nthe likeliest token{'':<14}{'same as a':>10}{'others':>8}   a's lead over the token taken instead (nats): median, 90 %, largest")
    for x, name in zip(others, names):
        f = np.flatnonzero(x["m"]["top"][:, 0] != m["top"][:, 0])
        lead = []
        for i in f:
            w = np.flatnonzero(a["ids"][i] == x["m"]["top"][i, 0])
            lead.append(float(a["lp"][i, 0] - (a["lp"][i, w[0]] if len(w) else a["lp"][i, -1])))
        say(f"  {name:<31}{100 * (1 - len(f) / len(a)):>9.2f} %{len(f):>7}   " + (f"{np.median(lead):.3f}, {np.quantile(lead, 0.9):.3f}, {max(lead):.3f}" if lead else "-"))
    la = m["target_lp"].astype(float)
    say(f"\nthe text's log likelihood a token: a {la.mean():.5f}; " + "; ".join(f"{n} {v.mean():.5f} ({v.mean() - la.mean():+.5f})" for n, v in zip(names, lls)))

    say("\nms a round by rows, median (the whole head to the host's memory; nudged rounds are slow by their nature)\n  rows      " + "".join(f"{n:>9}" for n in ["a"] + names) + "    b / a   rounds")
    for r in np.unique(m["rows"]):
        ms = []
        for x in [a] + others:
            w = x["m"][x["m"]["rows"] == r]
            ms.append(float(np.median(w["ms"][np.unique(w["round"], return_index=True)[1]])) if len(w) else float("nan"))
        count = len(np.unique(m["round"][m["rows"] == r]))
        say(f"  {r:<10}" + "".join(f"{v:>9.1f}" for v in ms) + f"{ms[1] / ms[0]:>9.3f}{count:>9}")
        out[f"ms {r}"] = ms

    tok = None
    if tokenizer and texts:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tokenizer)
        ids = [t["tokens"] for t in file]
    say("\nb's 20 worst positions\n  text            token    KL b     KL c   rows row  a's best  b's best    next" + ("   the words before" if tok else ""))
    for i in np.argsort(-kls[0])[:20]:
        r = m[i]
        words = repr(tok.decode(ids[r["text"]][max(0, int(r["j"]) - 11):int(r["j"]) + 1])) if tok else ""
        say(f"  {label[r['text']]:<14}{r['j']:>7}{kls[0][i]:>9.2e}{noise[i]:>9.2e}{r['rows']:>5}{r['row']:>4}{r['top'][0]:>10}{others[0]['m']['top'][i, 0]:>10}{r['target']:>8}   {words}")

    ids_, _ = blocks_of(m)
    v, lo, hi = ratio(kls[0], noise, ids_)
    word, got, adjusted, bad, n = answer(kls, lls, m)
    say(f"\nb's mean KL / the nudged runs': {v:.3f}, 95 % interval {lo:.3f} to {hi:.3f} (whole blocks of {BLOCK} positions drawn again, {n} blocks)")
    say("this and the p below take the blocks for independent. An error that lasts through a whole text makes them too sure, so:")
    say(f"  {'whole text':<24}{'positions':>10}{'its b / c':>12}{'b / c without it':>18}")
    whole = {}
    for t in np.unique(m["text"]):
        w = m["text"] == t
        rest = times(kls[0][~w].mean(), noise[~w].mean(), 3) if (~w).any() else "-"
        whole[label[t]] = [times(kls[0][w].mean(), noise[w].mean(), 3), rest]
        say(f"  {label[t]:<24}{w.sum():>10}{whole[label[t]][0]:>12}{rest:>18}")
    out["whole texts"] = whole
    d = np.log((np.bincount(ids_, kls[0]) + 1e-30) / (np.bincount(ids_, noise) + 1e-30))
    if n > 10 and d.std() > 0:
        c = float(np.corrcoef(d[:-1], d[1:])[0, 1])
        say(f"neighbouring blocks' ratios correlate {c:+.2f}" + ("   MORE THAN CHANCE: the p below are too small, use longer texts and more seeds" if c > 3 / np.sqrt(n) else ""))
    say("is b worse than one more rounding?                 value         p   p for all")
    for k, (value, p) in got.items():
        say(f"  {k:<44}{value:>12.3e}{p:>10.4f}{adjusted[k]:>10.4f}" + ("   <--" if k in bad else ""))
    thin = [f"{q}: could not be asked" for q in unasked(got, QUESTIONS)]
    if len(whole) < MIN_TEXTS or len(a) < MIN_POSITIONS:
        thin.append(f"{len(whole)} texts and {len(a)} positions, at least {MIN_TEXTS} and {MIN_POSITIONS} are needed")
    if share >= 0.05:
        thin.append("too few tokens kept a position: raise k in the texts' file")
    control = None
    if len(kls) > 2:
        control, why = two_sided(kls[1:], lls[1:], names[1:], lambda k, v, alpha: answer(k, v, m, alpha))
        say(f"control, each of {', '.join(names[1:])} against the others: {control}" + (f" ({', '.join(why)}): THE TEST ITSELF IS NOT TO BE TRUSTED HERE" if why else ""))
        out["control"] = control
    else:
        thin.append("one nudged run: two are needed, to hold them against each other")
    if word == "SAME" and kls[0].max() > 10 * max(k.max() for k in kls[1:]):
        word, bad = "LOOK", ["single positions far past anything the nudge did: too few for a test, see the worst ones"]
    word, bad = settled(word, bad, control, thin)
    say(f"\nANSWER: {word}" + {"SAME": f": b is not told from a rounding; a mean KL over {hi:.2f} times the rounding's would have shown", "DIFFERENT": f": b differs from a more than a rounding does: {', '.join(bad)}", "LOOK": f": {bad[0] if bad else ''}", "NOT ENOUGH": f" to say SAME: {'; '.join(bad)}"}[word])
    out |= dict(answer=word, why=bad, ratio=[float(v), float(lo), float(hi)], mean=[float(k.mean()) for k in kls], p={k: p for k, (_, p) in got.items()}, blocks=n)
    return word, out


if __name__ == "__main__":
    if sys.argv[1:2] == ["--selftest"]:
        import selftest
        sys.exit(selftest.selftest(int(sys.argv[2]) if len(sys.argv) > 2 else 100) > 0)
    u = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    u.add_argument("a")
    u.add_argument("b")
    u.add_argument("c", nargs="+")
    u.add_argument("--texts")
    u.add_argument("--tokenizer")
    u.add_argument("--json")
    o = u.parse_args()
    try:
        word, out = report([o.a, o.b, *o.c], o.texts, o.tokenizer)
    except (Broken, OSError) as err:
        print(f"\nANSWER: BROKEN: {err}")
        sys.exit(EXIT["BROKEN"])
    if o.json:
        json.dump(out, open(o.json, "w"), indent=1)
    sys.exit(EXIT[word])
