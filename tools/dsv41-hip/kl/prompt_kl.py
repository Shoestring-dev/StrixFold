#!/usr/bin/env python3
"""Does another way of reading prompts say anything else of the next word than a harmless rounding does? docs/KL-CHECK.md.
The runs are made by run.sh with prompt_texts.py's texts: each prompt's last 128 rows, from the prompt pass itself, and a short
text after it through decode rounds.

  prompt_kl.py A B C1 C2 --texts texts.json [--json OUT]
      A: the reference. B: the way under test. C1, C2: A with a rounding in the first half of the layers, a seed each.
  prompt_kl.py --selftest [N]            made-up logits of each kind and the answer each must get; N trials of noise alone
  prompt_kl.py --power TEXTS.json A B C1 C2 [--trials N]
      how small an excess the check finds with these texts: real KLs of runs that differed by a rounding only, cut up and
      dealt to the texts' positions, with an excess put on one of them

If B is one more rounding, it is chance which of the three runs is called B. But a read leaves one state, and everything said
after it shares its error, as do the prompts that go on from it. So the names are drawn anew for a whole family of prompts
(a prompt with those that resume from it), never for single positions. A question about few families (one long prompt, growth
with the prompt's length) cannot be asked by drawing names; there B's excess is held against the spread between C1 and C2 over
all families, by Student's t. DIFFERENT needs a question with p under 1 % after Holm's correction for asking them all. SAME
does not prove equality: the interval says how large an excess would have gone unseen.

SAME needs MIN_FAMILIES families, MIN_POSITIONS positions, an answer to every question, enough of each
list kept and a control that says SAME. Without them the answer is NOT ENOUGH. Exit code 0: SAME, 1: DIFFERENT or LOOK, 2: BROKEN, 3: NOT ENOUGH.
"""
import argparse
import hashlib
import json
import math
import sys

import numpy as np

import kl as base
from kl import ALPHA, EXIT, Broken, holm, kl, load, lost, ratio, same_run, seeds, settled, texts_of, times, two_sided, unasked

DRAWS = 20000
WINDOW, CHUNK, LEAST = 128, 2048, 1024
BLOCK = 100
LEVEL = 0.1  # of a family's log KL
MIN_FAMILIES, MIN_POSITIONS = 8, 1500
QUESTIONS = ("typical size", "sum", "highest 1 %", "the text's likelihood", "one kind of row", "one family", "growth with the prompt's length")


class Layout:
    """What is known of every position from the texts alone."""

    def __init__(self, texts):
        self.names = [t["name"] for t in texts]
        fam = sorted({t["family"] for t in texts}, key=[t["family"] for t in texts].index)
        self.families, n = fam, [WINDOW + len(t["tokens"]) - 1 for t in texts]
        self.text = np.repeat(np.arange(len(texts)), n)
        self.j = np.concatenate([np.arange(k) for k in n])
        self.length = np.array([len(t["prompt"]) for t in texts])
        self.family = np.array([fam.index(t["family"]) for t in texts])
        start = np.array([t["from"] for t in texts])
        self.start = start
        window = self.j < WINDOW
        # blocks: a read's window, and its decode rows in pieces of about BLOCK
        block, n_blocks = np.zeros(len(self.j), int), 0
        self.block_text = []
        for t in range(len(texts)):
            at = np.flatnonzero(self.text == t)
            c = max(1, round((len(at) - WINDOW) / BLOCK))
            block[at] = n_blocks + np.where(window[at], 0, 1 + np.minimum((self.j[at] - WINDOW) * c // max(1, len(at) - WINDOW), c - 1))
            n_blocks += 1 + c
            self.block_text += [t] * (1 + c)
        self.block, self.blocks, self.block_text = block, n_blocks, np.array(self.block_text)
        row = self.length[self.text] - WINDOW + self.j  # the prompt's row of a window position
        last = (self.length - 1) % CHUNK + 1
        g = {}
        for k in sorted({t["kind"] for t in texts}):
            g[f"text: {k}"] = np.array([t["kind"] == k for t in texts])[self.text]
        for a in range(0, CHUNK, 256):
            g[f"window, chunk rows {a}-{a + 255}"] = window & (row % CHUNK // 256 == a // 256)
        for q in range(4):
            g[f"window, its quarter {q + 1}"] = window & (self.j * 4 // WINDOW == q)
        g["window"], g["decode, first 16"], g["decode, later"] = window, ~window & (self.j < WINDOW + 16), self.j >= WINDOW + 16
        for a, b in ((0, 2048), (2048, 8192), (8192, 1 << 30)):
            g[f"prompts of {a} to {b} tokens" if b < 1 << 30 else f"prompts past {a} tokens"] = ((self.length >= a) & (self.length < b))[self.text]
        g["resumed"], g["read whole"] = (start > 0)[self.text], (start == 0)[self.text]
        g["short last chunk"] = (last < LEAST)[self.text]
        self.groups = {k: v for k, v in g.items() if v.any()}


def t_tail(t, df):
    """P(T >= t) of Student's t, by the regularised incomplete beta function (continued fraction)."""
    x = df / (df + t * t)
    a, b = df / 2, 0.5
    if x >= 1:
        return 0.5
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))

    def cf(a, b, x):
        c, d = 1.0, 1 / max(1 - (a + b) * x / (a + 1), 1e-300)
        h = d
        for m in range(1, 300):
            for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)), -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
                d = 1 / (1 + num * d or 1e-300)
                c = 1 + num / c or 1e-300
                h *= d * c
            if abs(d * c - 1) < 1e-12:
                break
        return h

    i = front * cf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - front * cf(b, a, 1 - x) / b
    p = min(1.0, max(0.0, i)) / 2
    return p if t > 0 else 1 - p


def questions(kls, lls, y, seed=1, draws=DRAWS):
    """Run 0 against the others: {question: (value, p)}, larger is worse."""
    rng = np.random.default_rng(seed)
    kls, lls = np.asarray(kls), np.asarray(lls)
    runs, fams = len(kls), len(y.families)
    who = np.vstack([np.zeros((1, fams), int), rng.integers(runs, size=(draws, fams))])
    cols = np.arange(fams)
    excess = lambda x: x - (x.sum(0) - x) / (runs - 1)  # each run less the mean of the others

    def by_family(table):
        """[draws]: the sum over families, each with the run called B there."""
        return table[who, cols].sum(1)

    in_family = lambda v: np.stack([np.bincount(y.family[y.text], weights=r, minlength=fams) for r in v])
    in_block = lambda v, w=None: np.stack([np.bincount(y.block if w is None else y.block[w], weights=r if w is None else r[w], minlength=y.blocks) for r in v])
    tiny = 1e-9 * max(float(kls[1:].mean()), 1e-30)
    block_family = y.family[y.block_text]
    logs = excess(np.log(in_block(kls) + tiny))  # [runs, blocks]
    fam_logs = np.stack([np.bincount(block_family, weights=r, minlength=fams) for r in logs])
    size = np.bincount(block_family, minlength=fams)
    out = {}
    chance = lambda v: (float(v[0]) if np.isfinite(v).all() else math.nan, float((1 + (v[1:] >= v[0] - 1e-12 * abs(v[0])).sum()) / (1 + draws)))
    out["typical size"] = chance(by_family(fam_logs) / y.blocks)
    out["sum"] = chance(by_family(in_family(excess(kls))))
    high = np.quantile(kls, 0.99)
    out["highest 1 %"] = chance(by_family(in_family(excess((kls > high).astype(float)))))
    out["the text's likelihood"] = chance(by_family(-in_family(excess(lls))))
    worst, where = np.full(draws + 1, -np.inf), None
    for name, mask in y.groups.items():
        n = np.bincount(y.block[mask], minlength=y.blocks)
        on = np.flatnonzero(n >= 4)
        k = np.bincount(block_family[on], minlength=fams)
        if (k > 0).sum() < 5:
            continue
        v = excess(np.log(in_block(kls, mask)[:, on] + tiny))
        v = np.stack([np.bincount(block_family[on], weights=r, minlength=fams) for r in v]) / np.maximum(k, 1)
        d = v[who, cols]
        z = d.sum(1) / np.sqrt((d ** 2).sum(1) + 1e-30)
        if z[0] > worst[0]:
            where = name
        worst = np.maximum(worst, z)
    if where:
        out[f"one kind of row ({where})"] = chance(worst)
    if runs > 2:
        # few families decide these: B's excess against the spread of the nudged runs, whose families are many. By the mean
        # log KL of a read's positions, not by sums, which one position can make and whose tails are not a Student's t
        n = np.bincount(y.text)
        soft = np.log(kls + 1e-6 * kls[1:].mean())  # (float32 log chances: nothing below is a value)
        reads = np.stack([np.bincount(y.text, weights=r, minlength=len(n)) for r in soft]) / n
        per = lambda v: np.stack([np.bincount(y.family, weights=r * n, minlength=fams) for r in v]) / np.bincount(y.family, weights=n, minlength=fams)
        spread = per(reads[1:] - reads[1:].mean(0))
        df = fams * (runs - 2)
        # (at least LEVEL: where the nudged runs agree almost exactly, a few per cent more in one family are no finding)
        sigma = math.hypot(math.sqrt((spread ** 2).sum() / df), LEVEL) * math.sqrt(1 + 1 / (runs - 1))
        over = excess(reads)
        v = per(over[:1])[0]
        i = int(v.argmax())
        out[f"one family ({y.families[i]})"] = (float(v[i]), min(1.0, fams * t_tail(v[i] / sigma, df)))
        depth = np.log2(y.length)
        w = depth - depth.mean()
        w = w / max((w ** 2).sum(), 1e-30)
        # (a family's reads are taken to share all their error)
        coefficient = np.sqrt((np.bincount(y.family, weights=w, minlength=fams) ** 2).sum())
        # (only what is more than the nudged runs': reads that B does as A, whose KL is zero, are no lower end of a growth)
        slope = float((w * np.maximum(over[0], 0)).sum())
        # (prompts of about one length say nothing of a growth, nor do reads that cancel out in their families)
        if depth.max() > depth.min() + 1 and math.isfinite(coefficient) and coefficient > 1e-9:
            out["growth with the prompt's length"] = (slope, t_tail(slope / (sigma * coefficient), df))
    return {k: (v, p) for k, (v, p) in out.items() if math.isfinite(v) and math.isfinite(p)}


def answer(kls, lls, y, draws=DRAWS, alpha=ALPHA):
    got = questions(kls, lls, y, draws=draws)
    adjusted = holm({k: p for k, (_, p) in got.items()})
    bad = [k for k, p in adjusted.items() if p < alpha]
    return ("DIFFERENT" if bad else "SAME"), got, adjusted, bad


def report(paths, texts):
    say = print
    h, a = load(paths[0])
    y = Layout(texts_of(texts, h))
    if h["ref"] or h.get("window") != WINDOW:
        raise Broken(f"{paths[0]} is not the first file of a PREFILL_KL server")
    m = a["m"]
    if len(m) != len(y.text) or (m["text"] != y.text).any() or (m["j"] != y.j).any():
        raise Broken(f"{paths[0]} is not of {texts}")
    if h["how"] != "-":
        raise Broken(f"{paths[0]} is no A: its prompts were read with {h['how'] or 'no PREFILL_KL'}")
    others, heads = [], []
    for p in paths[1:]:
        g, x = load(p)
        same_run(p, h, a, g, x)
        others.append(x)
        heads.append(g)
    seeds(paths[2:], heads[1:], others[1:])
    for p, x in zip(paths, [a] + others):
        if (x["m"]["resumed"] != y.start[y.text]).any():
            raise Broken(f"{p}: a prompt went on from another kept state than its file says")
    names = ["b"] + [f"c{i + 1}" for i in range(len(others) - 1)]
    kls = [kl(a, x) for x in others]
    lls = [x["m"]["target_lp"].astype(float) for x in others]
    if not all(np.isfinite(k).all() for k in kls):
        raise Broken("a KL that is not finite: a run gives no chance at all to what A's thinks possible")
    if min(k.mean() for k in kls[1:]) < 1e-9:
        raise Broken("a nudged run equals A: did its nudge act?")
    noise = np.mean(kls[1:], 0)
    say(f"{len(m)} positions after {len(y.names)} reads in {len(y.families)} families; {int((y.length - y.start).sum())} rows read")
    if kls[0].max() == 0:
        say("b EQUALS a in every value kept: read bit for bit alike, or the way under test never acted (see its log)")
    say(f"\nKL(a||x), nats{'':<18}" + "".join(f"{n:>11}" for n in names))
    for name, f in [("mean", np.mean)] + [(f"{q:g} %", lambda k, q=q: np.quantile(k, q / 100)) for q in (50, 90, 99)] + [("largest", np.max)]:
        say(f"  {name:<30}" + "".join(f"{f(k):>11.2e}" for k in kls))
    n_full, e = lost(paths, h, [a] + others, kls)
    share = max((x - s) / n_full for x, s, _ in e) / np.mean([k.mean() for k in kls[1:]])
    say(f"  kept too little? the {h['k']} tokens kept a position miss {100 * share:.3f} % of the noise's mean KL" + ("" if share < 0.05 else "   TOO MUCH: raise k in the texts' file"))
    out = {}
    head = f"{'positions':>10}" + "".join(f"{'mean ' + n:>11}" for n in names) + f"{'b / c':>8}" + "".join(f"{'50 % ' + n:>11}" for n in names) + f"{'b / c':>8}"

    def line(name, w):
        half = [np.median(k[w]) for k in kls]
        say(f"  {name:<30}{w.sum():>10}" + "".join(f"{k[w].mean():>11.2e}" for k in kls) + f"{times(kls[0][w].mean(), noise[w].mean()):>8}" + "".join(f"{v:>11.2e}" for v in half) + f"{times(half[0], np.mean(half[1:])):>8}")
        out[name] = [float(k[w].mean()) for k in kls]

    say(f"\n{'kind of row':<32}" + head)
    for name, w in y.groups.items():
        line(name, w)
    say(f"\n{'read':<32}" + head)
    for i, name in enumerate(y.names):
        line(f"{name} ({y.length[i]}" + (f" from {y.start[i]})" if y.start[i] else ")"), y.text == i)
    say(f"\nthe likeliest token{'':<14}{'same as a':>10}{'others':>8}")
    for x, name in zip(others, names):
        f = (x["m"]["top"][:, 0] != m["top"][:, 0]).sum()
        say(f"  {name:<31}{100 * (1 - f / len(a)):>9.2f} %{f:>7}")
    la = m["target_lp"].astype(float)
    say(f"the text's log likelihood a token: a {la.mean():.5f}; " + "; ".join(f"{n} {v.mean() - la.mean():+.5f}" for n, v in zip(names, lls)))
    say("\nb's 12 worst positions\n  read                          row    KL b     KL c   a's best  b's best    next")
    for i in np.argsort(-kls[0])[:12]:
        say(f"  {y.names[y.text[i]]:<24}{('window ' if y.j[i] < WINDOW else 'decode ') + str(y.j[i] if y.j[i] < WINDOW else y.j[i] - WINDOW):>12}{kls[0][i]:>9.2e}{noise[i]:>9.2e}{m['top'][i, 0]:>10}{others[0]['m']['top'][i, 0]:>10}{m['target'][i]:>8}")
    if len(kls) > 2:
        n = np.bincount(y.family[y.text])
        d = np.diff([np.bincount(y.family[y.text], weights=np.log(k + 1e-6 * noise.mean())) / n for k in kls[1:3]], axis=0)[0]
        say(f"\na family's log KL differs between the nudged runs by {d.std() / math.sqrt(2):.2f} (the --power tables: 0 and 0.3 'states differ')")
        out["family spread"] = float(d.std() / math.sqrt(2))
    v, lo, hi = ratio(kls[0], noise, y.family[y.text])
    word, got, adjusted, bad = answer(kls, lls, y)
    say(f"\nb's mean KL / the nudged runs': {v:.3f}, 95 % interval {lo:.3f} to {hi:.3f} (whole families drawn again)")
    say(f"is b worse than one more rounding?{'':<20}{'value':>10}{'p':>10}   p for all")
    for k, (value, p) in got.items():
        say(f"  {k:<50}{value:>12.3e}{p:>10.4f}{adjusted[k]:>10.4f}" + ("   <--" if k in bad else ""))
    thin = [f"{q}: could not be asked" for q in unasked(got, QUESTIONS)]
    if len(y.families) < MIN_FAMILIES or len(m) < MIN_POSITIONS:
        thin.append(f"{len(y.families)} families and {len(m)} positions, at least {MIN_FAMILIES} and {MIN_POSITIONS} are needed")
    if share >= 0.05:
        thin.append("too few tokens kept a position: raise k in the texts' file")
    control = None
    if len(kls) > 2:
        control, why = two_sided(kls[1:], lls[1:], names[1:], lambda k, v, alpha: answer(k, v, y, alpha=alpha))
        say(f"control, each of {', '.join(names[1:])} against the others: {control}" + (f" ({', '.join(why)}): THE TEST ITSELF IS NOT TO BE TRUSTED HERE" if why else ""))
        out["control"] = control
    if word == "SAME" and kls[0].max() > 10 * max(k.max() for k in kls[1:]):
        word, bad = "LOOK", ["single positions far past anything the nudge did: too few for a test, see the worst ones"]
    word, bad = settled(word, bad, control, thin)
    say(f"\nANSWER: {word}" + {"SAME": f": b is not told from a rounding; the interval ends at {hi:.2f} times the rounding's mean KL", "DIFFERENT": f": b differs from a more than a rounding does: {', '.join(bad)}", "LOOK": f": {bad[0] if bad else ''}", "NOT ENOUGH": f" to say SAME: {'; '.join(bad)}"}[word])
    out |= dict(answer=word, why=bad, ratio=[float(v), float(lo), float(hi)], mean=[float(k.mean()) for k in kls], p={k: p for k, (_, p) in got.items()})
    return word, out


# ---- how small an excess it finds, and made-up runs ----

FAULTS = {
    "everywhere": lambda y: np.ones(len(y.text)),
    "one kind of text": lambda y: y.groups["text: code"].astype(float),
    "after resumes only": lambda y: y.groups["resumed"].astype(float),
    "window's chunk rows past 1,536": lambda y: ((y.j < WINDOW) & ((y.length[y.text] - WINDOW + y.j) % CHUNK >= 1536)).astype(float),
    "growing with the length": lambda y: np.log2(y.length / y.length.min())[y.text] / np.log2(y.length.max() / y.length.min()),
    "the long prompt's family": lambda y: (y.family == y.families.index("long"))[y.text].astype(float),
}


def dealt(rng, pool, y, tau):
    """Three runs' KLs and likelihoods for the texts' positions: for every read a piece of the real ones, for every family
    the runs in another order and each run's all a little larger or smaller (tau: the state's error, shared by the family)."""
    k, l, at = pool
    n = np.bincount(y.text)
    pick = np.concatenate([np.arange(c) + rng.integers(k.shape[1] - c) for c in n])
    order = np.argsort(rng.random((len(y.families), 3)), axis=1)[y.family[y.text]].T
    shift = np.exp(tau * rng.normal(size=(3, len(y.families))))[:, y.family[y.text]]
    return k[order, pick] * shift, l[order, pick]


def power(texts, paths, trials):
    y = Layout(json.load(open(texts))["texts"])
    a = load(paths[0])[1]
    runs = [load(p)[1] for p in paths[1:]]
    pool = np.stack([kl(a, x) for x in runs]), np.stack([x["m"]["target_lp"].astype(float) - a["m"]["target_lp"] for x in runs]), None
    print(f"{texts}: {len(y.text)} positions, {len(y.names)} reads, {len(y.families)} families; {trials} trials a cell; share called DIFFERENT")
    sizes = (1, 1.25, 1.5, 2, 3, 5, 10)
    print(f"{'the KL is this many times larger':<42}" + "".join(f"{s:>7g}" for s in sizes))
    for tau in (0.0, 0.3):
        for name, where in FAULTS.items():
            w = where(y)
            cells = []
            for s in sizes:
                if s == 1 and name != "everywhere":
                    cells.append("      -")
                    continue
                rng, hit = np.random.default_rng(int(1000 * s)), 0
                for _ in range(trials * (5 if s == 1 else 1)):
                    k, l = dealt(rng, pool, y, tau)
                    k[0] *= s ** w
                    hit += answer(k, l, y, 2000)[0] != "SAME"
                cells.append(f"{100 * hit / (trials * (5 if s == 1 else 1)):>6.1f}%")
            print(f"  {name + (', states differ' if tau else ''):<40}" + "".join(cells), flush=True)


def fake_texts():
    out = []
    for i in range(24):
        n = (1100, 1900, 3500, 1300, 5800, 1700, 2350, 1500)[i % 8] + i
        out.append(dict(name=f"r{i}", kind=("code", "english", "french")[i % 3], family=f"r{i}", prompt=[0] * n, tokens=[0] * 41, **{"from": 0}))
    out.append(dict(name="long", kind="novel", family="long", prompt=[0] * 60000, tokens=[0] * 101, **{"from": 0}))
    for i in range(3):
        out.append(dict(name=f"branch-{i}", kind="novel", family="long", prompt=[0] * (59392 + 1300), tokens=[0] * 41, **{"from": 59392 - 0}))
    return out


def made(kind, seed, vocab=400):
    """Logits of a, b, c1, c2: every position its own sharpness and sensitivity; an error of the row and one of the read's state."""
    rng = np.random.default_rng(seed)
    texts = fake_texts()
    y = Layout(texts)
    n = len(y.text)
    m = np.zeros(n, base.META)
    m["text"], m["j"], m["resumed"], m["rows"] = y.text, y.j, y.start[y.text], 16
    a = rng.normal(size=(n, vocab)) * rng.uniform(1, 4, (n, 1)) - 3 * np.log1p(np.arange(vocab)) + rng.exponential(6, (n, 1)) * (np.arange(vocab) == 0)
    p = np.exp(base.logsoftmax(a))
    m["target"] = (p.cumsum(1) > rng.random((n, 1))).argmax(1).clip(0, vocab - 1)
    size = 0.03 * np.exp(rng.normal(0, 0.7, (n, 1)))

    def nudged():
        state = rng.normal(size=(len(y.families), vocab))[y.family[y.text]]
        more = np.exp(0.12 * rng.normal(size=(len(y.families), 1)))[y.family[y.text]]
        return size * more * (0.85 * rng.normal(size=(n, vocab)) + 0.5 * state)

    b, c1, c2 = nudged(), nudged(), nudged()
    f = {"layer": ("everywhere", 1.45), "late rows": ("window's chunk rows past 1,536", 2.6), "drift": ("growing with the length", 3.2), "long only": ("the long prompt's family", 3), "smaller": ("everywhere", 0.6), "equal": ("everywhere", 0)}.get(kind)
    if f:
        b *= (f[1] ** FAULTS[f[0]](y))[:, None]
    if kind == "short ones equal":
        b *= (y.length[y.text] >= 2048)[:, None]
    if kind == "rare":
        b[[50, 51, 900]] += 8 * rng.normal(size=(3, vocab))
    return [np.float32(x) for x in (a, a + b, a + c1, a + c2)], m, texts, y


def selftest(trials):
    import contextlib
    import io
    import os
    import tempfile

    from selftest import write
    bad = 0

    def check(name, ok, text=""):
        nonlocal bad
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}" + (f": {text}" if text else ""), flush=True)

    for t, df, want in ((2.0, 10, 0.036694), (3.5, 33, 0.000680), (0.5, 12, 0.313063), (-1.0, 5, 0.818391)):
        check(f"Student's t, {t} with {df}", abs(t_tail(t, df) - want) < 1e-5, f"{t_tail(t, df):.6f}")
    with tempfile.TemporaryDirectory() as d:
        paths, tj = [os.path.join(d, x) for x in ("a", "b", "c1", "c2")], os.path.join(d, "t.json")

        def files(kind, seed, hurt=None, reads=None, rows=None, k=64, hows=("-", "-", "0", "1")):
            runs, m, texts, _ = made(kind, seed)
            runs, m = [r[:rows] for r in runs], m[:rows]
            body = json.dumps(dict(texts=texts[:reads])).encode()
            with open(tj, "wb") as f:
                f.write(body)
            sha = hashlib.sha256(body).hexdigest()
            for i, (p, r) in enumerate(zip(paths, runs)):
                mm = m.copy()
                if hurt and i == 1:
                    hurt(mm)
                write(p, r, mm, sha, k, 61, paths[0] if i else None, hows[i], WINDOW)

        for kind, want in (("noise", "SAME"), ("smaller", "SAME"), ("equal", "SAME"), ("layer", "DIFFERENT"), ("late rows", "DIFFERENT"), ("drift", "DIFFERENT"), ("long only", "DIFFERENT"), ("rare", "LOOK"), ("short ones equal", "SAME")):
            files(kind, 5)
            with contextlib.redirect_stdout(io.StringIO()):
                word, o = report(paths, tj)
            check(kind, (word == want or kind == "rare" and word == "DIFFERENT") and o["control"] == "SAME", f"{word} {o['why']} ratio {o['ratio'][0]:.2f}")

        for reads, want in ((1, "could not be asked"), (7, "7 families")):
            files("noise", 5, None, reads, reads * (WINDOW + 40))
            with contextlib.redirect_stdout(io.StringIO()):
                word, o = report(paths, tj)
            check(f"{reads} prompts are too few", word == "NOT ENOUGH" and want in "; ".join(o["why"]), "; ".join(o["why"]))

        files("noise", 5, k=2)
        with contextlib.redirect_stdout(io.StringIO()):
            word, o = report(paths, tj)
        check("too few tokens kept", word == "NOT ENOUGH" and "too few tokens kept" in "; ".join(o["why"]), "; ".join(o["why"]))
        # a control that is worse than the other: found in whichever place it stands
        runs, m, texts, _ = made("layer", 5)
        for order in ((2, 1), (1, 2)):
            files("noise", 5)
            sha = load(paths[0])[0]["texts_sha256"]
            for p, r, how in zip(paths, (runs[0], runs[3], runs[order[0]], runs[order[1]]), ("-", "-", "0", "1")):
                write(p, r, m, sha, 64, 61, None if p == paths[0] else paths[0], how, WINDOW)
            with contextlib.redirect_stdout(io.StringIO()):
                word, o = report(paths, tj)
            check(f"the worse control as c{order.index(1) + 1}", o["control"] == "DIFFERENT" and word != "SAME", word)
        for name, hows, want in (("two controls of one seed", ("-", "-", "1", "1"), "the same nudge"), ("an A that was nudged", ("0", "-", "1", "2"), "is no A")):
            files("noise", 5, hows=hows)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    report(paths, tj)
                check(name, False)
            except Broken as err:
                check(name, want in str(err), str(err).replace(d, ""))
        level = Layout([dict(name=f"{f}{n}", kind="x", family=f"f{f}", prompt=[0] * n, tokens=[0] * 41, **{"from": 0}) for f in range(8) for n in (1000, 4000)])
        k = np.exp(np.random.default_rng(1).normal(-8, 1, (3, len(level.text))))
        got = questions(k, k, level, draws=200)
        check("a growth that every family cancels out is not asked for", "growth with the prompt's length" not in got and "sum" in got)

        def other_state(m):
            m["resumed"][:200] = 2048
        files("noise", 6, other_state)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                report(paths, tj)
            check("another kept state", False)
        except Broken as err:
            check("another kept state", True, str(err).replace(d, ""))
    # many trials on the KLs themselves: noise with the real one's kind of tail and a state's error the family shares
    y = Layout(fake_texts())
    n = len(y.text)
    found = {}
    for kind, size, tau in (("noise", 1, 0.0), ("noise, states differ", 1, 0.3), ("everywhere", 2, 0.3), ("window's chunk rows past 1,536", 5, 0.3), ("growing with the length", 8, 0.3), ("the long prompt's family", 8, 0.3)):
        hit = 0
        rng = np.random.default_rng(7)
        for _ in range(trials):
            level = np.exp(rng.normal(-8, 1.6, n))
            k = level * np.exp(rng.normal(0, 0.8, (3, n))) * np.exp(tau * rng.normal(size=(3, len(y.families))))[:, y.family[y.text]]
            k[0] *= size ** (FAULTS[kind](y) if kind in FAULTS else 1)
            hit += answer(k, rng.normal(size=(3, n)) * np.sqrt(2 * k), y, 2000)[0] != "SAME"
        found[kind] = hit
    if trials:
        for kind in ("noise", "noise, states differ"):  # (1 % is meant)
            check(f"false alarms, {kind}", found[kind] <= 2 + 0.03 * trials, f"{found[kind]} of {trials}")
        for kind in list(found)[2:]:
            check(f"found, {kind}", found[kind] >= 0.8 * trials, f"{found[kind]} of {trials}")
    return bad


if __name__ == "__main__":
    if sys.argv[1:2] == ["--selftest"]:
        sys.exit(selftest(int(sys.argv[2]) if len(sys.argv) > 2 else 200) > 0)
    u = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    u.add_argument("runs", nargs=4, metavar="A B C1 C2")
    u.add_argument("--texts")
    u.add_argument("--power")
    u.add_argument("--trials", type=int, default=200)
    u.add_argument("--json")
    o = u.parse_args()
    if o.power:
        power(o.power, o.runs, o.trials)
        sys.exit(0)
    if not o.texts:
        u.error("--texts is needed")
    try:
        word, out = report(o.runs, o.texts)
    except (Broken, OSError) as err:
        print(f"\nANSWER: BROKEN: {err}")
        sys.exit(EXIT["BROKEN"])
    if o.json:
        json.dump(out, open(o.json, "w"), indent=1)
    sys.exit(EXIT[word])
