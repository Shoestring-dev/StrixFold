"""kl.py's own test (kl.py --selftest): made-up runs whose answer is known, and files with one thing wrong in them."""
import json
import os

import numpy as np

import kl
from kl import FORMAT, HEAD, META, Broken, answer, crc, kl_terms, load, logsoftmax, lost, report, sequence, settled, tv


def write(path, logits, meta, texts, k, full_every, a=None, how="", window=0):
    """An OUT file from whole logits (a: the file of A it goes by, how: its nudge), as forced.zig makes it (its own tests hold the Zig side to the same layout)."""
    lp = logsoftmax(logits)
    head, first = load(a) if a else (None, None)
    ref = first["ids"] if a else None
    ids = np.lexsort((np.broadcast_to(np.arange(lp.shape[1]), lp.shape), -logits), axis=1)[:, :k] if ref is None else ref
    n = len(lp)
    r = np.zeros(n, np.dtype([("m", META)] + ([("ids", "<u4", k)] if ref is None else []) + [("lp", "<f4", k)]))
    r["m"] = meta
    r["m"]["done"] = 1
    r["m"]["ids"] = crc(ids)
    r["lp"] = np.take_along_axis(lp, ids.astype(int), 1)
    if ref is None:
        r["ids"] = ids
    p = np.exp(lp)
    np.put_along_axis(p, ids.astype(int), 0, 1)
    r["m"]["rest"] = p.sum(1)
    best = np.argsort(-logits, axis=1, kind="stable")[:, :2]
    r["m"]["top"], r["m"]["top_lp"] = best, np.take_along_axis(lp, best, 1)
    r["m"]["target_lp"] = lp[np.arange(n), meta["target"]]
    run = os.urandom(16).hex()
    line = json.dumps(dict(forced=FORMAT, run=run, a=head["run"] if a else run, how=how, texts_sha256=texts, sequence=sequence(meta), records=n, k=k, vocab=lp.shape[1], full_every=full_every, window=window, ref=ref is not None)).encode().ljust(HEAD - 1) + b"\n"
    for name, x in ((path, r), (path + ".full", logits[::full_every].astype("<f4"))):
        with open(name, "wb") as f:
            f.write(line)
            x.tofile(f)


def made(kind, seed, n=(500, 700, 300, 300, 200), vocab=600):
    """Logits of A, B and two nudged runs: every position its own sharpness and its own sensitivity, an error that lasts from
    position to position in part (the state's), in windows of 16, 8, 4 and 1 rows."""
    rng = np.random.default_rng(seed)
    total = sum(n)
    m = np.zeros(total, META)
    at = 0
    for t, c in enumerate(n):
        j = rnd = 0
        while j < c:
            w = min((16, 8, 16, 1, 4)[rnd % 5], c - j)
            s = slice(at + j, at + j + w)
            m["text"][s], m["j"][s], m["round"][s], m["rows"][s], m["width"][s] = t, np.arange(j, j + w), 1000 * t + rnd, w, w
            m["row"][s] = m["at"][s] = np.arange(w)
            j, rnd = j + w, rnd + 1
        at += c
    a = rng.normal(size=(total, vocab)) * rng.uniform(1, 4, (total, 1)) - 3 * np.log1p(np.arange(vocab)) + rng.exponential(6, (total, 1)) * (np.arange(vocab) == 0)
    p = np.exp(logsoftmax(a))
    m["target"] = (p.cumsum(1) > rng.random((total, 1))).argmax(1)
    m["ms"] = 30 + 5 * m["rows"]
    size = 0.03 * np.exp(rng.normal(0, 0.7, (total, 1)))

    def nudged():
        own = rng.normal(size=(total, vocab))
        kept = rng.normal(size=(total // 40 + 2, vocab))
        w = (np.arange(total) % 40 / 40)[:, None]
        i = np.arange(total) // 40
        return size * (0.8 * own + 0.6 * ((1 - w) * kept[i] + w * kept[i + 1]))

    b, c1, c2 = nudged(), nudged(), nudged()
    if kind == "larger":
        b *= 1.4
    if kind == "smaller":
        b *= 0.6
    if kind == "drift":
        b *= (0.7 + 1.1 * m["j"] / np.array(n)[m["text"]])[:, None]
    if kind == "row":
        b[m["row"] >= 12] *= 2.2
    if kind == "one text":
        b[m["text"] == 1] *= 1.8
    if kind == "likelihood":  # a small push away from what the text says, hardly larger as a distance
        b[np.arange(total), m["target"]] -= 0.03
    if kind == "rare":
        b[[50, 51, 900]] += 8 * rng.normal(size=(3, vocab))
    if kind == "equal":
        b *= 0
    return [np.float32(x) for x in (a, a + b, a + c1, a + c2)], m


def selftest(trials):
    import contextlib
    import io
    import shutil
    import tempfile
    bad = 0

    def check(name, ok, text=""):
        nonlocal bad
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}" + (f": {text}" if text else ""), flush=True)

    with tempfile.TemporaryDirectory() as d:
        paths = [os.path.join(d, x) for x in ("a", "b", "c1", "c2")]

        def files(kind, seed, n=None, k=64):
            runs, m = made(kind, seed, *([n] if n else []))
            for p, r, how in zip(paths, runs, ("", "", "nudge=2/0", "nudge=2/1")):
                write(p, r, m, "x", k, 61, None if p == paths[0] else paths[0], how)
            return runs

        for kind, want in (("noise", "SAME"), ("smaller", "SAME"), ("equal", "SAME"), ("larger", "DIFFERENT"), ("drift", "DIFFERENT"), ("row", "DIFFERENT"), ("one text", "DIFFERENT"), ("likelihood", "DIFFERENT"), ("rare", "LOOK")):
            files(kind, 5)  # (one seed: chance makes a harmless run DIFFERENT once in a hundred; the trials below count it)
            with contextlib.redirect_stdout(io.StringIO()):
                word, o = report(paths)
            check(kind, (word == want or kind == "rare" and word == "DIFFERENT") and o["control"] == "SAME", f"{word} {o['why']} ratio {o['ratio'][0]:.2f}")
        runs = files("noise", 12)
        h, a = load(paths[0])
        x = load(paths[1])[1]
        la, lb = logsoftmax(runs[0]), logsoftmax(runs[1])
        exact = (np.exp(la) * (la - lb)).sum(1)
        stored = kl.kl(a, x)
        # (float32 log chances: a floor of about 1e-13 nats)
        check("the stored KL is the exact one's lower bound", (stored <= exact + 1e-9).all() and (stored >= -1e-12).all(), f"loses {100 * (1 - stored.sum() / exact.sum()):.2f} % with k = 64 of 600")
        check("total variation too", (tv(a, x) <= 0.5 * np.abs(np.exp(la) - np.exp(lb)).sum(1) + 1e-6).all())
        n, e = lost(paths[:2], h, [a, x], [stored])
        check("what is lost, measured on the whole logits", n == 33 and abs(e[0][0] - exact[::61].sum()) < 1e-6 and abs(e[0][1] - stored[::61].sum()) < 1e-12)
        write(paths[0], runs[0], a["m"], "x", 600, 61)
        write(paths[1], runs[1], a["m"], "x", 600, 61, paths[0])
        full = kl.kl(load(paths[0])[1], load(paths[1])[1])
        check("every token kept: the exact KL", np.abs(full - exact).max() < 1e-7, f"off by at most {np.abs(full - exact).max():.1e}")
        # two finite log chances far apart, and near ones
        far = kl_terms(np.array([-1200.0, -200.0, -0.5]), np.array([-200.0, -1200.0, -0.5 - 1e-9]))
        check("a term of chances far apart", np.isfinite(far).all() and abs(far[0] / np.exp(-200.0) - 1) < 1e-9 and 0 < far[2] < 1e-17, str(far))

        def broken(name, want, hurt=None, options=()):
            """A run of pure noise, one thing in its files wrong: never an answer."""
            files("noise", 13)
            if hurt:
                hurt()
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    word, _ = report(paths, *options)
                check(name, False, f"the answer was {word}")
            except Broken as err:
                check(name, want in str(err), str(err).replace(d, ""))

        def record(field, value, which=1):
            def f():
                r = load(paths[which])[1]
                (r if field in ("ids", "lp") else r["m"])[field][5] = value
                rewrite(paths[which], r)
            return f

        def rewrite(path, r):
            with open(path, "r+b") as f:
                f.seek(HEAD)
                r.tofile(f)

        def cut(path, by):
            return lambda: os.truncate(path, os.path.getsize(path) + by)

        def sidecar(by, at=5):
            v = np.memmap(paths[2] + ".full", "<f4", "r+", HEAD)
            v[at] += by
            v.flush()

        def renamed():
            with open(paths[1] + ".full", "r+b") as f:
                line = f.read(HEAD).replace(load(paths[1])[0]["run"].encode(), b"0" * 32)
                f.seek(0)
                f.write(line)

        def relabelled():
            for p in paths:  # (in every file alike, so that they agree with each other)
                r = load(p)[1]
                r["m"]["j"][5] = 6
                rewrite(p, r)

        def control(run, how):
            """c2 made anew, of that run's logits."""
            def f():
                runs, m = made("noise", 13)
                write(paths[3], runs[run], m, "x", 64, 61, paths[0], how)
            return f

        def another_a():
            """A made again: other logits at one position whose whole logits are not kept, the same tokens in the same order."""
            runs, m = made("noise", 13)
            runs[0][5, load(paths[0])[1]["ids"][5][0]] += 0.5
            write(paths[0], runs[0], m, "x", 64, 61)

        def full_nan():
            sidecar(np.nan, 700)

        def swapped():
            r = load(paths[0])[1]
            r["ids"][5][[0, 1]], r["lp"][5][[0, 1]] = r["ids"][5][[1, 0]], r["lp"][5][[1, 0]]
            r["m"]["ids"] = crc(r["ids"])
            rewrite(paths[0], r)

        broken("a position never written", "never written", record("done", 0))
        broken("a logit that is not finite", "not finite", record("done", 2))
        broken("an unknown mark", "unknown mark", record("done", 3))
        broken("a chance that is NaN", "a chance that is none", record("lp", np.nan))
        broken("a file that is cut short", "bytes, not the", cut(paths[1], -4))
        broken("a file that is too long", "bytes, not the", cut(paths[1], 4))
        broken("a log chance over 0", "a chance that is none", record("lp", np.r_[1, np.full(63, -9)]))
        broken("the next word's log chance over 0", "a chance that is none", record("target_lp", 1))
        broken("chances of more than 1 together", "a chance that is none", record("lp", -1))
        broken("a likeliest token past the vocabulary", "past the vocabulary", record("top", 600))
        broken("a position under another number, in all files", "each once and in their order", relabelled)
        broken("two controls of one seed", "the same nudge", control(3, "nudge=2/0"))
        broken("two controls with the same values", "equal in every value", control(2, "nudge=2/1"))
        broken("a control that was not nudged", "no nudged run", control(3, ""))
        broken("a changed value in the whole logits", "not of the same run", lambda: sidecar(1))
        broken("the whole logits of a run with the same values", "another first line", renamed)
        broken("another A with the same tokens", "another run than this A", another_a)
        broken("whole logits cut short", "bytes, not the", cut(paths[1] + ".full", -4))
        broken("a NaN in the whole logits", "not finite", full_nan)
        broken("another run's whole logits", "not of the same run", lambda: shutil.copy(paths[2] + ".full", paths[1] + ".full"))
        broken("a token twice", "twice the same", record("ids", 7, 0))
        broken("another A, two of its tokens in another order", "another run than this A", swapped)
        texts = os.path.join(d, "texts.json")
        open(texts, "w").write("{}")
        broken("another texts' file", "not the file", options=(texts,))

        def thin(name, want, n, some=slice(None), kind="noise", k=64):
            """Too little to say SAME of a harmless run."""
            files(kind, 5, n, k)
            with contextlib.redirect_stdout(io.StringIO()):
                word, o = report(paths[some])
            check(name, word == "NOT ENOUGH" and want in "; ".join(o["why"]), f"{word}: {'; '.join(o['why'])}")

        thin("one position", "1 texts and 1 positions", (1,))
        thin("too few texts", "3 texts", (700, 700, 600))
        thin("too few positions", "1000 positions", (200,) * 5)
        thin("one nudged run", "two are needed", (500, 700, 300, 300, 200), slice(3))
        thin("too few tokens kept", "too few tokens kept", None, k=2)
        # a control that is worse than the other: found in whichever place it stands
        for order in ((2, 1), (1, 2)):
            runs, m = made("larger", 5)
            write(paths[0], runs[0], m, "x", 64, 61)
            for p, r, how in zip(paths[1:], (runs[3], runs[order[0]], runs[order[1]]), ("", "nudge=2/0", "nudge=2/1")):
                write(p, r, m, "x", 64, 61, paths[0], how)
            with contextlib.redirect_stdout(io.StringIO()):
                word, o = report(paths)
            check(f"the worse control as c{order.index(1) + 1}", o["control"] == "DIFFERENT" and word in ("NOT ENOUGH", "DIFFERENT"), word)
    check("a control that says DIFFERENT is no SAME", settled("SAME", [], "DIFFERENT", [])[0] == "NOT ENOUGH" and settled("LOOK", ["x"], "DIFFERENT", [])[0] == "NOT ENOUGH")
    check("a difference stays one", settled("DIFFERENT", ["x"], "SAME", ["thin"]) == ("DIFFERENT", ["x"]))
    false = 0
    for t in range(trials):
        runs, m = made("noise", 1000 + t)
        la = [logsoftmax(r) for r in runs]
        kls = [kl_terms(la[0], x).sum(1) for x in la[1:]]
        lls = [x[np.arange(len(m)), m["target"]] for x in la[1:]]
        false += answer(kls, lls, m)[0] != "SAME"
    if trials:
        # (1 % is meant; more than 3 % + 2 would be a test that cries wolf)
        check(f"false alarms in {trials} runs of pure noise", false <= 2 + 0.03 * trials, str(false))
    return bad
