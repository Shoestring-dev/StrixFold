#!/usr/bin/env python3
"""strixfold calibrate: what does a round cost on these boxes, and does ROUND_MS say so? (docs/CALIBRATE.md)"""
import argparse
import hashlib
import json
import os
import random
import secrets
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calib import conf, judge, live, policy  # noqa: E402
from calib.conf import Refused  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SHARE = {1: 0.4, 2: 0.2, 3: 0.2, 4: 0.2}   # time spent with n streams, unless --share says otherwise; all alike on a server for more
START_S, DOWN_S, WARM_S, READ, SPEED = 110, 20, 8, 1100, {1: 50, 2: 70, 3: 75, 4: 75}  # for the estimate: a pair's usual, rounded down
TOKENS = {1: 380, 2: 330, 3: 330, 4: 330}


USAGE = """What does a round cost on these boxes, and does ROUND_MS say so?

  ./strixfold calibrate                              the plan and how long it takes; starts nothing
  ./strixfold calibrate --quick --run                one server start; your own server must be stopped
  ./strixfold calibrate --full --run                 five starts: also how much starts differ
  ./strixfold calibrate --offline measurements.json  analyse a saved measurement again
  ./strixfold calibrate --compare serve.conf         look a table over without measuring
  ./strixfold calibrate --cleanup RUN                end what an interrupted run left

It never writes serve.conf: the result is a snippet to paste. docs/CALIBRATE.md has the rest.
Exit status: 0 done, 1 refused, failed or stopped early, 2 wrong usage, 4 measured but too unreliable for a table."""


def say(text):
    print(text, file=sys.stderr, flush=True)


def groups(streams, contexts, reps, seed, texts=0):
    """One start's request groups, shuffled; texts: which set, as a text moves a round's cost by a few %."""
    out = []
    for c in contexts:
        for n in range(1, streams + 1):
            for r in range(reps * (2 if n == 1 else 1)):
                out.append({"name": f"{n}x{c or 'short'}-{r + 1}", "streams": n, "context": c, "tokens": TOKENS.get(n, 330), "seed": 100000 * texts + 1000 * n + 10 * r + 1, "task": r * n, "texts": texts})
    random.Random(seed).shuffle(out)
    return out


def plan(a, c):
    """The server starts of a calibration, in random order, with their requests and deadlines."""
    rows, streams = conf.number(c, "ROUND_ROWS", 16), max(1, conf.number(c, "STREAMS", 1))
    streams = min(streams, a.streams or 8)
    if not 16 <= rows <= conf.MOST_ROWS:
        raise Refused(f"ROUND_ROWS={rows}: the engine takes 16 to {conf.MOST_ROWS}")
    if streams > rows:
        raise Refused(f"{streams} streams do not fit a round of {rows} rows")
    try:
        contexts = [0 if x == "short" else int(x) for x in a.contexts.split(",")]
    except ValueError:
        raise Refused("--contexts takes short and numbers of tokens, e.g. short,60000")
    if not 1024 <= a.port <= 65535:
        raise Refused("--port takes 1024 to 65535")
    most = conf.number(c, "CONTEXT", 8192)
    pool = conf.number(c, "POOL", most)   # all streams together (serve_lib.sh); CONTEXT is one stream's
    if pool < most:
        raise Refused(f"POOL={pool} is below CONTEXT={most}: the kit refuses that")
    for x in contexts:
        if x != 0 and not 1000 <= x <= 0.9 * min(most, pool / streams):
            raise Refused(f"a context of {x} tokens for {streams} streams does not fit CONTEXT={most}, POOL={pool}; use fewer streams or a shorter one")
    forced = [None] if a.mode == "quick" else [None, None, None, 2, 5]
    if rows // 2 < 6:
        forced = [f for f in forced if f != 5]
    rng, starts = random.Random(a.seed), []
    rng.shuffle(forced)
    sets = {None: 0, 2: 0, 5: 1}   # the next free start's set of texts; a forced start repeats a free one's, so that only the widths differ
    for i, k in enumerate(forced):
        g = groups(streams, contexts, 2 if k is None else 1, a.seed + i, sets[k])
        warm = [{"name": "warm", "streams": streams, "context": 0, "tokens": 64, "seed": 1, "texts": sets[k]}] + [{"name": "warm", "streams": 1, "context": x, "tokens": 16, "seed": 1, "texts": sets[k]} for x in contexts if x]
        s = {"id": f"s{i + 1}" + ("" if k is None else f"-k{k}"), "forced": k, "groups": g, "warm": warm, "table": live.explore(rows)}
        s["measure_s"] = round(sum(x["streams"] * x["tokens"] / SPEED.get(x["streams"], 75) + 1.5 for x in g) + WARM_S + sum(x / READ for x in contexts))
        s["deadline_s"] = 3 * s["measure_s"] + 120
        starts.append(s)
        if k is None:
            sets[None] += 1
    return {"mode": a.mode, "seed": a.seed, "port": a.port, "streams": streams, "contexts": contexts, "rows": rows, "starts": starts,
            "estimate_s": sum(START_S + DOWN_S + s["measure_s"] for s in starts)}


def show_plan(p, c):
    print(f"A {p['mode']} calibration: {len(p['starts'])} server start{'s' if len(p['starts']) > 1 else ''}, about {round(p['estimate_s'] / 60 + 0.5)} minutes in all.")
    print(f"  rounds of up to {p['rows']} rows, {'1 stream' if p['streams'] == 1 else '1 to ' + str(p['streams']) + ' streams'}, contexts: {', '.join(str(x) if x else 'short' for x in p['contexts'])}")
    for s in p["starts"]:
        print(f"  {s['id']:6} {'the drafts choose the widths' if s['forced'] is None else str(s['forced']) + ' drafts a stream, as far as the rows reach'}: {len(s['groups'])} request groups, about {s['measure_s']} s of measuring")
    print(f"  the test server listens on 127.0.0.1:{p['port']} of {c.get('RANK0_HOST') or 'the first box'}")
    if p["streams"] == 1:
        print("  STREAMS=1: only single chats are measured; the wider half of the table will be an extension of the line")
    print("Your own server must be stopped for that time, and you stop and start it yourself. Add --run to go ahead.")


def unseen(r, rows):
    """How a width without measured rounds got its price."""
    return "interpolated" if r["measured_widths"][0] < rows < r["measured_widths"][-1] else "extrapolated"


def report(r, doc, name="current"):
    """The result for people."""
    out, rows = [], r["rows"]
    out.append(f"Measured: {sum(g['rounds'] for g in r['groups'])} rounds, {len(doc['starts'])} server start(s)")
    out.append(f"{'streams':>8} {'context':>8} {'rounds':>7} {'ms = base + row x rows':>24} {'spread':>7}")
    for g in r["groups"]:
        out.append(f"{g['streams']:8} {g['context']:>8} {g['rounds']:7} {g['base_ms']:12.1f} + {g['row_ms']:.2f} x rows {g['spread_ms']:7.1f}")
    if r["table"]:
        out += ["", "fitted = one smooth curve through the measured rounds of all stream counts; the engine learns each count's extra by itself"]
        out.append(f"{'rows':>5} {'rounds':>7} {name:>9} {'fitted':>9} {'90 % range':>17}")
        for i in range(rows):
            n = sum(g["widths"].get(i + 1, [0])[0] for g in r["groups"])
            out.append(f"{i + 1:5} {n:7} {r['current'][i]:9.2f} {r['table'][i]:9.2f} {r['low'][i]:8.2f} - {r['high'][i]:6.2f}{'' if n else '  ' + unseen(r, i + 1)}")
        out.append(f"A row costs {r['row_ms']:.2f} ms ({r['row_ms_90'][0]:.2f} - {r['row_ms_90'][1]:.2f}); the {name} table says {r['current_row_ms']:.2f}")
        out.append("  The 90 % ranges cover chance: rounds, texts and starts. An error that every start shares is not in them")
        if r.get("projected_gain_pct"):
            g = r["projected_gain_pct"]
            out.append("Projected decode speed against the " + name + " table: " + ", ".join(f"{'all' if k == 'all' else k + ' streams'} {v:+.2f} %" for k, v in g.items()) + "  (a replay of made-up drafts, not a speed test)")
            if r.get("projected_gain_other_drafts"):
                out.append("  with drafts that land less and more often: " + ", ".join(f"{v:+.2f} %" for v in r["projected_gain_other_drafts"]))
    if r["findings"]:
        out += [""] + [f"{ {'stop': 'STOP', 'warn': 'warning', 'note': 'note'}[k]}: {t}" for k, t in r["findings"]]
    out += ["", f"Result: {r['verdict'].upper()}: {r['why']}"]
    return "\n".join(out)


def snippet(r, doc):
    """The line for serve.conf, or None when the measurement does not say that it is worth a try."""
    if r["verdict"] != "try" or doc.get("complete") is not True:
        return None
    s = doc["server"]
    guess = [f"{i} ({unseen(r, i)})" for i in range(1, r["rows"] + 1) if i not in r["measured_widths"]]
    return (f"# strixfold calibrate {doc.get('created_utc', '')}: {len(doc['starts'])} start(s), commit {str(s.get('commit') or 'unknown')[:12]}. {r['verdict'].upper()}: {r['why']}\n"
            + (f"# Rows without a measured round: {', '.join(guess)}\n" if guess else "") +
            f"# Both boxes need the same serve.conf. Before: ROUND_MS={conf.dump(s['round_ms']) if rising(s['round_ms']) else ','.join(map(str, s['round_ms']))}\n"
            f"ROUND_MS={conf.dump(r['table'])}\n")


def rising(t):
    return all(b > a for a, b in zip(t, t[1:]))


def shares(text):
    try:
        out = {int(k): float(v) for k, v in (x.split(":") for x in text.split(","))}
    except ValueError:
        raise Refused("--share looks like 1:0.4,2:0.2,3:0.2,4:0.2")
    if not out or min(out) < 1 or not all(0 <= v < 1e9 for v in out.values()) or sum(out.values()) <= 0:
        raise Refused("--share needs stream counts from 1 and shares from 0")
    return out


def static(c, name, as_json):
    """What can be said of a conf's table without a measurement."""
    t, d = conf.current(c)
    rows = conf.number(c, "ROUND_ROWS", 16)
    if not 16 <= rows <= conf.MOST_ROWS:
        raise Refused(f"ROUND_ROWS={rows}: the engine takes 16 to {conf.MOST_ROWS}")
    if as_json:
        print(json.dumps({"schema": "strixfold-calibration-table/1", "round_ms": t, "draft_ms": d, "rows": rows, "used": conf.full(t, rows), "from_conf": bool(c.get("ROUND_MS")),
                          "covers_all_rows": len(t) >= rows, "rises": rising(t)}, indent=1))
        return
    print(f"{name}: ROUND_MS has {len(t)} entries for rounds of up to {rows} rows; DRAFT_MS={d:g}")
    if not c.get("ROUND_MS"):
        print("  ROUND_MS is not set: the engine uses its reference table, measured on NVIDIA GB10 boxes, not on yours")
    if len(t) < rows:
        print(f"  rows {len(t) + 1} to {rows} all cost what row {len(t)} does: the engine takes the widest rounds for free there")
    if not rising(t):
        print("  the prices do not rise with every row: some rows look free or better than free")
    if d:
        print("  DRAFT_MS only prices a chat's very first drafts; in all later rounds the drafter's time counts through ROUND_MS and what the engine learns")
    for k in ("FIX_K", "FROZEN_TIMING", "TRACE_ROUNDS"):
        if c.get(k) not in (None, "", "0"):
            print(f"  {k}={c[k]} is a measuring setting: leave it empty for serving")
    print(f"  {'rows':>4} {'ms':>8} {'a row more':>11}")
    for i, x in enumerate(conf.full(t, rows)):
        print(f"  {i + 1:4} {x:8.2f} {x - t[i - 1] if 0 < i < len(t) else 0:11.2f}")


def identity(text, c, table):
    t, d = conf.current(c)
    return {"config_sha256": hashlib.sha256(text.encode()).hexdigest(), "round_rows": conf.number(c, "ROUND_ROWS", 16), "streams": conf.number(c, "STREAMS", 1), "world": conf.number(c, "WORLD", 2),
            "round_ms": t, "draft_ms": d, "settings": {k: c[k] for k in conf.KEYS if k in c and k not in ("RANK0_HOST", "TP_STRIPE", "SERVE_HOST", "ROUND_MS")}}


def measure(a, text, c):
    p = plan(a, c)
    if a.attach:
        if not a.log:
            raise Refused("--attach needs --log, rank 0's log on its box")
        if not a.conf:
            raise Refused("--attach needs --conf, the serve.conf that server runs with: its ROUND_MS is what the result is compared with")
        if a.mode == "full":
            raise Refused("--attach measures the one server you started; use it with --quick")
    else:
        live.sources(c)
    if not a.run and not a.attach:
        if a.json:
            print(json.dumps(p, indent=1))
        else:
            show_plan(p, c)
        return None
    name = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + secrets.token_hex(2)
    out = a.out or os.path.join(os.path.expanduser("~"), "strixfold-calibration", name)
    os.makedirs(out, mode=0o700, exist_ok=False)
    doc = {"schema": judge.SCHEMA, "tool": 1, "created_utc": name, "mode": p["mode"], "seed": p["seed"], "server": {**identity(text, c, None), "planned_streams": p["streams"]}, "complete": False, "hardware": {}, "starts": []}
    if a.attach:
        s = p["starts"][0]
        doc["starts"].append(live.attach(a.attach, a.log, a.ssh, s, say))
        doc["attached"], doc["complete"] = True, doc["starts"][0]["ok"]
        live.save(doc, out)
        return doc, out
    say(f"about {round(p['estimate_s'] / 60 + 0.5)} minutes; Ctrl-C stops it and takes the test server down")
    r = live.Run(text, c, p, name, say, a.conf)
    live.apart(r.boxes)
    live.idle(r.boxes, conf.number(c, "PEAK_GIB", 101), a.port, say)
    doc["hardware"] = {f"rank{b}": r.boxes.call(b, "hardware") for b in (0, 1)}
    t = time.monotonic()
    try:
        r.all(doc, out)
    except (Refused, KeyboardInterrupt, subprocess.TimeoutExpired, OSError) as e:
        if not doc["starts"]:
            raise
        say(f"stopped early ({e}); {len(doc['starts'])} start(s) were kept")
        doc["complete"] = False
    doc["took_s"] = round(time.monotonic() - t)
    if r.left_behind:
        doc["complete"] = False
    live.save(doc, out)
    return doc, out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="strixfold calibrate", description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--quick", dest="mode", action="store_const", const="quick", help="one server start (the default)")
    mode.add_argument("--full", dest="mode", action="store_const", const="full", help="five starts, two of them with forced widths")
    ap.add_argument("--run", action="store_true", help="go ahead; without it only the plan is shown")
    ap.add_argument("--conf", help="the serve.conf to calibrate (default: TF_SERVE_CONF, else tools/dsv41-hip/serve.conf)")
    ap.add_argument("--contexts", default="short", help="comma list: short, or tokens of context, e.g. short,60000")
    ap.add_argument("--streams", type=int, choices=range(1, 9), help="measure up to this many streams (default: STREAMS, at most 8)")
    ap.add_argument("--share", default=None, help="your time with 1, 2, ... streams, e.g. 1:0.7,2:0.3 (weights the table)")
    ap.add_argument("--port", type=int, default=18090, help="the test server's port")
    ap.add_argument("--out", help="a new folder for the results (default: ~/strixfold-calibration/TIME)")
    ap.add_argument("--seed", type=int, default=1, help="the order of starts and requests")
    ap.add_argument("--attach", metavar="URL", help="measure this running test server; needs --log")
    ap.add_argument("--log", help="with --attach: rank 0's log on its box")
    ap.add_argument("--ssh", help="with --attach: the box the server runs on, when it is not this one")
    ap.add_argument("--offline", metavar="FILE", help="analyse a saved measurements.json")
    ap.add_argument("--compare", metavar="CONF", help="a conf whose ROUND_MS to judge")
    ap.add_argument("--cleanup", metavar="RUN", help="end whatever is left of an interrupted run (its name is its results folder's) on both boxes")
    ap.add_argument("--clean", action="store_true", help="remove the test folders of finished runs on both boxes; your results stay")
    ap.add_argument("--json", action="store_true", help="the result as JSON on stdout")
    ap.set_defaults(mode="quick")
    a = ap.parse_args(argv)
    try:
        return go(a)
    except Refused as e:
        say(f"strixfold calibrate: {e}")
    except KeyboardInterrupt:
        say("strixfold calibrate: stopped")
    except FileNotFoundError as e:
        say(f"strixfold calibrate: no file {e.filename}")
    except subprocess.TimeoutExpired as e:
        say(f"strixfold calibrate: a command took longer than {e.timeout:.0f} s")
    except OSError as e:
        say(f"strixfold calibrate: {e}")
    return 1


def go(a):
    if sum(map(bool, (a.run, a.attach, a.offline, a.cleanup, a.clean))) > 1:
        raise Refused("--run, --attach, --offline, --cleanup and --clean exclude each other")
    if a.compare and (a.run or a.attach or a.cleanup or a.clean):
        raise Refused("--compare goes alone or with --offline")
    if a.out and not (a.run or a.attach):
        raise Refused("--out goes with --run or --attach; an offline result can be redirected")
    weights = shares(a.share) if a.share else None
    other, table, out = None, None, None
    if a.compare:
        with open(a.compare) as f:
            other = conf.read(f.read())
        table = conf.current(other)[0]
        rows = conf.number(other, "ROUND_ROWS", 16)
        if not a.offline:
            static(other, os.path.basename(a.compare), a.json)
            return 0
    if a.offline:
        with open(a.offline) as f:
            try:
                doc = json.load(f)
            except ValueError:
                raise Refused(f"{a.offline} is not JSON")
    else:
        path = a.conf or os.environ.get("TF_SERVE_CONF") or os.path.join(ROOT, "tools", "dsv41-hip", "serve.conf")
        with open(path) as f:
            text = f.read()
        if a.cleanup or a.clean:
            host = conf.read(text).get("RANK0_HOST")
            if not host:
                raise Refused("RANK0_HOST is not set")
            return 0 if (live.clean(host, print) if a.clean else live.cleanup(host, a.cleanup, print)) else 1
        got = measure(a, text, conf.read(text))
        if got is None:
            return 0
        doc, out = got
    try:
        if weights is None and int((doc.get("server") or {}).get("streams") or 1) <= max(SHARE):
            server = doc.get("server") or {}
            most = min(int(server.get("streams") or 1), int(server.get("planned_streams") or 8))
            weights = {n: v for n, v in SHARE.items() if n <= most}
        if a.compare and rows != doc["server"]["round_rows"]:
            raise Refused(f"{a.compare} allows {rows} rows a round and the measured server {doc['server']['round_rows']}: they cannot be compared")
        r = judge.judge(doc, weights, policy.sample(), table, others=[policy.sample(easier=x) for x in (-0.4, 0.4)])
    except (KeyError, TypeError, IndexError, AttributeError, ValueError, ZeroDivisionError, OverflowError) as e:
        raise Refused(f"the measurement file is damaged or from another version ({type(e).__name__}: {e})")
    if a.compare and conf.current(other)[1]:
        r["findings"].append(("note", f"the compared DRAFT_MS={conf.current(other)[1]:g} is not in the projection: it only prices a chat's very first drafts"))
    text, lines = report(r, doc, "compared" if a.compare else "current"), snippet(r, doc)
    if out:
        for name, body in (("report.txt", text + "\n"), ("result.json", json.dumps(r, indent=1) + "\n"), ("round_ms.conf", lines)):
            if body:
                with open(os.path.join(out, name), "w") as f:
                    f.write(body)
    if a.json:
        print(json.dumps({**r, "serve_conf": lines}, indent=1))
    else:
        print(text)
        if lines and not a.compare:
            print("\nFor serve.conf on both boxes, if you want it (nothing was changed):\n" + lines)
        if out:
            print(f"Saved in {out}")
    return 1 if doc.get("complete") is not True and out else 4 if r["verdict"] == "unreliable" else 0


if __name__ == "__main__":
    sys.exit(main())
