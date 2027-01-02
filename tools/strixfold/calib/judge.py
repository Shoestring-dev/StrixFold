"""A measurement file -> what was measured, whether it can be trusted (stop, warn, note), and the table it supports."""
import math

from . import conf, fit, policy, trace
from .conf import Refused

SCHEMA = "strixfold-calibration/1"
# (warn, stop) limits, set a little above what healthy starts of one pair showed
SETTLE = 5            # rounds left out at the start of each group: the lanes line up
MIN_ROUNDS = 60       # a group with fewer says too little
STALLS = 0.04, 0.10   # share of rounds more than five spreads off the line: warn, stop
NOISE = 0.07, 0.15    # spread around the line, as a share of a round
DRIFT = 0.04, 0.08    # the second half of a group's rounds against the first, widths taken out
STARTS = 0.03, 0.08   # one start against the others, same group and width
FORCED = 0.05         # a forced-width start against the table
MISFIT = 0.04, 0.08   # a width's median against the curve, as a share of a round
BREAKS = 0.10         # rounds that follow no round of the same streams
HOT, SLOW = 95.0, 0.90  # GPU temperature in C; clock at the end of a start against its beginning
WORTH = 0.3           # projected % below which a change is not worth a restart


def cells(doc):
    """One cell a start, stream count and context (rounds, robust line, spread), and the findings from reading them."""
    out, say, room = [], [], (doc.get("server") or {}).get("round_rows", conf.MOST_ROWS)
    for s in doc["starts"]:
        by, tr = {}, [tuple(x) for x in s["trace"]]
        if s.get("late_polls", 0) > 20 + 0.01 * len(tr):
            say.append(("warn", f"{s['id']}: the log was read late {s['late_polls']} times: rank 0's box was busy with something else"))
        if s.get("strangers"):
            say.append(("stop", f"{s['id']}: the server had {s['strangers']} more connections than the tool's own"))
        for g in s["groups"]:
            what = f"{s['id']}, {g['name']}"
            if any("error" in r for r in g["requests"]) or g.get("t0") is None or g.get("t1") is None:
                say.append(("warn", f"{what}: a request failed; the group is left out"))
                continue
            w, seen = trace.walls([x for x in tr if g["t0"] <= x[0] <= g["t1"] + 1], g["streams"])
            if any(x[1] > room for x in w):   # looked at here: lines read late can join two rounds, and walls() leaves those out
                raise Refused(f"the rounds do not fit the server's settings: some have more than {room} rows in all")
            w = [x for x in w if x[3] <= room]   # one that follows such a joined round would mislead the lag
            if seen["crowded"]:
                say.append(("stop", f"{what}: {seen['crowded']} rounds had more streams than the tool sent: someone else used the server"))
            if seen["rounds"] and seen["unchained"] > max(3, BREAKS * seen["rounds"]):
                say.append(("warn", f"{what}: {seen['unchained']} of {seen['rounds']} rounds do not follow the one before (a lost or late log line?)"))
            by.setdefault((g["streams"], g["context"]), []).append(w[SETTLE:])
        for (n, c), parts in sorted(by.items()):
            every = [x for w in parts for x in w]
            raw = fit.own_time(every) if every else []
            points = fit.moved(raw)
            if len(points) < 12:
                say.append(("warn", f"{s['id']}, {n} streams, {c}: only {len(points)} usable rounds; left out"))
                continue
            a, b, sd, keep = fit.line(points)
            level = fit.median([y for _, y in points])
            cell = {"start": s["id"], "forced": s.get("forced"), "streams": n, "context": c, "points": [p for p, k in zip(points, keep) if k], "raw": [p for p, k in zip(raw, keep) if k], "parts": kept(parts, keep), "spread": sd, "base": a, "row": b,
                    "level": level, "stalls": 1 - sum(keep) / len(points), "drift": drift(parts, raw, level)}
            out.append(cell)
            say += read_cell(cell)
    return out, say


def kept(parts, keep):
    """How many rounds each reply still has."""
    out, at = [], 0
    for w in parts:
        out.append(sum(keep[at:at + len(w)]))
        at += len(w)
    return [n for n in out if n]


def drift(parts, raw, level):
    """How much slower the later halves of the replies ran than the earlier, as a share of a round, widths taken out."""
    d, early, late, at = fit.lag(raw), [], [], 0
    a, b, _, _ = fit.line([(m, y - d * p) for m, y, p, _ in raw])
    for w in parts:
        r = [y - d * p - a - b * m for m, y, p, _ in raw[at:at + len(w)]]
        at += len(w)
        early, late = early + r[:len(r) // 2], late + r[len(r) // 2:]
    return (fit.median(late) - fit.median(early)) / level if early and late else 0.0


def read_cell(c):
    what, say = f"{c['start']}, {c['streams']} streams, {c['context']}", []
    for value, (warn, stop), text in ((c["stalls"], STALLS, "of the rounds stalled"), (c["spread"] / c["level"], NOISE, "of a round is noise"),
                                      (abs(c["drift"]), DRIFT, "drift between a reply's first and second half")):
        if value > warn:
            say.append(("stop" if value > stop else "warn", f"{what}: {100 * value:.1f} % {text} (up to {100 * warn:.0f} % is usual)"))
    return say


def across(cs):
    """Starts against each other, and forced widths against the free ones."""
    say, free = [], [c for c in cs if c["forced"] is None]
    if len({c["start"] for c in cs}) == 1:
        say.append(("note", "one server start: how much one start differs from the next is not measured; use --full to see it"))
    for k in sorted({(c["streams"], c["context"]) for c in free}):
        mine = [c for c in free if (c["streams"], c["context"]) == k]
        if len(mine) < 2:
            continue
        rows = fit.median([m for c in mine for m, _ in c["points"]])
        at = [c["base"] + c["row"] * rows for c in mine]
        mid = fit.median(at)
        for c, v in zip(mine, at):
            off = v / mid - 1
            if abs(off) > STARTS[0]:
                say.append(("stop" if abs(off) > STARTS[1] else "warn", f"{c['start']}: {k[0]} streams, {k[1]}: {100 * off:+.1f} % against the other starts"))
    return say


def sensors(doc):
    say, boxes = [], sorted({x[0] for s in doc["starts"] for x in s.get("sensors") or []})
    if not boxes:
        return [("note", "no temperatures or clocks were read: throttling would not be noticed")]
    for s in doc["starts"]:
        for b in boxes:
            v = [x for x in s.get("sensors") or [] if x[0] == b]
            heat = [x[3] for x in v if x[3] is not None]
            busy = [x[4] for x in v if x[4] is not None and (x[2] or 0) > 0.6 * max(y[2] or 0 for y in v)]
            if heat and max(heat) >= HOT:
                say.append(("warn", f"{s['id']}: box {b}'s GPU reached {max(heat):.0f} C: it may have throttled"))
            if len(busy) >= 12:
                k = len(busy) // 4
                now = fit.median(busy[-k:]) / fit.median(busy[:k])
                if now < SLOW:
                    say.append(("warn", f"{s['id']}: box {b}'s GPU clock fell to {100 * now:.0f} % of its first readings"))
    return say


def judge(doc, weights=None, runs=None, table=None, draws=200, others=()):
    """Everything the report says; table: to compare with, not the server's; others: more made-up drafts."""
    if doc.get("schema") != SCHEMA:
        raise Refused(f"not a {SCHEMA} file")
    room = int(doc["server"]["round_rows"])
    if room != doc["server"]["round_rows"] or not 0 <= float(doc["server"].get("draft_ms", 0)) < 1e6:
        raise Refused("the server's settings in this file are not a server's")
    if not 16 <= room <= conf.MOST_ROWS or any(not 1 <= x[2] <= room or not math.isfinite(x[0]) for s in doc["starts"] for x in s["trace"]):
        raise Refused("the rounds do not fit the server's settings: more rows than a round may have, or no time")
    try:
        conf.prices(",".join(str(float(x)) for x in doc["server"]["round_ms"]))
    except (TypeError, ValueError):
        raise Refused("the server's ROUND_MS in this file is not a table")
    old = conf.full(table or doc["server"]["round_ms"], room)
    cs, say = cells(doc)
    ids = [s["id"] for s in doc["starts"]]
    if len(set(ids)) != len(ids):
        say.append(("stop", "two starts have the same name"))
    if len({s.get("conf") for s in doc["starts"] if s.get("forced") is None}) > 1:
        say.append(("stop", "the starts did not run the same configuration"))
    out = {"schema": "strixfold-calibration-result/1", "rows": room, "current": old, "groups": [], "table": None}
    groups = {}
    for c in cs:
        groups.setdefault((c["streams"], c["context"]), []).append(c)
    varied = {k for k, v in groups.items() if len({m for c in v for m, _ in c["points"]}) >= 3}
    for k, v in sorted(groups.items()):
        pts = [p for c in v for p in c["points"]]
        a, b, sd, _ = fit.line(pts)
        widths = {}
        for m, y in pts:
            widths.setdefault(m, []).append(y)
        out["groups"].append({"streams": k[0], "context": k[1], "starts": len({c["start"] for c in v}), "rounds": len(pts), "base_ms": a, "row_ms": b, "spread_ms": sd,
                              "widths": {m: [len(y), fit.median(y)] for m, y in sorted(widths.items())}})
        if len(pts) < MIN_ROUNDS:
            say.append(("warn", f"{k[0]} streams, {k[1]}: {len(pts)} rounds are few (60 or more are wanted)"))
        if k in varied and b <= 0:
            say.append(("stop", f"{k[0]} streams, {k[1]}: a wider round measured no slower ({b:+.2f} ms a row)"))
    enough = [k for k in varied if sum(len(c["points"]) for c in groups[k]) >= MIN_ROUNDS]
    seen = sorted({m for k in enough for c in groups[k] for m, _ in c["points"]})
    if not enough or len(seen) < 4:
        say.append(("stop", "too few rounds of different widths to tell what a row costs"))
    else:
        most = min(int(doc["server"].get("streams") or 1), int(doc["server"].get("planned_streams") or policy.ROOM))
        widest = min(room, (policy.DEPTH + 1) * most)   # what this server can fill
        if seen[-1] < 0.8 * widest:
            say.append(("stop" if seen[-1] < 0.6 * widest and max(n for n, _ in enough) < most else "warn",
                        f"no round wider than {seen[-1]} rows was measured and this server can fill {widest}: the wider prices are only an extension (--full measures wider ones)"))
        if not fit.tied(cs):
            say.append(("stop", "the stream counts (or contexts) share too few widths: a jump in cost could not be told from what a stream adds"))
        t, over = fit.table(cs, room, weights)
        say += misfit(groups, t, over)
        try:
            conf.dump(t)
        except Refused:
            say.append(("stop", "some prices come out at or below zero: too few narrow rounds to pin the start of the table"))
        drawn = fit.spread(cs, room, weights, draws)
        many = [x for x, _ in drawn]
        if len(many) < draws / 2:
            raise Refused("the rounds are too few and too uneven to say how sure the table is")
        lo, hi = seen[0], seen[-1]
        costs = [fit.row_cost(x, lo, hi) for x in many]
        out.update(table=[round(x, 2) for x in t], overhead={f"{n}, {c}": round(v, 1) for (n, c), v in over.items()}, measured_widths=sorted({m for c in cs for m, _ in c["points"]}),
                   low=[round(fit.quantile([x[i] for x in many], .05), 2) for i in range(room)], high=[round(fit.quantile([x[i] for x in many], .95), 2) for i in range(room)],
                   row_ms=round(fit.row_cost(t, lo, hi), 3), row_ms_90=[round(fit.quantile(costs, q), 3) for q in (.05, .95)], current_row_ms=round(fit.row_cost(old, lo, hi), 3))
        wide = out["row_ms_90"][1] - out["row_ms_90"][0]
        if wide > 0.2 * out["row_ms"]:
            say.append(("stop" if wide > 0.5 * out["row_ms"] else "warn", f"a row's cost is only known to within {wide:.1f} ms (90 %)"))
        for c in cs:
            if c["forced"] is not None:
                off = fit.median([y - t[m - 1] - over[c["streams"], c["context"]] for m, y in c["points"]]) / c["level"]
                if abs(off) > FORCED:
                    say.append(("warn", f"{c['start']}: {c['streams']} streams, {c['context']}: forced widths ran {100 * off:+.1f} % off the table"))
        if runs:
            bypass = int(float((doc["server"].get("settings") or {}).get("DRAFT_BYPASS_AT") or 0))
            count = [n for n in sorted({k[0] for k in groups}) if not weights or weights.get(n, 0) > 0]
            still = [n for n in (weights or count) if 0 < bypass <= n]
            count = [n for n in count if n not in still]
            lost = sum(v for n, v in (weights or {}).items() if n not in count and n not in still) / (sum((weights or {}).values()) or 1)
            if lost > 0:
                say.append(("stop", f"{100 * lost:.2g} % of the time (--share) goes to stream counts that were not measured"))
            if not count:
                raise Refused("--share names no stream count that was measured with drafts")
            walls = truth(count, t, over)
            by, all_ = policy.gain(runs, old, out["table"], walls, room, weights, still=still)
            out["projected_gain_pct"] = {"all": round(all_, 2), **{str(n): round(g, 2) for n, g in by.items()}}
            # the same two tables on resampled costs, each in another order of the replies
            some = [policy.gain(runs, old, out["table"], truth(count, *x), room, weights, seeds=(1 + i,), still=still)[1] for i, x in enumerate(drawn[:32])]
            out["projected_gain_90"] = [round(fit.quantile(some, q), 2) for q in (.05, .95)]
            out["projected_gain_other_drafts"] = [round(policy.gain(x, old, out["table"], walls, room, weights, still=still)[1], 2) for x in others]
    if doc.get("complete") is not True:
        say.append(("stop", "the run did not come to its end, or a request failed"))
    if doc.get("attached"):
        say.append(("warn", "attached: whether the server ran with this conf, and wrote this log, was not checked beyond its first request"))
    say += across(cs) + sensors(doc)
    out["findings"] = sorted(set(say), key=lambda x: (("stop", "warn", "note").index(x[0]), x[1]))
    out["verdict"], out["why"] = verdict(out)
    if out["verdict"] == "unreliable":   # kept for looking into it, under a name nobody pastes
        out["rejected_table"], out["table"] = out["table"], None
        out.pop("projected_gain_pct", None)
        out.pop("projected_gain_90", None)
        out.pop("projected_gain_other_drafts", None)
    return out


def misfit(groups, t, over):
    """Widths the one curve does not describe: a step, or a row that costs more with more streams."""
    say = []
    for k, cs in sorted(groups.items()):
        by = {}
        for c in cs:
            for m, y in c["points"]:
                by.setdefault(m, []).append(y - t[m - 1] - over[k])
        level = fit.median([y for c in cs for _, y in c["points"]])
        off = {m: fit.median(v) / level for m, v in by.items() if len(v) >= 15}
        if off:
            m = max(off, key=lambda x: abs(off[x]))
            if abs(off[m]) > MISFIT[0]:
                say.append(("stop" if abs(off[m]) > MISFIT[1] else "warn", f"{k[0]} streams, {k[1]}: rounds of {m} rows ran {100 * off[m]:+.1f} % off the curve (up to {100 * MISFIT[0]:.0f} % is usual)"))
    return say


def truth(count, t, over):
    """{n: measured ms by rows}: the fitted shape plus that stream count's own offset, contexts averaged."""
    out = {}
    for n in count:
        off = [v for (m, _), v in over.items() if m == n]
        out[n] = [x + sum(off) / len(off) for x in t]
    return out


def verdict(r):
    if r["table"] is None or any(k == "stop" for k, _ in r["findings"]):
        return "unreliable", "the measurement does not support a table; keep the current one"
    g = r.get("projected_gain_90")
    if g is None:
        return "measured", "no projection was made"
    if r["projected_gain_pct"]["all"] < WORTH or g[0] <= 0:
        return "keep", f"the fitted table projects {r['projected_gain_pct']['all']:+.1f} % (90 %: {g[0]:+.1f} to {g[1]:+.1f}): not worth a change"
    if min(r.get("projected_gain_other_drafts") or [1]) <= 0:
        return "keep", "whether the fitted table is faster depends on how often drafts land: not worth a change"
    return "try", f"the fitted table projects {r['projected_gain_pct']['all']:+.1f} % (90 %: {g[0]:+.1f} to {g[1]:+.1f}): worth an A/B test before keeping it"
