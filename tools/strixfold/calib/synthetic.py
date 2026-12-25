"""Made-up servers with a known round cost, simulated with noise, slow starts and stalls: for the tests."""
import random

from . import conf, live, policy


def line(base, row, streams=(0.0, 4.7, 7.4, 7.8)):
    """{n: f(rows)}: base + row x rows, plus a stream count's own extra."""
    return {n: (lambda m, x=x: base + x + row * m) for n, x in enumerate(streams, 1)}


CURVES = {
    "pair over USB4 TCP": (16, line(27.6, 5.4)),
    "pair over RDMA": (16, line(21.0, 4.1, (0.0, 1.5, 2.5, 3.0))),
    "GB10 reference": (16, {n: (lambda m, n=n: conf.SPARK[m - 1] + 1.5 * (n - 1)) for n in (1, 2, 3, 4)}),
    "slow link": (16, line(48.0, 9.5, (0.0, 9.0, 15.0, 20.0))),
    "a step at 9 rows": (16, {n: (lambda m, n=n: 27 + 3 * n + 5.0 * m + (6.0 if m > 8 else 0.0)) for n in (1, 2, 3, 4)}),
    "flattening": (16, {n: (lambda m, n=n: 25 + 2 * n + 7.0 * m - 0.14 * m * m) for n in (1, 2, 3, 4)}),
    "four boxes, 48 rows": (48, line(33.0, 2.6, (0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0))),
}


def start(name, curve, rows, runs, seed, forced=None, streams=4, rounds=130, noise=0.03, wander=0.6, start_sd=0.008, stall=0.004, scale=None, tail=0.0, drift=0.0):
    """One start as the measurement file holds it; tail: ms a row that show up one round after their cause."""
    rng = random.Random(seed)
    own, now, trace, groups = scale if scale is not None else 1 + rng.gauss(0, start_sd), 1000.0, [], []
    table = live.explore(rows)
    for n in range(1, streams + 1):
        for part in range(2):
            lanes = [[rng.choice(runs), 0, policy.DEPTH, 100 * (i + 1)] for i in range(n)]
            for x in lanes:
                x[1] = rng.randrange(max(1, len(x[0]) // 2))
            before, shock, t0 = 0, 0.0, None
            for k in range(rounds):
                chances = []
                for x in lanes:
                    if len(x[0]) - x[1] < 8:
                        x[0], x[1] = rng.choice(runs), 0
                    most = policy.DEPTH if n == 1 else min(policy.DEPTH, x[2])
                    chances.append([1.0 if j < forced else 0.0 for j in range(most)] if forced is not None else x[0][x[1]][0][:most])
                got = policy.allocate(chances, table, policy.FIRST, rows)
                m = n + sum(got)
                shock = wander * shock + rng.gauss(0, noise * (1 - wander ** 2) ** 0.5)
                ms = (curve[n](m) - tail * m + tail * (before or m)) * own * (1 + shock) * (1 + drift * k / rounds)
                if rng.random() < stall:
                    ms += rng.uniform(40, 400)
                now, before = now + ms, m
                t0 = now if t0 is None else t0
                for i, (x, g) in enumerate(zip(lanes, got)):
                    trace.append([round(now + 0.2 * i, 2), x[3], 1 + g])
                    step = 1 + min(x[0][x[1]][1], g)
                    x[1], x[2], x[3] = x[1] + step, g + policy.SLACK, x[3] + step
            groups.append({"name": f"{n}xshort-{part + 1}", "streams": n, "context": "short", "requests": [{} for _ in range(n)], "t0": round(t0 - 1, 2), "t1": round(now + 1, 2)})
            now += 500
    return {"id": name, "forced": forced, "frozen": True, "groups": groups, "trace": trace, "sensors": []}


def document(kind, runs, seed=1, starts=(None,), streams=4, table=None, **how):
    rows, curve = CURVES[kind]
    return {"schema": "strixfold-calibration/1", "created_utc": "test", "mode": "synthetic", "server": {"round_rows": rows, "streams": streams, "round_ms": table or live.explore(rows), "draft_ms": 0.0},
            "complete": True, "starts": [start(f"s{i + 1}", curve, rows, runs, 1000 * seed + i, forced=f, streams=streams, **how) for i, f in enumerate(starts)]}


def truth(kind, n):
    rows, curve = CURVES[kind]
    return [curve[n](m) for m in range(1, rows + 1)]
