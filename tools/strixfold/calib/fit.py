"""From rounds to a ROUND_MS table: least squares on T[rows] + offset[streams, context], the lowest offset at 0."""
import math
import random

# the engine prices M rows at ROUND_MS[M] + overhead[n] and learns each overhead, never below 0, while it runs
SMOOTH = 0.06   # neighbouring rows' costs differ by about this share of a row's cost
START = 0.01    # a start's own speed, as a share of a round
BLOCK = 16      # rounds resampled together: real rounds remember up to about this many
START_ROW = 0.015  # the same for a row's cost


def median(v):
    s = sorted(v)
    n = len(s)
    return (s[n // 2] + s[(n - 1) // 2]) / 2 if n else float("nan")


def solve(a, b):
    """x of a x = b (Gaussian elimination with pivoting); raises ZeroDivisionError when a is singular."""
    n = len(b)
    a = [row[:] + [v] for row, v in zip(a, b)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(a[r][i]))
        if abs(a[p][i]) < 1e-12:
            raise ZeroDivisionError("singular")
        a[i], a[p] = a[p], a[i]
        top = a[i]
        for r in range(i + 1, n):
            f = a[r][i] / top[i]
            if f:
                row = a[r]
                for c in range(i, n + 1):
                    row[c] -= f * top[c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (a[i][n] - sum(a[i][c] * x[c] for c in range(i + 1, n))) / a[i][i]
    return x


def line(points):
    """A robust line through (rows, ms): (base, ms a row, spread, which points lie within 5 spreads)."""
    xs = [p[0] for p in points]
    if len(set(xs)) < 2:
        a, b = median([p[1] for p in points]), 0.0
        s = 1.4826 * median([abs(p[1] - a) for p in points])
    else:
        w, a, b, s = [1.0] * len(points), 0.0, 0.0, 0.0
        for _ in range(25):
            sw = sum(w)
            mx, my = sum(k * p[0] for k, p in zip(w, points)) / sw, sum(k * p[1] for k, p in zip(w, points)) / sw
            d = sum(k * (p[0] - mx) ** 2 for k, p in zip(w, points))
            b = sum(k * (p[0] - mx) * (p[1] - my) for k, p in zip(w, points)) / d if d > 1e-9 else 0.0
            a = my - b * mx
            r = [p[1] - a - b * p[0] for p in points]
            m = median(r)
            s = max(1e-6, 1.4826 * median([abs(x - m) for x in r]))
            w = [min(1.0, 1.345 * s / max(1e-9, abs(x))) for x in r]
    keep = [abs(p[1] - a - b * p[0]) <= 5 * max(s, 0.01 * (a + b * p[0])) for p in points]
    return a, b, s, keep


def lag(raw):
    """d of ms = a + b * rows + d * rows before, for [(rows, ms, rows before, weight)]; 0 if not separable."""
    if len({x[0] for x in raw}) < 3 or len({x[2] for x in raw}) < 3:
        return 0.0
    n = sum(x[3] for x in raw)
    m, y, p = (sum(x[3] * x[i] for x in raw) / n for i in range(3))
    mm = mp = pp = my = py = 0.0
    for a, b, c, k in raw:
        a, b, c = a - m, b - y, c - p
        mm, mp, pp, my, py = mm + k * a * a, mp + k * a * c, pp + k * c * c, my + k * a * b, py + k * c * b
    d = mm * pp - mp * mp
    return (mm * py - mp * my) / d if d > 1e-6 * mm * pp else 0.0


def own_time(w):
    """trace.walls' rounds as [(rows, ms, rows before, weight)]; the weights are a robust fit's, for lag()."""
    raw = [(m, ms, was, 1.0) for _, m, ms, was in w]
    for _ in range(15):
        d = lag(raw)
        _, b, _, _ = line([(m, y - d * p) for m, y, p, _ in raw])
        r = [y - d * p - b * m for m, y, p, _ in raw]
        mid = median(r)
        s = max(1e-6, 1.4826 * median([abs(x - mid) for x in r]))
        new = [(m, y, p, min(1.0, 1.345 * s / max(1e-9, abs(x - mid)))) for (m, y, p, _), x in zip(raw, r)]
        if max(abs(x[3] - z[3]) for x, z in zip(new, raw)) < 1e-3:
            return new
        raw = new
    return raw


def moved(raw):
    """[(rows, ms)]: the part of each time that follows the rows of the round BEFORE given back to that round."""
    d = lag(raw)
    return [(m, y + d * (m - p)) for m, y, p, _ in raw]


def table(cells, rows, weights=None):
    """(T[1..rows], {(streams, context): offset ms}) of the cells; weights: {streams: share of serving time}."""
    keys = sorted({(c["streams"], c["context"]) for c in cells})
    at = {k: rows + i for i, k in enumerate(keys)}
    size = rows + len(keys)
    a, b = [[0.0] * size for _ in range(size)], [0.0] * size
    total = sum(len(c["points"]) for c in cells)
    mine = {k: sum(len(c["points"]) for c in cells if (c["streams"], c["context"]) == k) for k in keys}
    share = {k: (max(0.02, weights.get(k[0], 0.0)) if weights else 1.0) / sum(1 for q in keys if q[0] == k[0]) for k in keys}
    norm = sum(share.values())
    level = sum(y for c in cells for _, y in c["points"]) / total
    mean_rows = sum(x for c in cells for x, _ in c["points"]) / total
    for c in cells:
        k = (c["streams"], c["context"])
        g, f = at[k], share[k] / norm * total / mine[k] / max(c["spread"], 0.005 * level) ** 2
        count, sums = {}, {}
        for x, y in c["points"]:
            count[x], sums[x] = count.get(x, 0) + 1, sums.get(x, 0.0) + y
        n, ys = len(c["points"]), sum(sums.values())
        tau = (START * ys / n) ** 2                      # a start's own offset, integrated out (Sherman-Morrison)
        pull = tau / (max(c["spread"], 0.005 * level) ** 2 + n * tau)
        cols = [(x - 1, m) for x, m in count.items()] + [(g, n)]
        for x, m in count.items():
            a[x - 1][x - 1] += f * m
            a[x - 1][g] += f * m
            a[g][x - 1] += f * m
            b[x - 1] += f * sums[x]
        a[g][g] += f * n
        b[g] += f * ys
        for i, u in cols:
            b[i] -= f * pull * u * ys
            for j, v in cols:
                a[i][j] -= f * pull * u * v
    slope = level / (mean_rows + 5)                      # a first guess of a row's cost, only to scale the smoothness
    s = 1 / (SMOOTH * slope) ** 2
    for i in range(1, rows - 1):
        for p, u in ((i - 1, 1.0), (i, -2.0), (i + 1, 1.0)):
            for q, v in ((i - 1, 1.0), (i, -2.0), (i + 1, 1.0)):
                a[p][q] += s * u * v
    for g in range(rows, size):                          # T + c, offsets - c fit alike: a faint pull settles c
        a[g][g] += 1e-6
    x = solve(a, b)
    low = min(x[rows:])
    t = [v + low for v in x[:rows]]
    for i in range(1, rows):                             # the engine's allocator wants a price that rises
        t[i] = max(t[i], t[i - 1] + 0.05)
    return t, {k: x[at[k]] - low for k in keys}


def tied(cells, common=2, least=3):
    """Whether shared widths tie all groups together: without them a jump in cost looks like a stream count's extra."""
    seen = {}
    for c in cells:
        by = seen.setdefault((c["streams"], c["context"]), {})
        for m, _ in c["points"]:
            by[m] = by.get(m, 0) + 1
    sets = [{m for m, n in by.items() if n >= least} for by in seen.values()]
    if not sets:
        return False
    one, rest = sets[0], sets[1:]
    while rest:
        near = [s for s in rest if len(s & one) >= common]
        if not near:
            return False
        one, rest = one.union(*near), [s for s in rest if s not in near]
    return True


def resample(cell, rng, scale=1.0):
    """The cell with as many rounds drawn again, in blocks from one reply, and the late part estimated again."""
    p = cell["raw"]
    n, out, home = len(p), [], []
    for size in cell["parts"]:
        home += [(len(home), size)] * size
    while len(out) < n:
        i = rng.randrange(n)
        first, size = home[i]
        out += [p[first + (i - first + j) % size] for j in range(min(BLOCK, size, n - len(out)))]
    return {**cell, "points": [(m, scale * y) for m, y in moved(out)]}


def spread(cells, rows, weights=None, draws=200, seed=1):
    """`draws` fits of resampled data: starts first where there are three or more, then blocks of rounds."""
    rng, starts, out = random.Random(seed), sorted({c["start"] for c in cells}), []
    keys = {(c["streams"], c["context"]) for c in cells}
    k, tries = len(starts), 0
    while len(out) < draws and tries < 4 * draws:
        tries += 1
        new = []
        for s in [rng.choice(starts) for _ in starts] if k >= 3 else starts:
            tilt = rng.gauss(0, START_ROW)
            scale = 1 + rng.gauss(0, START)
            for c in cells:
                if c["start"] == s:
                    c = resample(c, rng, scale)
                    mid = c["row"] * sum(m for m, _ in c["points"]) / len(c["points"])
                    c["points"] = [(m, y + tilt * (c["row"] * m - mid)) for m, y in c["points"]]
                    new.append(c)
        for key in sorted(keys - {(c["streams"], c["context"]) for c in new}):   # measured in few starts: one of those stands in
            new.append(resample(rng.choice([c for c in cells if (c["streams"], c["context"]) == key]), rng))
        try:
            out.append(table(new, rows, weights))
        except ZeroDivisionError:
            continue
    return out


def quantile(v, q):
    s = sorted(v)
    i = q * (len(s) - 1)
    lo = math.floor(i)
    return s[lo] + (i - lo) * (s[min(lo + 1, len(s) - 1)] - s[lo])


def row_cost(t, lo, hi):
    """The mean ms a row between two widths of a table."""
    return (t[hi - 1] - t[lo - 1]) / (hi - lo) if hi > lo else 0.0
