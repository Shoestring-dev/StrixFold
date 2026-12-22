"""What a table would do: the engine's rule (lanes/allocate.zig, depth.zig) in a closed loop on made-up drafts."""
import math
import random

ROOM = 8   # streams this tool measures at most
FIRST, RATE, SLACK, DEPTH = 8.0, 0.2, 2, 5  # depth.zig: overheadMs, observeOverhead, draft_slack; the drafter's block
# each draft's chance once those before it landed: least, middle and width of a logistic
DRAFTS = (0.45, 1.6, 3.0), (0.25, 0.7, 2.2), (0.18, 0.1, 2.0), (0.16, -0.4, 2.0), (0.16, -0.4, 2.0)


def sample(runs=200, length=120, seed=1, easier=0.0):
    """Made-up replies: [[(chances that all drafts up to each land, how many do), ... a position], ... a reply]."""
    rng, out = random.Random(seed), []
    for _ in range(runs):
        text, near, run = rng.gauss(easier, 0.5), 0.0, []
        for _ in range(length):
            near = 0.8 * near + rng.gauss(0, 0.33)
            ease = text + near + rng.gauss(0, 0.65)   # easy places come in stretches, and some texts are easier
            chance, falling, landed, alive = 1.0, [], 0, True
            for least, middle, width in DRAFTS:
                p = least + (1 - least) / (1 + math.exp(-middle - width * (0.88 * ease + 0.47 * rng.gauss(0, 1))))
                chance, alive = chance * p, alive and rng.random() < p
                falling.append(chance)
                landed += alive
            run.append((falling, landed))
        out.append(run)
    return out


def allocate(chances, table, overhead, room):
    """Drafts to verify per stream. chances: each stream's falling list. room: a round's rows at most."""
    n = len(chances)
    count, best = [0] * n, [0] * n
    rows, expected = n, float(n)
    rate = expected / (table[min(rows, len(table)) - 1] + overhead)
    while rows < room:
        s, p = -1, 0.0
        for i, c in enumerate(chances):
            if count[i] < len(c) and (s < 0 or c[count[i]] > p):
                s, p = i, c[count[i]]
        if s < 0:
            break
        count[s] += 1
        rows += 1
        expected += p
        now = expected / (table[min(rows, len(table)) - 1] + overhead)
        if now > rate:
            rate, best = now, count[:]
    return best


def speed(runs, n, table, wall, room, seed=1):
    """Tokens a second of n streams that take the runs from a queue; wall: the measured ms by rows, `room` long."""
    queue = list(runs)
    random.Random(seed).shuffle(queue)
    if len(queue) < n:
        return None
    lanes = [[queue.pop(), 0, DEPTH] for _ in range(n)]
    tokens, ms, overhead, known = 0, 0.0, FIRST, False
    while True:
        chances = []
        for run, i, most in lanes:
            chances.append(run[i][0][:min(DEPTH, most if n > 1 else DEPTH, max(1, len(run) - i - 1))] if len(run) - i > 1 else [])
        got = allocate(chances, table, overhead, room)
        rows = n + sum(got)
        w = wall[min(rows, len(wall)) - 1]
        if n > 1 or rows > 1:  # a lone stream's round without drafts teaches the engine nothing
            over = max(0.0, w - table[min(rows, len(table)) - 1])
            overhead, known = (overhead + RATE * (over - overhead) if known else over), True
        ms += w
        for lane, k in zip(lanes, got):
            run, i, _ = lane
            step = min(1 + min(run[i][1], k), len(run) - i)
            tokens += step
            lane[1], lane[2] = i + step, k + SLACK
        for lane in lanes:
            if lane[1] >= len(lane[0]):
                if not queue:
                    return 1000 * tokens / ms
                lane[:] = [queue.pop(), 0, DEPTH]


def gain(runs, old, new, walls, room, weights=None, seeds=(1, 2, 3), still=()):
    """({n: % faster}, % over all n) of `new` against `old`; walls: {n: ms by rows}; still: counts without drafts."""
    by = {n: 0.0 for n in still}
    for n, wall in walls.items():
        pairs = [(speed(runs, n, old, wall, room, s), speed(runs, n, new, wall, room, s)) for s in seeds]
        if all(a and b for a, b in pairs):
            by[n] = 100 * (sum(b for _, b in pairs) / sum(a for a, _ in pairs) - 1)
    w = {n: weights.get(n, 0.0) if weights else 1.0 for n in by}
    total = sum(w.values())
    return by, (100 * (total / sum(w[n] / (1 + g / 100) for n, g in by.items()) - 1) if total else None)
