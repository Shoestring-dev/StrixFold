"""The server's round trace (TRACE_ROUNDS=1) as rounds: how many streams, how many rows, how long."""
import re

# a round's lines come together once it is verified, so first line to first line is one whole round
LINE = re.compile(r'^(?:(\S+)\s.*?)?\{"verify": (\d+), "rows": (\d+)[,}]')
GAP_MS = 6.0  # a round's lines come within about 1.5 ms of each other; the shortest round known takes about 28 ms


def stamp_ms(text):
    """An ISO time (journalctl -o short-iso-precise, LOG_TIME=1) or a number of ms, as ms; None when it is neither."""
    import datetime
    try:
        return float(text)
    except (TypeError, ValueError):
        pass
    try:
        s = re.sub(r"([+-]\d\d)(\d\d)$", r"\1:\2", text.replace("Z", "+00:00"))
        return datetime.datetime.fromisoformat(s).timestamp() * 1000
    except (AttributeError, ValueError):
        return None


def parse(lines):
    """[(ms, position, rows)] of the verify lines that carry a time, and the number of verify lines that do not."""
    out, bare = [], 0
    for line in lines:
        m = LINE.match(line)
        if not m:
            continue
        t = stamp_ms(m[1])
        if t is None:
            bare += 1
        else:
            out.append((t, int(m[2]), int(m[3])))
    return out, bare


def rounds(trace, gap=GAP_MS):
    """The trace's lines, grouped by round."""
    cur, last = [], None
    for x in trace:
        if last is not None and not 0 <= x[0] - last <= gap:
            yield cur
            cur = []
        cur.append(x)
        last = x[0]
    if cur:
        yield cur


def walls(trace, streams, gap=GAP_MS):
    """([(end ms, rows, wall ms, rows before)] of rounds that follow one of the same streams, what was seen)."""
    out, seen, prev = [], {"rounds": 0, "crowded": 0, "unchained": 0}, None
    for g in rounds(trace, gap):
        seen["rounds"] += 1
        seen["crowded"] += len(g) > streams
        if len(g) == streams:
            if prev and len(prev) == streams and all(1 <= b[1] - a[1] <= a[2] for a, b in zip(prev, g)):
                out.append((g[0][0], sum(x[2] for x in g), g[0][0] - prev[0][0], sum(x[2] for x in prev)))
            else:
                seen["unchained"] += 1
        prev = g
    return out, seen
