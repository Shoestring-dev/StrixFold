"""serve.conf: read without running it, checked as the engine does, written only as a test copy or a snippet."""
import math
import re
import shlex

SPARK = [30.0, 35.2, 39.9, 44.9, 48.6, 52.1, 55.6, 59.1, 62.7, 66.3, 69.6, 72.9, 75.5, 78.2, 81.3, 84.4, 87.5, 90.6, 93.7, 96.8, 99.9, 103.0, 106.1, 109.2]
MOST_ROWS = 48  # scheduler_costs.zig max_rows
KEYS = ("WORLD", "RANK0_HOST", "TRANSPORT", "TP_STRIPE", "ROUND_ROWS", "STREAMS", "PARALLEL", "CONTEXT", "POOL", "DRAFTS", "DRAFT_BYPASS_AT", "DRAFT_TEMPERATURE", "TEMPERATURE", "ROUND_MS", "DRAFT_MS",
        "FIX_K", "FROZEN_TIMING", "TRACE_ROUNDS", "L2_PREFETCH", "HC_INLINE", "GRAPHS", "AUX", "SERVE_PORT", "SERVE_HOST", "SERVE_NAME", "PEAK_GIB", "PROMPT_CACHE_GIB", "WRAP0", "WRAP1")


class Refused(Exception):
    """The tool will not go on; the message says why and what to do."""


def read(text):
    """{key: value} of the KEY=value lines, the last of each, as the shell would see them where they are plain."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*(?:export\s+)?([A-Z][A-Z0-9_]*)=(.*)$", line)
        if not m:
            continue
        try:
            words = shlex.split(m[2], comments=True)
        except ValueError:
            continue
        out[m[1]] = words[0] if words and not m[2][:1].isspace() else ""
    return out


def number(c, key, default):
    v = c.get(key, "")
    try:
        x = type(default)(v) if v != "" else default
        if not math.isfinite(x) or x < 0:
            raise ValueError
        return x
    except ValueError:
        raise Refused(f"{key}={v} is not a number")


def prices(text):
    """A ROUND_MS value as the engine parses it: 1 to 48 finite numbers above 0. Raises Refused."""
    try:
        v = [float(x) for x in text.split(",")]
    except ValueError:
        raise Refused(f"not a ROUND_MS table: {text[:60]!r}")
    if not 1 <= len(v) <= MOST_ROWS or not all(math.isfinite(x) and x > 0 for x in v):
        raise Refused("ROUND_MS needs 1 to 48 finite numbers above 0")
    return v


def current(c):
    """(table, DRAFT_MS) a conf serves with; the engine's own reference table where it has none."""
    return (prices(c["ROUND_MS"]) if c.get("ROUND_MS") else list(SPARK)), number(c, "DRAFT_MS", 3.5)


def full(t, rows):
    """The table for 1..rows as the engine reads it: the last entry again past its end."""
    return [t[min(i, len(t) - 1)] for i in range(rows)]


def dump(t):
    """The table as a ROUND_MS value, checked by reading it back."""
    s = ",".join(f"{x:.2f}" for x in t)
    v = prices(s)
    if any(b <= a for a, b in zip(v, v[1:])):
        raise Refused("the table does not rise with every row")
    return s


def derived(text, changes):
    """A test copy of a conf: its own text, then the changes (in a sourced file the last assignment counts)."""
    return text.rstrip("\n") + "\n\n# strixfold calibrate: a test copy, safe to delete\n" + "".join(f"{k}={shlex.quote(str(v)) if v != '' else ''}\n" for k, v in changes.items())
