"""The measuring part, on rank 0's box after box.py in one program: sends the requests and times the log's rounds."""
import glob
import http.client
import json
import os
import re
import sys
import threading
import time
import urllib.parse

TASKS = [
    "Write a Python class implementing an LRU cache with get and put in O(1), with type hints, a docstring and a short usage example. Then explain how you would make it thread safe.",
    "A train leaves at 9:40 and travels 212 km at 84 km/h, then waits 25 minutes, then travels 97 km at 61 km/h. When does it arrive? Work it out step by step and check the result another way.",
    "Explain to a new manager why code review slows teams down in the short term but speeds them up over a year. Give concrete examples from a team of six.",
    "List twelve common causes of a memory leak in a long-running server. For each one give a sign to look for and a way to fix it, as JSON objects with the keys cause, sign and fix.",
    "Describe how a sailing boat can move against the wind, first for a ten year old, then for an engineer, with the forces involved.",
    "Summarise the causes and the course of the French Revolution for a school class in about five paragraphs, then give eight questions a teacher could ask.",
    "Write a bash script that finds the ten largest files below a folder, skips version control folders and prints sizes in a readable form. Explain every line.",
    "Write a short story of two pages about a lighthouse keeper who finds a radio that receives tomorrow's weather report.",
    "Compare renting and buying a flat over fifteen years for a couple with savings of 60,000. State your assumptions, show the numbers in a table and draw a conclusion.",
    "Translate this into German, French and Spanish and comment on the difficult places: 'The meeting was put off because nobody had thought to book the room, which, in hindsight, was just as well.'",
    "Write a SQL schema for a small library (books, members, loans, fines) and five useful queries over it. Comment every table and every query.",
    "Plan a week of dinners for four people, two of them vegetarian, on a budget of 90 a week. Give the shopping list by shop section and the cost of each meal.",
    "Explain how a relational database keeps its data safe when the power fails in the middle of a write: the log, the checkpoint and the recovery, step by step.",
    "Write a JavaScript function that parses a cron expression with five fields and returns the next run time after a given date. Handle ranges, lists and steps, and show three tests.",
    "Write a polite but firm letter to a landlord who has not repaired the heating for three weeks. Then write a shorter second version for a text message.",
    "Prove that the square root of two is irrational, then show how the same argument works for every prime and where it fails for four.",
    "Describe the way of a letter through a post office around 1900, from the box at the corner to the door, as a guide in a museum would tell it.",
    "Compare three ways to store passwords in a web application, say which one to use, and show the code for creating and checking a password in Go.",
    "Give a beginner a ten week plan for running five kilometres, as a table with three sessions a week, and explain how to go on after a missed week.",
    "Explain what inflation is with the example of a bakery, then discuss what a central bank can do about it and whom each measure hurts.",
    "Write a dialogue between two engineers who disagree about splitting a large program into services. Both should have good arguments, and it should end with a decision.",
    "Design a REST interface for booking meeting rooms: list the paths, the fields, the errors, and an example request and reply for each one.",
    "Describe how bees decide on a new nest site, what computer scientists have learnt from that, and where the comparison breaks down.",
    "Make a checklist for moving a small office to a new building in eight weeks, ordered by week, with who is responsible and what usually goes wrong.",
]
START = time.time() - time.monotonic()


def clock():
    """Seconds since 1970 that never jump: the log lines and the replies are put on one steady clock."""
    return START + time.monotonic()


def say(**x):
    sys.stdout.write(json.dumps(x) + "\n")
    sys.stdout.flush()


def count(x):
    """A server's number, or None: nothing else of a reply gets through."""
    return x if isinstance(x, int) and not isinstance(x, bool) and x >= 0 else None


def filler(tokens, seed):
    """About `tokens` tokens of plain text that does not repeat line by line."""
    out, n, x = [], 0, seed * 7919 + 17
    nouns = ("harbour", "ledger", "engine", "orchard", "signal", "archive", "bridge", "lantern", "workshop", "canal", "meadow", "printer")
    verbs = ("records", "carries", "repairs", "measures", "follows", "crosses", "stores", "lights", "counts", "supplies")
    while n < tokens:
        x = (x * 1103515245 + 12345) % 2 ** 31
        out.append(f"Entry {len(out) + 1}: the {nouns[x % 12]} of district {x // 97 % 900 + 100} {verbs[x // 7 % 10]} {x // 13 % 5000} units for the {nouns[x // 31 % 12]} near gate {x // 59 % 80}.")
        n += 25
    return "\n".join(out)


class Follow(threading.Thread):
    """The log's verify lines as they are written, each with the time it was seen, without its token ids."""
    line = re.compile(rb'\{"verify": (\d+), "rows": (\d+)[,}]')

    def __init__(self, path):
        super().__init__(daemon=True)
        self.f, self.seen, self.halt, self.late = open(path, "rb"), [], False, 0
        self.f.seek(0, os.SEEK_END)

    def run(self):
        rest, last = b"", clock()
        while True:
            over = self.halt   # looked at before the last read: nothing written until then is lost
            new = self.f.read()
            now = clock()
            if now - last > 0.005:
                self.late += 1
            last = now
            if not new:
                if over:
                    return
                time.sleep(0.0005)
                continue
            *lines, rest = (rest + new).split(b"\n")
            for x in lines:
                m = self.line.search(x)
                if m:
                    self.seen.append((round(now * 1000, 2), int(m[1]), int(m[2])))


def sensors():
    """[power W, temperature C, GPU clock MHz, free GiB, load] of this box; None where the system does not say."""
    def one(pattern, scale):
        for p in sorted(glob.glob(pattern)):
            try:
                with open(p) as f:
                    return round(int(f.read()) / scale, 1)
            except (OSError, ValueError):
                continue
        return None
    hw, free = "/sys/class/drm/card*/device/hwmon/hwmon*/", None
    try:
        with open("/proc/meminfo") as f:
            free = round(int(re.search(r"MemAvailable:\s+(\d+)", f.read())[1]) / 1048576, 1)
    except (OSError, TypeError):
        pass
    power = one(hw + "power1_average", 1e6)
    return [power if power is not None else one(hw + "power1_input", 1e6), one(hw + "temp1_input", 1e3), one(hw + "freq1_input", 1e6), free, round(os.getloadavg()[0], 1)]


class Server:
    def __init__(self, url, model, door=None):
        u = urllib.parse.urlparse(url)
        self.at, self.model, self.door = (u.hostname, u.port or 80), model, door   # door: box.py's, for a server of our own

    def connection(self, timeout):
        c = http.client.HTTPConnection(*self.at, timeout=timeout)
        if self.door:
            self.door.connect(c)
        return c

    def health(self):
        c = self.connection(10)
        try:
            c.request("GET", "/health")
            return json.loads(c.getresponse().read())
        finally:
            c.close()

    def ask(self, messages, tokens, seed, temperature, timeout, gate=None):
        """One streamed reply: its times and the server's own counts. Nothing of its text is kept."""
        body = {"model": self.model, "messages": messages, "max_tokens": tokens, "seed": seed, "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
        if temperature is not None:
            body["temperature"] = temperature
        r, done = {"first": None, "last": None}, False
        if gate:
            gate.wait(30)
        c = self.connection(timeout)
        try:
            c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            f = c.getresponse()
            if f.status != 200:
                raise RuntimeError(f"HTTP {f.status}")
            for raw in f:
                x = raw.strip()
                if x == b"data: [DONE]":
                    done = True
                    break
                if not x.startswith(b"data:"):
                    continue
                now, ev = clock() * 1000, json.loads(x[5:])
                if "error" in ev:
                    raise RuntimeError("the server reported an error")
                if any((ch.get("delta") or {}).get(k) for ch in ev.get("choices") or [] for k in ("content", "reasoning_content", "tool_calls")):
                    r["first"], r["last"] = r["first"] or now, now
                if ev.get("usage"):
                    r["prompt_tokens"], r["completion_tokens"] = count(ev["usage"].get("prompt_tokens")), count(ev["usage"].get("completion_tokens"))
                    r["cached_tokens"] = count((ev["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"))
                for k in ("rounds", "drafted", "accepted"):
                    if (ev.get("speculative") or {}).get(k) is not None:
                        r[k] = count(ev["speculative"][k])
        finally:
            c.close()
        if not done or r["first"] is None:
            raise RuntimeError("the reply ended early")
        return r


def ready(srv, door, rid, seconds):
    """Waits for the server this run started. None, or why it will not come."""
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        who = door.look()
        if who == "other":
            return f"another program listens on port {door.port}: nothing was sent to it (choose another with --port)"
        if who == "ours":
            try:
                if srv.health().get("status") == "ok":
                    return None
            except (OSError, ValueError, RuntimeError, http.client.HTTPException):
                pass
        if not any(k == "rank" for k, _ in owned(rid).values()):   # noqa: F821 - box.py, in the same program
            return "rank 0 ended while it was starting; its log is in the run folder on its box"
        time.sleep(1)
    return f"the server was not ready within {seconds} s"


def main(plan):
    door = Door(plan["rid"], plan["port"]) if plan.get("rid") else None   # noqa: F821 - box.py
    srv = Server(plan["url"], plan.get("model"), door)
    if door:
        t = time.monotonic()
        why = ready(srv, door, plan["rid"], plan["ready_s"])
        if why:
            say(ev="refused", why=why)
            return 3
        say(ev="ready", s=round(time.monotonic() - t, 1))
    end = time.monotonic() + plan["deadline_s"]
    log = Follow(os.path.expanduser(plan["log"]))
    log.start()
    alive, mine = [True], [0]

    def watch():
        while alive[0]:
            try:
                n = (srv.health().get("live") or {}).get("connections")
            except (OSError, ValueError, RuntimeError, http.client.HTTPException):
                n = None
            say(ev="sensors", t=round(clock() * 1000), v=sensors(), connections=n, ours=mine[0])
            time.sleep(2)

    try:
        h = srv.health()
    except (OSError, ValueError, RuntimeError, http.client.HTTPException) as e:
        say(ev="refused", why=f"the server does not answer /health ({type(e).__name__})")
        return 3
    live = h.get("live") or {}
    srv.model = srv.model or h.get("model")
    say(ev="health", status=h.get("status"), model=h.get("model"), streams=h.get("max_batch_size"), context=h.get("context_length"), connections=live.get("connections"))
    if h.get("status") != "ok" or live.get("connections") or live.get("waiting"):
        say(ev="refused", why="the server is not ready or is answering someone else")
        return 3
    most = max(g["streams"] for g in plan["groups"])
    if h.get("max_batch_size") and h["max_batch_size"] < most:
        say(ev="refused", why=f"the server answers {h['max_batch_size']} chats at once and the plan needs {most}: use --streams")
        return 3
    threading.Thread(target=watch, daemon=True).start()
    texts = {}

    def chat(g, i):
        q = TASKS[(8 * g.get("texts", 0) + (g.get("task", 0) + i) % 8) % len(TASKS)]   # each set has eight of its own
        if not g["context"]:
            return [{"role": "user", "content": q}]
        key = g["context"], g.get("texts", 0)
        if key not in texts:
            texts[key] = filler(key[0], 1 + key[1])
        return [{"role": "user", "content": texts[key] + "\n\nThe log above is only background. " + q}]

    def group(g, keep=True):
        out, gate = [None] * g["streams"], threading.Barrier(g["streams"])

        def one(i):
            try:
                left = end - time.monotonic()
                if left < 5:
                    raise RuntimeError("no time left")
                out[i] = srv.ask(chat(g, i), g["tokens"], g["seed"] + i, g.get("temperature"), left, gate)
            except Exception as e:  # noqa: BLE001 - every failure is reported, none is hidden
                out[i] = {"error": f"{type(e).__name__}: {e}"[:200] if isinstance(e, (OSError, RuntimeError)) else type(e).__name__}
                gate.abort()
        mine[0] = g["streams"]
        ts = [threading.Thread(target=one, args=(i,)) for i in range(g["streams"])]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        mine[0] = 0
        if keep:
            say(ev="group", **{k: g[k] for k in ("name", "streams", "context")}, requests=out)
        return all("error" not in r for r in out)

    if not door:   # a log that moves while its server is idle is another server's
        time.sleep(3)
        if log.seen:
            say(ev="refused", why="the log shows rounds while the server is idle: it is another server's log")
            return 3
    first = {"name": "first", "streams": 1, "context": 0, "tokens": 16, "seed": 1}
    if not group(first, keep=False):
        say(ev="refused", why="a first short request failed")
        return 3
    time.sleep(0.2)
    if not log.seen:   # one request is all that a server of somebody else gets
        say(ev="refused", why="the server's log shows no rounds: it needs TRACE_ROUNDS=1, and the log must be this server's, rank 0's")
        return 3
    for g in plan["warm"]:
        if not group(g, keep=False):
            say(ev="refused", why="a warm-up request failed")
            return 3
    bad = 0
    for g in plan["groups"]:
        bad += not group(g)
        if bad > 1:
            say(ev="refused", why="two groups failed")
            break
    alive[0] = False
    time.sleep(0.2)
    log.halt = True
    log.join(5)
    for i in range(0, len(log.seen), 500):
        say(ev="trace", v=log.seen[i:i + 500])
    say(ev="done", late=log.late, ok=bad == 0)
    return 0 if bad == 0 else 3
