"""Runs a calibration: per start a test copy of serve.conf, both ranks up by the kit's scripts, probe.py, both down."""
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time

from . import box as onbox
from . import conf
from .conf import Refused

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "dsv41-hip")
SSH = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3"]
BOOT = "import sys,json;exec(json.loads(sys.stdin.readline()))"   # the one command a login shell ever sees; the program comes as the first line
WORD = "STRIXFOLD-BOX "
ENGINES, LOCK, GRACE_S = onbox.ENGINES, onbox.LOCK, onbox.GRACE_S
LEASE_S = 90      # a guard waits this long for a sign of life
PULSE_S = 15
READY_S = 600     # loading the weights
GPU_GIB = 16      # a desktop takes a few; a server several times this
FOLDER = "tfp/run/calibrate"   # under each box's $HOME


def source(name):
    with open(os.path.join(HERE, name)) as f:
        return f.read()


class Boxes:
    """This box (rank 1's) and rank 0's, each running box.py."""
    def __init__(self, host):
        self.host, self.err = host, ""

    def command(self, box):
        return [sys.executable, "-I", "-c", BOOT] if box == 1 else [*SSH, "--", self.host, f"exec python3 -I -c '{BOOT}'"]

    def python(self, box, code, timeout):
        """Runs a program on a box and returns what it printed; its own session, so Ctrl-C reaches this tool only."""
        p = subprocess.run(self.command(box), input=json.dumps(code) + "\n", capture_output=True, text=True, errors="replace", timeout=timeout, start_new_session=True)
        self.err = p.stderr or ""
        return p.stdout

    def call(self, box, do, timeout=60, **what):
        out = self.python(box, source("box.py") + f"\nserve(json.loads({json.dumps({'do': do, 'with': what})!r}))\n", timeout)
        for line in reversed(out.splitlines()):
            if line.startswith(WORD):
                r = json.loads(line[len(WORD):])
                if "trouble" in r:
                    raise Refused(f"rank {box}'s box: {r['trouble']}")
                return r["ok"]
        raise Refused(f"rank {box}'s box did not answer: {self.err.strip()[-300:] or 'is python3 installed there, and does ssh work without a password?'}")

    def pulse(self, box, folder):
        """A long-lived renewal of a start's lease: write a line to its stdin."""
        p = subprocess.Popen(self.command(box), stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, start_new_session=True)
        p.stdin.write(json.dumps(source("box.py") + f"\npulse({folder!r})\n") + "\n")
        p.stdin.flush()
        return p


def apart(boxes):
    """Refuses to run on rank 0's box: from there the ssh to RANK0_HOST leads back to the same box."""
    a, b = (boxes.call(box, "machine") for box in (0, 1))
    if a == b:
        raise Refused(f"RANK0_HOST ({boxes.host}) is this box: run this on rank 1's box, where first_light.sh runs. Nothing was started")


def idle(boxes, need_gib, port, say=lambda text: None, link=None):
    """Refuses unless both boxes are free: no engine, busy GPU, GPU lock or listener, and enough memory."""
    said = {}
    for box in (0, 1):
        x = said[box] = boxes.call(box, "look", port=port, names=list(ENGINES), lock=LOCK, link=link)
        name = f"rank {box}'s box"
        if x["python"] < [3, 9] or not x["pidfd"] or not x["proc"]:
            raise Refused(f"{name} needs Linux 5.3 or later and Python 3.9 or later (it has {'.'.join(map(str, x['python']))})")
        if x["missing"]:
            raise Refused(f"{name} has no {', '.join(x['missing'])}, which the kit's scripts use")
        if x["engines"]:
            raise Refused(f"a server is running on {name}: {', '.join(x['engines'])}. This tool never stops one: stop it yourself, run this again, then start it again")
        if x["lock"]:
            raise Refused(f"the GPU lock of {name} is held: something else is using its GPU")
        if box == 0 and x["listening"]:
            raise Refused(f"something already listens on port {port} of {name}; choose another with --port")
        if box == 0 and x["link"]:
            raise Refused(f"something already listens on the ranks' link port {link} (TP_PORT) of {name}")
        if (x["gpu_gib"] or 0) > GPU_GIB:
            raise Refused(f"something uses {x['gpu_gib']} GiB of GPU memory on {name}: a server that cannot be seen from here (outside this container, or another user's)?")
        if x["free_gib"] is None or x["free_gib"] < need_gib + 8:
            raise Refused(f"{name} has {x['free_gib']} GiB free; a rank needs {need_gib} + 8 GiB")
        if x["busy"] is None:
            say(f"note: {name} does not say how busy its GPU is")
        elif x["busy"] > 20:
            raise Refused(f"something else keeps the GPU of {name} {x['busy']} % busy")
        if not x["timeout"] or not x["env"]:
            raise Refused(f"{name} has no working timeout (coreutils); it bounds how long a test server can live")
    return said


def changes(c, arm, port, folder, deadline_s, table, rids, said):
    """What a start's test copy sets besides the user's own configuration."""
    n = max(1, conf.number(c, "STREAMS", 1))
    out = {"SERVE_HOST": "127.0.0.1", "SERVE_PORT": port, "RUN_ROOT": f"$HOME/{folder}/run", "PARALLEL": n, "TRACE_ROUNDS": 1, "ROUND_LOGITS_SHA": "", "WINDOW_LOGITS": "", "TEST_FAULT": "", "FROZEN_TIMING": 1,
           "ROUND_MS": conf.dump(table), "FIX_K": "" if arm is None else arm, "DRAFT_BYPASS_AT": 0, "BENCH": 0, "PROMPT_DISK_GIB": 0, "LOCK_WAIT_S": 20}
    for r in (0, 1):   # the run's mark, and an end to the rank even if everything else is gone
        out[f"WRAP{r}"] = f"{said[r]['env']} {onbox.MARK}={rids[r]} {said[r]['timeout']} -s TERM -k 90 {int(deadline_s)}"
    if conf.number(c, "PROMPT_CACHE_GIB", 0.0) <= 0:
        out["PROMPT_CACHE_GIB"] = 2
    return out


def understood(boxes, text, c):
    """The configuration as both boxes' bash has it; refuses one that this tool read differently or that differs."""
    a, b = (boxes.call(box, "flat", text=text, rank=box) for box in (0, 1))
    for box, got in ((0, a), (1, b)):
        for k in (*conf.KEYS, "TP_PORT"):
            if got.get(k, "") != c.get(k, ""):
                raise Refused(f"rank {box}'s box reads {k} as {got.get(k, '')!r} and this tool as {c.get(k, '')!r}: write it as a plain {k}=value line in a copy and give that with --conf. Nothing was started")
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            raise Refused(f"{k} comes out differently on the two boxes ({a.get(k)!r}, {b.get(k)!r}): the kit wants one configuration for both. Nothing was started")
    return conf.derived("# the settings of serve.conf, as bash has them", a)


def confirmed(boxes, folder, want):
    """Refuses a test copy that lacks the test's settings on a box; -> {box: (DEPLOY_DIR there, SPAWN_UNIT)}."""
    out = {}
    for box in (0, 1):
        got = boxes.call(box, "effective", folder=folder, rank=box, keys=[*want, "DEPLOY_DIR", "SPAWN_UNIT"])
        bad = [k for k in want if got.get(k) != str(want[k])]
        if bad:
            raise Refused(f"this configuration does not let {bad[0]} be set for a test on rank {box}'s box (does it return or exit early, or wait for input?): nothing was started")
        out[box] = got["DEPLOY_DIR"], got["SPAWN_UNIT"] == "1"
    return out


def same(a, b, want, text):
    """Refuses unless the kit's loader made the same test server on both boxes (a, b: their resolved-rankN.json)."""
    for name, x, y in (("deployed commit", a["deploy"]["commit"], b["deploy"]["commit"]), ("kit", a["kit_manifest_sha256"], b["kit_manifest_sha256"]), ("configuration", a["config_sha256"], b["config_sha256"])):
        if x != y:
            raise Refused(f"the two boxes differ in their {name}: {str(x)[:12]} and {str(y)[:12]}")
    argv = dict(zip(a["argv"], a["argv"][1:]))
    if a["config_sha256"] != hashlib.sha256(text.encode()).hexdigest() or (argv.get("--host"), argv.get("--port")) != ("127.0.0.1", str(want["SERVE_PORT"])) or \
            any(x["env"].get("TF_DS_ROUND_MS") != want["ROUND_MS"] or any(k.startswith("TF_DS_PROMPT_DISK") for k in x["env"]) for x in (a, b)):
        raise Refused("the kit did not take the test's settings from the test copy: nothing was started")


def explore(rows):
    """The table every free start drafts with, whatever the user's is, so that the drafts alone decide the widths."""
    return [30 + 5.5 * i for i in range(rows)]


def sources(c):
    """Refuses a configuration this tool cannot run by itself."""
    if c.get("DRAFTS", "1") != "1":
        raise Refused("DRAFTS is off: without drafts every round has one row a stream and ROUND_MS is not used")
    if c.get("WORLD", "2") != "2":
        raise Refused("the kit's scripts run the two-box server; for another one start it yourself and use --attach")
    if c.get("WRAP0") or c.get("WRAP1"):
        raise Refused("WRAP0 / WRAP1 is set (a profiler?): it would be part of every round")
    if not c.get("RANK0_HOST"):
        raise Refused("RANK0_HOST is not set")
    if not os.path.exists(os.path.join(KIT, "serve-rank1.sh")):
        raise Refused("tools/dsv41-hip/serve-rank1.sh is missing: run this from a clone of the repository")


class Signals:
    """Ctrl-C, SIGTERM, SIGHUP: the first stops the measuring; later ones, or any in a teardown, only wait."""
    def __init__(self):
        self.closing, self.asked, self.old = False, False, {}

    def __enter__(self):
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            self.old[s] = signal.signal(s, self.hear)
        return self

    def __exit__(self, *_):
        for s, h in self.old.items():
            signal.signal(s, h)

    def hear(self, sig, _frame):
        first, self.asked = not self.asked, True
        if first and not self.closing:
            self.closing = True
            raise KeyboardInterrupt(signal.Signals(sig).name)


class Start:
    """One server start as it lives on both boxes."""
    def __init__(self, run, s):
        self.folder, self.port, self.unit = f"{run.folder}/{s['id']}", run.plan["port"], False
        self.rids = [f"{run.id}-{s['id']}-r{b}" for b in (0, 1)]


class Run:
    def __init__(self, text, c, plan, name, say, conf_path=None):
        self.again = f" --conf {shlex.quote(conf_path)}" if conf_path else ""
        self.text, self.c, self.plan, self.say = text, c, plan, say
        self.id, self.boxes = name, Boxes(c["RANK0_HOST"])
        self.folder = f"{FOLDER}/{name}"
        self.open, self.left_behind, self.killed, self.commit, self.deployed, self.signals = [], False, False, None, None, Signals()

    def kit(self, box, st, script, *args, timeout=120):
        r = self.boxes.call(box, "kit", timeout + 30, folder=st.folder, rid=st.rids[box], script=script, args=list(args), limit_s=timeout, lock=LOCK)
        with open(os.path.join(self.out, f"{os.path.basename(st.folder)}-rank{box}.log"), "a") as f:
            f.write(f"== {os.path.basename(script)} {' '.join(args)}: {r['rc']}\n{r['out']}\n")
        if r["rc"] != 0:
            raise Refused(f"rank {box}: {args[0]} failed: {'it took too long; ' if r['rc'] is None else ''}{r['out'].strip()[-300:] or 'without a word (status %s)' % r['rc']}")

    def up(self, st, s):
        """Both ranks started, and the lease kept from here on."""
        said = idle(self.boxes, conf.number(self.c, "PEAK_GIB", 101), st.port, link=conf.number(self.c, "TP_PORT", 0))
        deadline = s["deadline_s"] + READY_S + 400
        want = changes(self.c, s["forced"], st.port, st.folder, deadline, s["table"], st.rids, said)
        text = conf.derived(self.text, want)
        for box in (0, 1):
            self.boxes.call(box, "prepare", folder=st.folder, text=text)
        at = confirmed(self.boxes, st.folder, want)
        st.unit = at[0][1] or at[1][1]
        for box in (0, 1):
            self.boxes.call(box, "spawn_guard", folder=st.folder, rid=st.rids[box], code=source("box.py"), lease_s=LEASE_S, deadline_s=deadline + 60, unit=at[box][1], lock=LOCK, grace_s=GRACE_S)
        Pulse(self.boxes, st)
        for box in (0, 1):   # in a second connection: the first one's end must not have taken it along
            if self.boxes.call(box, "alive", rid=st.rids[box])[1] != 1:
                raise Refused(f"the guard on rank {box}'s box did not stay (does logind end a session's programs? then set SPAWN_UNIT=1): nothing was started")
        kit = [os.path.join(at[0][0], "tools", "dsv41-hip", "serve-rank0.sh"), os.path.join(KIT, "serve-rank1.sh")]
        for box in (0, 1):
            self.kit(box, st, kit[box], "check")
        got = [self.boxes.call(box, "resolved", folder=st.folder, rid=st.rids[box], rank=box) for box in (0, 1)]
        same(*got, want, text)
        for box in (0, 1):
            self.kit(box, st, kit[box], "lock", "20")
        for box in (1, 0):   # rank 1 loads, then waits for rank 0's link
            self.kit(box, st, kit[box], "start", "--locked")
            time.sleep(1)
            if self.boxes.call(box, "alive", rid=st.rids[box])[0] < 1:
                raise Refused(f"rank {box} ended at once (or lost this run's mark). Its log: {self.boxes.call(box, 'last_words', folder=st.folder, rid=st.rids[box], rank=box) or 'empty'}")
        self.unchanged([self.boxes.call(box, "resolved", folder=st.folder, rid=st.rids[box], rank=box) for box in (0, 1)])

    def unchanged(self, got):
        """Refuses ranks that are not the last start's program; got: what the kit wrote down as it started them."""
        now = [(x["deploy"]["commit"], x["kit_manifest_sha256"], x.get("binary_sha256"), x.get("rank_cache_files")) for x in got]
        if self.deployed not in (None, now):
            raise Refused("another version was deployed since the last start: the starts would not measure the same server")
        self.deployed, self.commit = now, now[0][0]

    def one(self, s):
        """One server start, measured and taken down."""
        st = Start(self, s)
        self.open.append(st)
        try:
            self.up(st, s)
            return self.measure(s, st)
        finally:
            self.end(st)

    def end(self, st):
        """Always runs to its end: a signal that comes now is kept for later."""
        while st in self.open:
            try:
                self.signals.closing = True
                self.down(st)
            except KeyboardInterrupt:
                continue
        if not self.signals.asked:
            self.signals.closing = False

    def down(self, st):
        """Ends a start on both boxes and removes it from self.open, or leaves it there and says so."""
        if getattr(st, "pulse", None):
            st.pulse.stop()
        why, until = {0: "", 1: ""}, time.monotonic() + LEASE_S + 2 * GRACE_S
        while why:
            for box in sorted(why):
                try:
                    r = self.boxes.call(box, "sweep", timeout=2 * GRACE_S + 90, folder=st.folder, rid=st.rids[box], port=st.port if box == 0 else None, unit=st.unit, names=list(ENGINES), lock=LOCK, grace_s=GRACE_S)
                    self.killed = self.killed or r["killed"]
                    if not r["left"]:
                        del why[box]
                        continue
                    why[box] = "; ".join(r["left"])
                except (Refused, subprocess.TimeoutExpired, OSError) as e:
                    why[box] = f"it cannot be asked ({e})"[:300]
            if why and time.monotonic() > until:
                break
            if why:
                time.sleep(5)
        if why:
            self.left_behind = True
            for box, x in why.items():
                self.say(f"WARNING: rank {box}'s box did not confirm that the test server is gone: {x}")
            self.say(f"Its guard keeps trying to end it; it begins within {round(LEASE_S / 60 + 0.5)} minutes. Before you start your own server, ask again until this says that all is gone:\n  ./strixfold calibrate --cleanup {self.id}{self.again}")
        self.open.remove(st)

    def measure(self, s, st):
        """probe.py waits for the server, measures, and prints numbers."""
        plan = {"url": f"http://127.0.0.1:{st.port}", "log": f"~/{st.folder}/run/{st.rids[0]}/rank0.log", "model": self.c.get("SERVE_NAME"),
                "groups": s["groups"], "warm": s["warm"], "deadline_s": s["deadline_s"], "rid": st.rids[0], "port": st.port, "ready_s": READY_S}
        side = subprocess.Popen([sys.executable, "-I", "-c", SIDE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, start_new_session=True)
        try:
            out = self.boxes.python(0, probing(plan), READY_S + s["deadline_s"] + 60)
        finally:
            other, _ = side.communicate("", timeout=20)
        return collect(out, s, [json.loads(x) for x in other.splitlines() if x.startswith("[")], err=self.boxes.err)

    def all(self, doc, out):
        """Every start of the plan, the document written after each (a later failure costs only its own start)."""
        self.out, reserved = out, False
        with self.signals:
            try:
                self.text = understood(self.boxes, self.text, self.c)
                for box in (0, 1):
                    self.boxes.call(box, "reserve", folder=self.folder)
                reserved = True
                for i, s in enumerate(self.plan["starts"]):
                    if self.killed or self.signals.asked:   # after a rank that had to be killed the GPU may need minutes (docs/FRAMEWORK-DESKTOP.md)
                        raise Refused("stopped" if self.signals.asked else "a rank of the last start had to be killed; no further start right after that")
                    self.say(f"start {i + 1} of {len(self.plan['starts'])} ({s['id']})")
                    doc["starts"].append(self.one(s))
                    doc["server"]["commit"] = self.commit
                    doc["complete"] = not self.left_behind and len(doc["starts"]) == len(self.plan["starts"]) and all(x["ok"] for x in doc["starts"])
                    save(doc, out)
                    if self.left_behind:
                        raise Refused("the last start's end was not confirmed")
            finally:
                for st in list(self.open):
                    self.end(st)
                if reserved and not self.left_behind:
                    finished(self.boxes, self.folder, self.say)
        if self.signals.asked:
            raise KeyboardInterrupt
        return doc


class Pulse(threading.Thread):
    """Renews a start's lease on both boxes until stop(). A connection that broke is made again."""
    def __init__(self, boxes, st):
        super().__init__(daemon=True)
        self.boxes, self.st, self.over, self.lines = boxes, st, threading.Event(), {}
        st.pulse = self
        self.start()

    def run(self):
        while not self.over.is_set():
            for box in (0, 1):
                try:
                    if box not in self.lines or self.lines[box].poll() is not None:
                        self.lines[box] = self.boxes.pulse(box, self.st.folder)
                    self.lines[box].stdin.write("\n")
                    self.lines[box].stdin.flush()
                except OSError:
                    self.lines.pop(box, None)
            self.over.wait(PULSE_S)

    def stop(self):
        self.over.set()
        self.join(10)
        for p in self.lines.values():
            p.kill()
            p.wait()
            try:
                p.stdin.close()
            except OSError:
                pass
        self.lines = {}


def finished(boxes, folder, say):
    """Tells both boxes that nothing of a run is left; until then --clean keeps its folders."""
    try:
        for box in (0, 1):
            boxes.call(box, "finish", folder=folder)
    except (Refused, subprocess.TimeoutExpired, OSError) as e:
        say(f"note: the run's folder was not marked as finished ({e})")


def cleanup(host, name, say):
    """Ends whatever is left of a run on both boxes. -> True when each box says that nothing is."""
    if not re.fullmatch(r"\d{8}T\d{6}Z[0-9a-f]{4}", name):
        raise Refused("--cleanup takes the name of a run, e.g. 20260131T120000Zab12")
    boxes, good, there = Boxes(host), True, []
    apart(boxes)
    for box in (0, 1):
        try:
            found = boxes.call(box, "starts", folder=f"{FOLDER}/{name}")
            there += [box] if found is not None else []
            for s in found or []:
                r = boxes.call(box, "sweep", timeout=2 * GRACE_S + 90, folder=f"{FOLDER}/{name}/{s}", rid=f"{name}-{s}-r{box}", port="its own" if box == 0 else None, unit=None, names=list(ENGINES), lock=LOCK, grace_s=GRACE_S)
                good = good and not r["left"]
                say(f"rank {box}'s box, {s}: {'; '.join(r['left']) or 'gone'}")
        except (Refused, subprocess.TimeoutExpired, OSError) as e:
            good = False
            say(f"rank {box}'s box: {e}")
    if good and not there:
        raise Refused(f"no run {name} on either box")
    if len(there) == 1:   # reserve makes the folder on both
        good = False
        say(f"rank {1 - there[0]}'s box knows no run {name}: is this still the box it ran on ({host} is rank 0's now)?")
    if good:
        finished(boxes, f"{FOLDER}/{name}", say)
    return good


def clean(host, say):
    """Removes the test folders of runs that ended, on both boxes. -> True when each box did it."""
    boxes, good = Boxes(host), True
    apart(boxes)
    for box in (0, 1):
        try:
            gone, kept = boxes.call(box, "clean", folder=FOLDER)
        except (Refused, subprocess.TimeoutExpired, OSError) as e:
            good = False
            say(f"rank {box}'s box: {e}")
            continue
        say(f"rank {box}'s box: {len(gone)} run folder(s) removed" + (f"; not known to have ended (--cleanup RUN ends one): {', '.join(kept)}" if kept else ""))
    return good


def probing(plan):
    """box.py and probe.py as one program with its plan."""
    return source("box.py") + "\n" + source("probe.py") + f"\nsys.exit(main(json.loads({json.dumps(plan)!r})))\n"


# rank 1's own temperatures, read here until stdin closes
SIDE = """
import glob, json, select, sys, time
def one(p, k):
    for f in sorted(glob.glob('/sys/class/drm/card*/device/hwmon/hwmon*/' + p)):
        try: return round(int(open(f).read()) / k, 1)
        except (OSError, ValueError): pass
while not select.select([sys.stdin], [], [], 2)[0]:
    print(json.dumps([1, round(time.time() * 1000), one('power1_average', 1e6), one('temp1_input', 1e3), one('freq1_input', 1e6)]), flush=True)
"""


def collect(text, s, other=(), frozen=True, err=""):
    """probe.py's lines as one start of the measurement file; times count from its first round."""
    ev = []
    for x in text.splitlines():
        try:
            e = json.loads(x)
        except ValueError:
            continue
        if isinstance(e, dict) and "ev" in e:   # not a line of a login script
            ev.append(e)
    stop = [e["why"] for e in ev if e.get("ev") == "refused"]
    if stop or not any(e.get("ev") == "done" for e in ev):
        raise Refused(f"the measurement stopped: {stop[0] if stop else 'the probe ended early ' + err.strip()[-300:]}")
    trace = [x for e in ev if e["ev"] == "trace" for x in e["v"]]
    if not trace:
        raise Refused("the measurement stopped: the server's log showed no rounds")
    t = trace[0][0]
    groups = []
    for e in ev:
        if e["ev"] != "group":
            continue
        ok = all("error" not in r for r in e["requests"])
        g = {k: e[k] for k in ("name", "streams", "context", "requests")}
        g["context"] = "short" if not e["context"] else str(e["context"])
        g["t0"] = round(max(r["first"] for r in e["requests"]) - t, 2) if ok else None
        g["t1"] = round(min(r["last"] for r in e["requests"]) - t, 2) if ok else None
        g["requests"] = [{k: v for k, v in r.items() if k not in ("first", "last")} for r in e["requests"]]
        groups.append(g)
    sens = [[0, round(e["t"] - t)] + e["v"][:3] for e in ev if e["ev"] == "sensors"] + [[b, round(x - t)] + v for b, x, *v in other]
    seen = [(e["connections"] or 0, e["ours"]) for e in ev if e["ev"] == "sensors"]   # between groups one of ours may still be closing: two looks in a row
    most = max([0] + [n - ours for n, ours in seen if ours] + [min(a, b) for (a, x), (b, y) in zip(seen, seen[1:]) if x == y == 0])
    return {"id": s["id"], "forced": s["forced"], "frozen": frozen, "groups": groups, "trace": [[round(a - t, 2), b, c] for a, b, c in trace], "sensors": sens, "strangers": most, "ok": next(e["ok"] for e in ev if e["ev"] == "done"),
            "late_polls": next(e["late"] for e in ev if e["ev"] == "done"), "ready_s": next((e["s"] for e in ev if e["ev"] == "ready"), None),
            "health": {k: v for e in ev if e["ev"] == "health" for k, v in e.items() if k in ("streams", "context", "connections") and isinstance(v, int)}}


def save(doc, out):
    p = os.path.join(out, "measurements.json")
    with open(p + ".new", "w") as f:
        json.dump(doc, f, separators=(",", ":"))
    os.replace(p + ".new", p)
    return p


def attach(url, log, host, s, say):
    """Measure a server the user started for this: one start. Nothing is started, stopped or changed."""
    if not re.match(r"http://[\w.\-\[\]:]+$", url):
        raise Refused("--attach takes http://HOST:PORT")
    boxes = Boxes(host)
    plan = {"url": url, "log": log, "model": None, "groups": s["groups"], "warm": s["warm"], "deadline_s": s["deadline_s"]}
    say("measuring")
    return collect(boxes.python(0 if host else 1, probing(plan), s["deadline_s"] + 60), s, frozen=None, err=boxes.err)
