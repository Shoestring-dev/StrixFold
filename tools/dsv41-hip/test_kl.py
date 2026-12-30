#!/usr/bin/env python3
"""test_kl.py: the KL check's tools (docs/KL-CHECK.md) without a pair: kl.py and prompt_kl.py on made-up runs whose answer is known, their
record layout against forced.zig's, and kl/run.sh with two made-up boxes. Needs numpy; without it nothing is tested, and it says so."""
import contextlib
import ctypes
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
KL = HERE / "kl"
sys.dont_write_bytecode = True
sys.path.insert(0, str(KL))

# rank 0's and rank 1's start scripts of the made-up deployment: serve_lib.sh reads the configuration, as it does for a server
RANK = r"""#!/bin/bash
set -euo pipefail
rank=@RANK@ tools=@TOOLS@
source "$tools/serve_lib.sh"
serve_load $rank
RUN=$RUN_ROOT/$RUN_ID; mkdir -p "$RUN"
case $1 in
  start)
    serve_env
    if [ $rank = 0 ]; then
      setsid env -u RUN_ID "${SERVE_ENV[@]}" "$KL_TEST_PYTHON" -B "$tools/test_kl.py" --server "$SERVE_PORT" "$DENSE_FUSE" </dev/null >"$RUN/rank0.log" 2>&1 &
    else  # (rank 1 ends when rank 0 does)
      setsid env -u RUN_ID F="${RUN/node1/node0}/rank0.pid" bash -c 'until [ -s "$F" ]; do sleep 0.2; done; while grep -q ") [^Z]" "/proc/$(cat "$F")/stat"; do sleep 0.2; done' </dev/null >"$RUN/rank1.log" 2>&1 &
    fi
    echo $! >"$RUN/rank$rank.pid";;
  wait-linked) ;;
esac
"""
SSH = r"""#!/bin/bash
# ssh -o OPTION... -n node0 COMMAND
while [ "$1" = -o ]; do shift 2; done
export HOME=$KL_TEST/node0; cd "$HOME"; shift 2
case ${KL_TEST_STUCK:-}$* in 1*rank0.pid*120*) exit 255;; esac  # (the box no longer answers)
exec bash -c "$*"
"""
SCP = r"""#!/bin/bash
# scp -o OPTION... -q FROM... TO, node0:PATH from that box's home
while [ "$1" = -o ]; do shift 2; done
shift; a=()
for x in "$@"; do case $x in node0:/*) x=${x#node0:};; node0:*) x=$KL_TEST/node0/${x#node0:};; esac; a+=("$x"); done
exec cp "${a[@]}"
"""
FLOCK = r"""#!/bin/bash
# flock -w N FILE COMMAND...: no lock of this machine is taken, but it can take a while
[ -z "${KL_TEST_WAIT:-}" ] || sleep "$KL_TEST_WAIT"
shift 3; exec "$@"
"""
SYSTEMCTL = r"""#!/bin/bash
# systemctl --user show -p PROPERTY --value UNIT | stop UNIT: a unit is a file with its directory's name
[ "$2" = show ] || { rm "$KL_TEST/units/$3"; exit; }
[ "$4" = WorkingDirectory ] && cat "$KL_TEST/units/$6" 2>/dev/null || true
"""


def server(port, fuse):
    """A made-up rank 0: at its start it writes the files of its runs (`made` in selftest.py), then it answers with the texts."""
    import selftest
    env = os.environ
    body = open(env["TF_DS_FORCE"], "rb").read()
    texts, sha = json.loads(body)["texts"], hashlib.sha256(body).hexdigest()
    ghost = 0
    if env.get("KL_TEST_FORK"):  # (rank 0 ends when it is first asked, something else answers in its place)
        ghost = os.getpid()
        if os.fork():
            time.sleep(100)
        signal.alarm(8)
    ref = env.get("TF_DS_FORCE_REF")
    if "TF_DS_PREFILL_KL" in env:
        import prompt_kl
        passes = env["TF_DS_PREFILL_KL"].split(",")
        assert passes == ["-", "0", "1"] or len(passes) == 1
        runs, m, _, _ = prompt_kl.made("layer" if passes[0] != "-" else "noise", 5)
        first = ref
        for path, r, how in zip(env["TF_DS_FORCE_OUT"].split(","), [runs[1]] if ref else [runs[0], *runs[2:]], passes, strict=True):
            selftest.write(path, r, m, sha, 64, 61, first, how, prompt_kl.WINDOW)
            first = first or path
        return answer(port, texts, fuse, ghost)
    runs, m = selftest.made("larger" if fuse == "1" else "noise", 5, [len(t["tokens"]) - 1 for t in texts])
    seed = env["TF_DS_NUDGE_SEED"] if "TF_DS_NUDGE" in env else None
    selftest.write(env["TF_DS_FORCE_OUT"], runs[0 if ref is None else 2 + int(seed) if seed else 1], m, sha, 64, 61, ref, f"nudge=2/{seed}" if seed else "")
    answer(port, texts, fuse, ghost)


def answer(port, texts, fuse, ghost):
    import http.server

    class Handler(http.server.BaseHTTPRequestHandler):
        def reply(self, x):
            body = json.dumps(x).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            nonlocal ghost
            if ghost:
                os.kill(ghost, signal.SIGKILL)
                ghost = 0
            self.reply({})

        def do_POST(self):
            if fuse == "check":  # (a server that never answers)
                time.sleep(100)
            r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            t = next(t for t in texts if t["prompt"] == r["prompt"])
            assert r["max_tokens"] == len(t["tokens"]) and r["ignore_eos"] and r["model"] == "a model"
            self.reply({"choices": [{"token_ids": t["tokens"]}]})

        def log_message(self, *a):
            pass

    http.server.ThreadingHTTPServer(("127.0.0.1", int(port)), Handler).serve_forever()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def layout(kl, selftest):
    """forced.zig's Meta, field by field, is kl.py's META."""
    zig = (HERE.parents[1] / "zig/src/families/dsv41/forced.zig").read_text()
    body = re.search(r"pub const Meta = extern struct \{\n(.*?)\n\};", zig, re.S)[1]
    size = {"u32": 4, "f32": 4, "u8": 1}
    at, fields = 0, {}
    for name, n, t in re.findall(r"^    (\w+): (?:\[(\d+)\])?(u32|f32|u8)\b", body, re.M):
        at = -(-at // size[t]) * size[t]
        fields[name] = at
        at += size[t] * int(n or 1)
    mine = {k: v[1] for k, v in kl.META.fields.items()}
    with tempfile.TemporaryDirectory() as t:  # (and the first line has the same names in the same order)
        runs, m = selftest.made("noise", 1, (5, 5))
        selftest.write(t + "/a", runs[0], m, "x", 64, 3)
        with open(t + "/a", "rb") as f:
            names = list(json.loads(f.read(kl.HEAD)))
    line = re.search(r'const line = "(.*)";', zig)[1]
    if re.findall(r'\\"(\w+)\\":', line) != names or f'\\"forced\\": {kl.FORMAT},' not in line:
        return False
    return list(fields.values()) == list(mine.values()) and set(fields) == set(mine) and at == kl.META.itemsize


def driver():
    """drive.py's own ways out."""
    import drive
    bad, texts = [], [dict(name=f"t{i}", prompt=[1], tokens=[1, 2]) for i in range(3)]
    start, n = threading.Thread.start, [0]

    def two(self):  # the third thread does not start
        n[0] += 1
        if n[0] == 3:
            raise RuntimeError("can't start new thread")
        start(self)

    threading.Thread.start = two
    t0 = time.monotonic()
    try:
        drive.together("http://127.0.0.1:1", "m", texts, bad)
    finally:
        threading.Thread.start = start
    ok = len(bad) == 3 and time.monotonic() - t0 < 10
    with tempfile.TemporaryDirectory() as t:
        import selftest
        many = os.path.join(t, "many.json")
        with open(many, "w") as f:
            json.dump(dict(texts=[dict(group=0)] * 33), f)
        try:
            drive.main("http://127.0.0.1:1", many, "", "m")
            ok = False
        except SystemExit as e:
            ok &= "at most 32" in str(e)
        path = os.path.join(t, "a")
        runs, m = selftest.made("noise", 1, (5, 5))
        selftest.write(path, runs[0], m, "x", 64, 3)
        ok &= drive.written(path) == ([], 10)
        with open(path, "r+b") as f:
            f.seek(4096)
            f.write(b"\3")
        ok &= drive.written(path)[1] == 9
        os.truncate(path, 4096 + 9 * (64 + 64 * 8) + 4)  # (the last record: its mark and nothing else)
        ok &= "bytes, not" in drive.written(path)[0][0]
        selftest.write(path, runs[0], m, "x", 64, 3)
        selftest.write(path + "2", runs[0], m, "x", 64, 3)
        os.replace(path + "2.full", path + ".full")
        ok &= "another run" in drive.written(path)[0][0]
        os.truncate(path + ".full", 100)
        ok &= ".full" in drive.written(path)[0][0]
    return ok


def boxes(d):
    """Two homes, the stand-ins for ssh, scp and flock, and a deployment on both."""
    (d / "bin").mkdir()
    for name, text in (("ssh", SSH), ("scp", SCP), ("flock", FLOCK), ("systemctl", SYSTEMCTL)):
        (d / "bin" / name).write_text(text)
        (d / "bin" / name).chmod(0o755)
    for home in (d / "node0", d / "node1"):
        tools = home / "deploy/tools/dsv41-hip"
        tools.mkdir(parents=True)
        (home / "deploy/ds-kit").mkdir()
        (home / "deploy/DEPLOY.json").write_text('{"commit": "70cfb8c"}')
        for f in ("rope-plain-cos", "rope-plain-sin", "rope-compressed-cos", "rope-compressed-sin"):
            with open(home / f"deploy/ds-kit/{f}.f32", "wb") as x:
                x.truncate(65536 * 128)
        for r in "01":
            (tools / f"serve-rank{r}.sh").write_text(RANK.replace("@RANK@", r).replace("@TOOLS@", str(HERE)))
            (tools / f"serve-rank{r}.sh").chmod(0o755)
    conf = (HERE / "serve.conf").read_text() + textwrap.dedent("""
        DEPLOY_DIR='$HOME/deploy'
        RUN_ROOT='$HOME/runs'
        SERVE_HOST=0.0.0.0
        STREAMS=1
        SERVE_NAME='a model'
        """)
    (d / "my.conf").write_text(conf)
    for home in (d / "node0", d / "node1"):  # the user's own last run
        (home / "runs/mine").mkdir(parents=True)
        (home / "runs/latest").symlink_to("mine")
    texts = [dict(name=f"t{i}", group=min(i, 1), prompt=[1, 2 + i], tokens=list(range(n + 1)), rows=[16]) for i, n in enumerate((500, 700, 300, 300, 200))]
    (d / "texts.json").write_text(json.dumps(dict(k=64, full_every=61, texts=texts)))


def left_of(d):
    """The made-up ranks and lock holders that still run."""
    files = [*d.glob("node?/tfp/qual/kl/*/runs/*/rank?.pid"), *d.glob("node?/tfp/qual/locks/*.pid")]
    return [str(f.relative_to(d)) for f in files if f.exists() and Path(f"/proc/{f.read_text().strip()}").exists()]


def reaper(on):
    """on: ended processes whose parent is gone come to this one. Off: and those that came are reaped."""
    ctypes.CDLL(None).prctl(36, on, 0, 0, 0)
    with contextlib.suppress(ChildProcessError):
        while not on and os.waitpid(-1, os.WNOHANG)[0]:
            pass


def run(d, name, *more, texts="texts.json", stop=None, conf="my.conf", **extra):
    """run.sh's exit code, what it said and what still runs. stop: a signal for its own process alone once that file is there."""
    env = {**os.environ, "HOME": str(d / "node1"), "KL_TEST": str(d), "KL_TEST_PYTHON": sys.executable, "PATH": f"{d}/bin:{os.environ['PATH']}", "KL_PORT": str(free_port()), **extra}
    env.pop("TF_SERVE_CONF", None)
    env["PYTHONPATH"] = str(Path(sys.modules["numpy"].__file__).parents[1])  # (it may be under the real home)
    with open(d / f"{name.strip('.')}.said", "w+") as said:
        p = subprocess.Popen(["bash", KL / "run.sh", d / texts, name, d / conf, *more], env=env, stdout=said, stderr=subprocess.STDOUT)
        if stop:
            end = time.monotonic() + 60
            while not list(d.glob(stop[1])) and time.monotonic() < end:
                time.sleep(0.1)
            time.sleep(0.5)
            os.kill(p.pid, stop[0])
        p.wait(timeout=300)
        said.seek(0)
        out = said.read()
    left = left_of(d)
    if p.returncode and "ANSWER" not in out and not stop:
        out += "".join(f"-- {f.relative_to(d)}\n{f.read_text()}" for x in ("driver.log", "rank0.log") for f in sorted(d.glob(f"node?/**/*{name}*/**/{x}")))
    return p.returncode, out, left


def main():
    try:
        import kl
    except ImportError as e:
        print(f"SKIPPED: {e}")
        return 0
    import prompt_kl
    import selftest
    bad = selftest.selftest(20) + prompt_kl.selftest(20)

    def check(name, ok, text=""):
        nonlocal bad
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}" + (f":\n{text}" if not ok else ""), flush=True)

    check("the driver: a group that does not start whole, a file that is not whole", driver())
    check("forced.zig's records are the ones kl.py reads", layout(kl, selftest))
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        boxes(d)
        code, out, left = run(d, "one", "HC_SIDE=1")
        check("run.sh: a setting that only rounds: SAME, exit 0", code == 0 and "ANSWER: SAME" in out, out)
        check("run.sh: nothing left running, no lock held", not left, str(left))
        conf = (d / "node1/tfp/qual/out/kl-one/b.conf").read_text()
        check("run.sh: the run under test has the setting, the others do not", "\nHC_SIDE='1'\n" in conf and "HC_SIDE='1'" not in (d / "node1/tfp/qual/out/kl-one/c1.conf").read_text())
        code, out, left = run(d, "one", "HC_SIDE=1")
        check("run.sh: results are never written over", code == 2 and "exists" in out, out)
        code, out, left = run(d, "two", "DENSE_FUSE=1")
        check("run.sh: a setting with an error of its own: DIFFERENT, exit 1", code == 1 and "ANSWER: DIFFERENT" in out and not left, out)
        code, out, left = run(d, "three", "DENSE_FUSE=2")
        check("run.sh: a server that does not start: nothing compared, nothing left", code == 1 and "ANSWER" not in out and "run b did not start" in out and not left, out)
        code, out, left = run(d, "four", "SERVE_HOST=0.0.0.0")
        check("run.sh: never on an open address", code == 2 and "ANSWER" not in out and not left, out)
        latest = [os.readlink(d / f"node{i}/runs/latest") for i in (0, 1)]
        check("run.sh: the user's own latest run stays the latest", latest == ["mine", "mine"] and len(list(d.glob("node?/runs/*"))) == 4, str(latest))
        for rid in (".", "..", ".x", "a b"):
            code, out, _ = run(d, rid, "HC_SIDE=1")
            check(f"run.sh: no RUN_ID {rid!r}", code == 2, out)
        for port in ("80", "70000", "1;x", "x"):
            code, out, _ = run(d, "five", "HC_SIDE=1", KL_PORT=port)
            check(f"run.sh: no KL_PORT {port!r}", code == 2 and "KL_PORT" in out, out)
        code, out, _ = run(d, "five", "HC_SIDE=1", QCONF_RANK0="$HOME/other.conf")
        check("run.sh: another configuration for one rank in the shell's environment is not used", code == 0 and "ANSWER: SAME" in out, out)
        (d / "fixed.conf").write_text((d / "my.conf").read_text() + "readonly RUN_ROOT\n")
        code, out, left = run(d, "fixed", "HC_SIDE=1", conf="fixed.conf")
        check("run.sh: a RUN_ROOT that stays the user's: nothing starts", code == 1 and "RUN_ROOT" in out and "lock node0" not in out and not left, out)
        (d / "with space.conf").write_text("")
        code, out, _ = run(d, "space", "HC_SIDE=1", conf="with space.conf")
        check("run.sh: a path with a space", code == 2 and "a space in the path" in out, out)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen()
            code, out, left = run(d, "taken", "HC_SIDE=1", KL_PORT=str(s.getsockname()[1]))
        check("run.sh: a port that something listens on: nothing starts", code == 1 and "listens on node0's port" in out and "lock node0" not in out and not left, out)
        code, out, left = run(d, "ghost", "HC_SIDE=1", KL_TEST_FORK="1")
        check("run.sh: another process answers for a rank 0 that has ended: nothing is sent", code == 1 and "ALL POSITIONS" not in out and "rank 0 has ended" in out and not left, out)
        code, out, left = run(d, "long", "DENSE_FUSE=check", RUN_S="8")
        check("run.sh: a run past RUN_S is ended", code == 1 and "took more than 8 seconds" in out and "locks released" in out and not left, out)
        (d / "units").mkdir()
        for unit, at in (("tfp-rank0-klunitb", "node0"), ("tfp-rank1-klunitb", "elsewhere"), ("tfp-rank0-klunita", "node0")):
            (d / "units" / unit).write_text(f"{d}/{at}/tfp/qual/kl/unit/runs/kl-unit-b\n")
        code, out, left = run(d, "unit", "SPAWN_UNIT=1")
        units = sorted(f.name for f in (d / "units").iterdir())
        check("run.sh: SPAWN_UNIT=1: the run's own unit is stopped by its name, one of another directory is not", code == 0 and units == ["tfp-rank0-klunita", "tfp-rank1-klunitb"], f"{units}\n{out}")
        other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(100)", "tfp/qual/locks/kl-dotXid-a.pid"])
        code, out, left = run(d, "dot.id", "HC_SIDE=1")
        check("run.sh: the lock of a run with nearly the same name is left alone", code == 0 and other.poll() is None and not left, out)
        other.kill()
        other.wait()
        reaper(1)  # (this process gets the ended ranks and does not reap them, like a container's first one)
        t0 = time.monotonic()
        code, out, _ = run(d, "zombie", "HC_SIDE=1")
        took = time.monotonic() - t0
        reaper(0)
        check("run.sh: ranks that stay zombies are gone", code == 0 and "ANSWER: SAME" in out and took < 60, f"{took:.0f} s\n{out}")
        (d / "node0/tfp/qual/kl/six").mkdir()
        code, out, _ = run(d, "six", "HC_SIDE=1")
        check("run.sh: a RUN_ID that node0 has already", code == 2 and "already" in out, out)
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            name = f"stop-{sig.name}"
            t0 = time.monotonic()
            code, out, left = run(d, name, "DENSE_FUSE=check", stop=(sig, f"node1/tfp/qual/out/kl-{name}/b.log"))
            check(f"run.sh: {sig.name} to it alone, a server at work: both ranks stopped, locks back", code == 1 and "stopped by a signal" in out and "locks released" in out and not left and time.monotonic() - t0 < 60, f"{left}\n{out}")
        code, out, left = run(d, "early", "HC_SIDE=1", stop=(signal.SIGTERM, "node1/tfp/qual/out/kl-early/kl-early-a/driver.log"), KL_TEST_WAIT="4")
        time.sleep(5)
        check("run.sh: SIGTERM while it waits for a lock: nobody takes it later", code == 1 and not left and not left_of(d), f"{left} {left_of(d)}\n{out}")
        code, out, left = run(d, "stuck", "HC_SIDE=1", KL_TEST_STUCK="1")
        check("run.sh: a rank that does not stop: said aloud, that box's lock kept", code == 1 and "CLEANUP FAILED" in out and "rank 0 may still run" in out and "node0/tfp/qual/locks/kl-stuck-a.pid" in left, f"{left}\n{out}")
        for f in left:
            with contextlib.suppress(OSError):
                os.kill(int((d / f).read_text()), signal.SIGKILL)
        texts = prompt_kl.fake_texts()
        for i, x in enumerate(texts):
            x["prompt"][0] = i
        (d / "prompts.json").write_text(json.dumps(dict(k=64, full_every=61, window=prompt_kl.WINDOW, texts=texts)))
        code, out, left = run(d, "p-same", "HC_SIDE=1", texts="prompts.json")
        check("run.sh, prompts: a setting that only rounds: SAME", code == 0 and "ANSWER: SAME" in out and not left, out)
        check("run.sh, prompts: two servers", len(list(d.glob("node0/tfp/qual/kl/p-same/runs/kl-*"))) == 2)
        code, out, left = run(d, "p-bug", "PREFILL_KL=e7:0:2048:64", texts="prompts.json")
        check("run.sh, prompts: a planted error: DIFFERENT, exit 1", code == 1 and "ANSWER: DIFFERENT" in out and not left, out)
    print("FAILED" if bad else "all passed")
    return bad > 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--server"]:
        server(*sys.argv[2:])
    sys.exit(main())
