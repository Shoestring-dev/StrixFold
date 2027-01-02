"""calibrate --run with the kit's real scripts, stand-in engines and an ssh that can fail: what is left afterwards."""
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import types
import unittest
from unittest import mock

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from calib import box, live  # noqa: E402

KIT = os.path.join(HERE, "..", "dsv41-hip")
MANIFEST = json.dumps({"rank_caches": [{"rank": r, "build": {"report": {"file": f"rank{r}of2-x.bin"}}} for r in (0, 1)]})

SSH = r"""#!/bin/bash
# link: "down", or "late WORD S": the command that holds WORD runs S seconds later (done: first) and its answer is lost
rig=@RIG@; cmd=${!#}
export HOME=$rig/node0
mode=$(cat "$rig/link" 2>/dev/null)
[ "$mode" = down ] && { echo "ssh: connect: No route to host" >&2; exit 255; }
if [[ $mode == late* ]]; then
  read -r _ word wait <<< "$mode"
  in=$(mktemp "$rig/in.XXXXXX"); IFS= read -r line; printf '%s\n' "$line" > "$in"
  if grep -q -- "$word" "$in"; then
    echo none > "$rig/link"; echo lost >> "$rig/lost"
    [ "$wait" = done ] && { ${LOGIN:-sh} -c "$cmd" < "$in" > "$in.out" 2>&1; exit 255; }
    (sleep "$wait"; ${LOGIN:-sh} -c "$cmd" < "$in" > "$in.out" 2>&1; echo ran >> "$rig/late-ran") </dev/null >/dev/null 2>&1 &
    exit 255
  fi
  { cat "$in"; cat; } | ${LOGIN:-sh} -c "$cmd" &
else
  ${LOGIN:-sh} -c "$cmd" <&0 &
fi
child=$!
while kill -0 $child 2>/dev/null; do   # a link that goes down while a command runs takes the connection, not the command
  [ "$(cat "$rig/link" 2>/dev/null)" = down ] && exit 255
  sleep 0.1
done
wait $child
"""

ENGINE = """#!@PYTHON@
import os, signal, sys, threading, time
sys.path.insert(0, @HERE@)
rig = @RIG@
def flag(x): return os.path.exists(os.path.join(rig, x))
if flag("stubborn"): signal.signal(signal.SIGTERM, signal.SIG_IGN)
else: signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
print("loading", file=sys.stderr, flush=True)
if "--port" not in sys.argv: time.sleep(600)
open(os.path.join(rig, "loading"), "w").close()
if flag("dies"): sys.exit(3)
while flag("slow"): time.sleep(0.05)
from fake_server import FakeServer
port = int(sys.argv[sys.argv.index("--port") + 1])
try: s = FakeServer("/proc/self/fd/2", scale=0.05, port=port)
except OSError: time.sleep(600)
open(os.path.join(rig, "serving"), "w").close()
time.sleep(600)
"""

DRIVE = """
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, @HERE@)
import calibrate
from calib import live
live.KIT, live.LOCK, live.ENGINES = @RIG@ + "/kit", "~/lock", ()
source = live.source
live.source = lambda name: source(name).replace('"/proc/sys/kernel/random/boot_id"', 'home("boot-id")')   # both boxes are this one
live.LEASE_S, live.PULSE_S, live.GRACE_S, live.READY_S = 6, 1, @GRACE@, 60
def groups(streams, contexts, reps, seed, texts=0):
    return [{"name": f"{n}-{r}", "streams": n, "context": 0, "tokens": @TOKENS@, "seed": r, "task": r} for n in (1, 2) for r in (1, 2)]
calibrate.groups = groups
sys.exit(calibrate.main(sys.argv[1:]))
"""


@unittest.skipUnless(sys.platform == "linux" and all(shutil.which(x) for x in ("bash", "flock", "pgrep", "timeout", "awk")), "needs Linux with flock, pgrep, awk and timeout")
class Rig(unittest.TestCase):
    grace, tokens, extra, login = 3, 60, "", "sh"

    def setUp(self):
        self.d = os.path.realpath(tempfile.mkdtemp(prefix="calib live "))   # a home with a space in it
        self.addCleanup(shutil.rmtree, self.d, True)
        self.rids = []
        self.addCleanup(self.sweep_up)
        fill = {"@RIG@": repr(self.d), "@HERE@": repr(HERE), "@PYTHON@": sys.executable, "@GRACE@": str(self.grace), "@TOKENS@": str(self.tokens)}

        def write(path, text, mode=0o755):
            for k, v in fill.items():
                text = text.replace(k, v)
            os.makedirs(os.path.dirname(self.at(path)), exist_ok=True)
            with open(self.at(path), "w") as f:
                f.write(text)
            os.chmod(self.at(path), mode)
        self.write = write
        shutil.copytree(KIT, self.at("kit"), ignore=shutil.ignore_patterns("exl3", "link", "tri", "numerics", "assets", "qual", "struct", "locks", "vision-reference"))
        with open(self.at("kit/serve_lib.sh")) as f:
            lib = f.read()
        self.assertIn("/var/tmp/halo-gpu.lock", lib)
        lib = lib.replace("/var/tmp/halo-gpu.lock", "$GPU_LOCK")   # a path with a space needs the variable's quotes
        lib = lib.replace("flock -w \"$wait\" $GPU_LOCK", "flock -w \"$wait\" \"$GPU_LOCK\"").replace("flock -w \"$LOCK_WAIT_S\" $GPU_LOCK", "flock -w \"$LOCK_WAIT_S\" \"$GPU_LOCK\"")
        names = "ds4|ds4-server|ds4-bench|tensorfold-nati|tf-dsv41-lanes|tf-dsv41-layer"
        self.assertIn(names, lib)
        write("kit/serve_lib.sh", "GPU_LOCK=$HOME/lock\n" + lib.replace(names, "no-such-engine"))   # both ranks are on this box
        write("bin/ssh", SSH)
        write("drive.py", DRIVE)
        for home in ("node0", "node1"):
            write(home + "/lock", "", 0o644)
            write(home + "/boot-id", home, 0o644)
            d = f"{home}/my deploy"
            for f in ("native-hip/bin/tensorfold-native", "native-hip/bin/tf-dsv41-lanes"):
                write(f"{d}/{f}", ENGINE)
            write(f"{d}/DEPLOY.json", '{"commit": "c0ffee", "tree": "t"}', 0o644)
            for f in ("model/config.json", "model/tokenizer.json", "model/chat_template.jinja", "cache/rank0of2-x.bin", "cache/rank1of2-x.bin", "ds-kit/engram.json", "engram/x", "map", "kit/manifest.json"):
                write(f"{d}/{f}", "{}", 0o644)
            write(f"{d}/inputs_manifest.json", MANIFEST, 0o644)
            for f in ("rope-plain-cos", "rope-plain-sin", "rope-compressed-cos", "rope-compressed-sin"):
                write(f"{d}/ds-kit/{f}.f32", "", 0o644)
                os.truncate(self.at(f"{d}/ds-kit/{f}.f32"), 16384 * 128)
        shutil.copytree(self.at("kit"), self.at("node0/my deploy/tools/dsv41-hip"))
        with open(os.path.join(KIT, "serve.conf")) as f:
            base = f.read()
        self.port = 20000 + os.getpid() % 20000
        self.conf = base + textwrap.dedent("""
            RANK0_HOST=node0
            DEPLOY_DIR='$HOME/my deploy'
            BUNDLE='$DEPLOY_DIR' MODEL_DIR='$DEPLOY_DIR/model' RANK_CACHE='$DEPLOY_DIR/cache' DS_KIT='$DEPLOY_DIR/ds-kit' ENGRAM_DIR='$DEPLOY_DIR/engram' TOKEN_MAP='$DEPLOY_DIR/map'
            KIT_SUBDIR=kit
            BUNDLE_SHA256=@SHA@
            VERIFY_REPORT=0
            CONTEXT=8192
            STREAMS=2
            PARALLEL=2
            PEAK_GIB=0
            RUN_ROOT='$HOME/real run'
            SERVE_PORT=1
            PROMPT_DISK_GIB=1
            PROMPT_CACHE_GIB=1
            """).replace("@SHA@", hashlib.sha256(MANIFEST.encode()).hexdigest()) + self.extra
        write("serve.conf", self.conf, 0o644)

    def at(self, path):
        return os.path.join(self.d, path)

    def flag(self, name, text=""):
        with open(self.at(name), "w") as f:
            f.write(text)

    def text(self, name):
        try:
            with open(self.at(name)) as f:
                return f.read()
        except OSError:
            return ""

    def start(self, *args):
        env = {**os.environ, "HOME": self.at("node1"), "PATH": self.at("bin") + ":" + os.environ["PATH"], "LOGIN": self.login}
        with open(self.at("out"), "w") as f:
            p = subprocess.Popen([sys.executable, self.at("drive.py"), "--conf", self.at("serve.conf"), "--port", str(self.port), *(args or ("--run",))], env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=f, start_new_session=True)
        self.addCleanup(lambda: p.poll() is None and p.kill())
        self.p = p
        return p

    def go(self, *args, seconds=120):
        p = self.start(*args)
        return p.wait(seconds), self.text("out")

    def until(self, test, seconds=60, what="it"):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            r = test()
            if r:
                return r
            if what in ("serving", "rank 0's start") and self.p.poll() is not None:
                break
            time.sleep(0.05)
        self.fail(f"{what} did not happen; output:\n{self.text('out')}")

    def run_name(self):
        d = self.at("node1/" + live.FOLDER)
        return (os.listdir(d) or [None])[0] if os.path.isdir(d) else None

    def living(self):
        """Every process of the run on either box, guards included."""
        name, out = self.run_name(), []
        for r in (0, 1) if name else ():
            rid = f"{name}-s1-r{r}"
            out += [f"r{r} {k} {p}" for p, (k, _) in box.owned(rid).items()] + [f"r{r} guard {p}" for p in box.guards(rid)]
        return out

    def sweep_up(self):
        """After a test that failed: only what carries this test's run."""
        name = self.run_name() if os.path.isdir(self.d) else None
        for r in (0, 1) if name else ():
            rid = f"{name}-s1-r{r}"
            for p in [*box.owned(rid), *box.guards(rid)]:
                box.hit(p, rid, signal.SIGKILL)

    def gone(self, guards=True):
        self.assertEqual([x for x in self.living() if guards or "guard" not in x], [], self.text("out"))
        self.assertEqual([x for x in ("node0", "node1") if box.locked(self.at(x + "/lock"))], [], "a lock is still held")
        self.assertEqual(box.listeners(self.port), set())
        for home in ("node0", "node1"):
            for top, _, files in os.walk(self.at(home + "/" + live.FOLDER)):
                self.assertNotIn("serve.conf", files, top)
            self.assertFalse(os.path.exists(self.at(home + "/real run")))
            for top, dirs, files in os.walk(self.at(home + "/" + live.FOLDER)):   # nobody else can look, and no token ids stay
                self.assertEqual(os.stat(top).st_mode & 0o077, 0, top)
                for f in files:
                    with open(os.path.join(top, f), "rb") as g:
                        self.assertNotRegex(g.read(), rb'"(ids|drawn)": *[\[{]', f)
        self.assertEqual(self.text("serve.conf"), self.conf)


class Whole(Rig):
    def test_a_whole_run(self):
        rc, out = self.go()
        self.assertIn(rc, (0, 4), out)   # few rounds: a table or not does not matter here
        self.assertIn("Saved in", out)
        self.gone()
        top = self.at("node1/strixfold-calibration/" + self.run_name())
        with open(top + "/measurements.json") as f:
            doc = json.load(f)
        self.assertEqual((doc["server"]["commit"], len(doc["starts"][0]["groups"]), doc["starts"][0]["strangers"]), ("c0ffee", 4, 0))
        self.assertGreater(len(doc["starts"][0]["trace"]), 50)
        self.assertNotIn("secret", json.dumps(doc))
        with open(self.at(f"node0/{live.FOLDER}/{self.run_name()}/s1/run/{self.run_name()}-s1-r0/resolved-rank0.json")) as f:
            self.assertEqual(json.load(f)["env"].get("TF_DS_PROMPT_DISK_GIB"), None)
        self.assertEqual(self.go("--cleanup", self.run_name())[0], 0)

    def test_on_rank_0s_own_box_nothing_starts(self):
        self.write("node1/boot-id", "node0", 0o644)
        rc, out = self.go()
        self.assertEqual((rc, os.path.exists(self.at("loading")), self.run_name()), (1, False, None), out)
        self.assertIn("RANK0_HOST (node0) is this box: run this on rank 1's box", out)

    def test_clean_removes_finished_runs_and_nothing_else(self):
        rc, out = self.go()
        done, open_, results = self.run_name(), "20260102T000000Zab12", "20260103T000000Zab12"
        for home in ("node0", "node1"):
            self.assertTrue(os.path.isfile(self.at(f"{home}/{live.FOLDER}/{done}/finished")), out)
            for name in (f"{open_}/s1", f"{results}/x", "mine"):
                os.makedirs(self.at(f"{home}/{live.FOLDER}/{name}"))
        rc, out = self.go("--clean")
        self.assertEqual(rc, 0, out)
        for home in ("node0", "node1"):
            self.assertEqual(sorted(os.listdir(self.at(f"{home}/{live.FOLDER}"))), [open_, results, "mine"], out)
        self.assertEqual(out.count(f"1 run folder(s) removed; not known to have ended (--cleanup RUN ends one): {open_}, {results}"), 2, out)

    def test_a_run_that_was_ended_starts_nothing_more(self):
        os.makedirs(self.at("node0/" + live.FOLDER + "/x"))
        self.flag("node0/" + live.FOLDER + "/x/finished")
        with mock.patch.dict(os.environ, {"HOME": self.at("node0")}), self.assertRaisesRegex(box.Trouble, "ended by --cleanup"):
            box.prepare(live.FOLDER + "/x/s2", "")
        self.assertFalse(os.path.exists(self.at("node0/" + live.FOLDER + "/x/s2")))

    def test_clean_on_rank_0s_own_box_removes_nothing(self):
        self.write("node1/boot-id", "node0", 0o644)
        os.makedirs(self.at(f"node1/{live.FOLDER}/20260102T000000Zab12"))
        self.flag(f"node1/{live.FOLDER}/20260102T000000Zab12/finished")
        for what in (("--clean",), ("--cleanup", "20260102T000000Zab12")):
            self.assertEqual(self.go(*what)[0], 1)
        self.assertTrue(os.path.isdir(self.at(f"node1/{live.FOLDER}/20260102T000000Zab12")))

    def test_a_port_taken_while_the_server_loads(self):
        """Another program that answers like the server gets no byte, not even a connection."""
        self.flag("slow")
        p = self.start()
        self.until(lambda: os.path.exists(self.at("loading")), what="rank 0's start")
        code = ("import http.server, sys\nclass H(http.server.BaseHTTPRequestHandler):\n def do_GET(s): s.send_response(200); s.end_headers(); s.wfile.write(b'{\"status\": \"ok\"}')\n do_POST = do_GET\n"
                "class S(http.server.HTTPServer):\n def get_request(s): print('asked', flush=True); return super().get_request()\nS(('127.0.0.1', int(sys.argv[1])), H).serve_forever()")
        with open(self.at("other"), "w") as f:
            other = subprocess.Popen([sys.executable, "-c", code, str(self.port)], stdout=f, stderr=subprocess.DEVNULL)
        try:
            rc = p.wait(120)
            self.assertEqual((rc, self.text("other"), other.poll()), (1, "", None), self.text("out"))
            self.assertIn("another program listens", self.text("out"))
            self.assertEqual(self.living(), [])
        finally:
            other.kill()
            other.wait()

    def test_a_rank_that_dies(self):
        self.flag("dies")
        rc, out = self.go()
        self.assertEqual(rc, 1, out)
        self.gone()

    def test_a_pid_file_that_names_somebody_else(self):
        """The pid files are never used to stop anything."""
        bystander = subprocess.Popen(["sleep", "300"])
        try:
            p = self.start()
            self.until(lambda: os.path.exists(self.at("serving")), what="serving")
            for home, r in (("node0", 0), ("node1", 1)):
                run = self.at(f"{home}/{live.FOLDER}/{self.run_name()}/s1/run/{self.run_name()}-s1-r{r}")
                for f in (f"rank{r}.pid", "lock.pid"):
                    with open(os.path.join(run, f), "w") as o:
                        o.write(str(bystander.pid))
            self.assertIn(p.wait(120), (0, 4))
            self.gone()
            self.assertIsNone(bystander.poll())
        finally:
            bystander.kill()
            bystander.wait()

    def test_a_folder_that_somebody_else_has_is_left_alone(self):
        os.makedirs(self.at("node0/" + live.FOLDER + "/x"))
        with self.assertRaises(FileExistsError):
            home, os.environ["HOME"] = os.environ["HOME"], self.at("node0")
            try:
                box.reserve(live.FOLDER + "/x")
            finally:
                os.environ["HOME"] = home

    def test_a_conf_that_ends_early_starts_nothing(self):
        for bad in ("[ \"$RANK\" = 0 ] && return 0\n", "exit 0\n", "if true; then\n", "SERVE_NAME=x$RANK\n", "TP_PORT=$((29000 + 620))\n", "read x\n", "RDMA_DEV0=(a b)\n"):
            self.write("serve.conf", self.conf + bad, 0o644)
            rc, out = self.go()
            self.assertEqual((rc, os.path.exists(self.at("loading"))), (1, False), bad + out)
            self.assertIn("nothing was started", out.lower())
            self.assertFalse(os.path.exists(self.at("node0/real run")))
            shutil.rmtree(self.at("node1/" + live.FOLDER), ignore_errors=True)


class Faults(Rig):
    """What an audit broke once, piece by piece."""
    def setUp(self):
        super().setUp()
        home, os.environ["HOME"] = os.environ.get("HOME"), self.at("node0")
        self.addCleanup(lambda: os.environ.__setitem__("HOME", home))
        self.name = "20260101T000000Z" + os.urandom(2).hex()
        self.top = f"{live.FOLDER}/{self.name}"
        self.folder, self.rid = self.top + "/s1", self.name + "-s1-r0"

    def sweep(self, **kw):
        return box.sweep(self.folder, self.rid, None, kw.pop("unit", False), names=(), lock="~/lock", grace_s=1, **kw)

    def test_the_kit_gets_plain_values_only(self):
        """A conf that behaves differently inside the kit's own loader, or makes a setting read-only."""
        text = self.conf + 'case "${BASH_SOURCE[1]##*/}" in serve_lib.sh) return 0 ;; esac\nreadonly SERVE_PORT\n'

        class Here:
            def call(self, _box, do, **what):
                return getattr(box, do)(**what)
        got = live.understood(Here(), text, live.conf.read(text))
        want = {"SERVE_PORT": 18191, "PROMPT_DISK_GIB": 0, "RUN_ROOT": f"$HOME/{self.folder}/run", "PARALLEL": 2}
        box.prepare(self.folder, live.conf.derived(got, want))
        self.assertEqual(box.effective(self.folder, 0, list(want)), {k: str(v) for k, v in want.items()})
        env = {**os.environ, "TF_SERVE_CONF": self.at(f"node0/{self.folder}/serve.conf")}
        out = subprocess.run(["bash", "-euc", 'source "$1"; serve_load 0; printf "%s,%s,%s,%s" "$SERVE_PORT" "$PROMPT_DISK_GIB" "$RUN_ROOT" "$MODEL_DIR"', "bash", self.at("kit/serve_lib.sh")], env=env, capture_output=True, text=True)
        self.assertEqual(out.stdout, f"18191,0,{self.at('node0')}/{self.folder}/run,{self.at('node0')}/my deploy/model", out.stderr)

    def test_a_late_folder_gets_no_configuration(self):
        self.assertEqual(self.sweep()["left"], [])
        with self.assertRaises((box.Trouble, FileExistsError)):
            box.prepare(self.folder, "X=1\n")
        self.assertFalse(os.path.exists(self.at(f"node0/{self.folder}/serve.conf")))

    def test_a_full_disk_keeps_nobody_alive(self):
        box.prepare(self.folder, "X=1\n")
        os.mkdir(self.at(f"node0/{self.folder}/run/{self.rid}"))
        p = subprocess.Popen(["sleep", "60"], env={**os.environ, box.MARK: self.rid})
        self.addCleanup(p.kill)
        real = open

        def full(path, mode="r", *a, **k):
            if isinstance(path, str) and path.startswith(self.at("")) and set(mode) & set("wax+"):
                raise OSError(28, "No space left on device")
            return real(path, mode, *a, **k)
        with mock.patch("builtins.open", full), mock.patch.object(box.time, "sleep", lambda s, z=time.sleep: (p.poll(), z(min(s, 0.1)))):
            box.guard(self.folder, self.rid, 0.2, 60, False, "~/lock", 1)
        self.assertEqual(p.wait(5), -15)
        self.assertTrue(os.path.exists(self.at(f"node0/{self.folder}/ended")))

    def test_an_end_that_cannot_be_written_down_is_not_claimed(self):
        box.prepare(self.folder, "X=1\n")
        real = open

        def full(path, *a, **k):
            if str(path).endswith("/ended"):
                raise OSError(28, "No space left on device")
            return real(path, *a, **k)
        with mock.patch("builtins.open", full), mock.patch.object(box.os, "rename", side_effect=OSError(28, "No space left on device")):
            r = self.sweep()
        self.assertIn("could not be marked as ended", r["left"][0])
        self.assertTrue(r["ours"])
        self.assertEqual(self.sweep()["left"], [])

    def test_a_run_folder_that_leads_elsewhere_is_not_written_to(self):
        box.prepare(self.folder, "X=1\n")
        self.write("node0/real/rank0.log", '{"verify": 1, "rows": 1, "ids": { 1 }}\n', 0o644)
        os.symlink(self.at("node0/real"), self.at(f"node0/{self.folder}/run/{self.rid}"))
        self.assertIn("is a link", self.sweep()["left"][0])
        self.assertEqual((os.listdir(self.at("node0/real")), '"ids": { 1 }' in self.text("node0/real/rank0.log")), (["rank0.log"], True))

    def test_the_shared_lock_stays_open_to_others(self):
        old = os.umask(0o022)
        self.addCleanup(os.umask, old)
        os.unlink(self.at("node0/lock"))
        box.lock_file("~/lock")
        box.lock_file("~/lock")
        self.assertEqual(os.stat(self.at("node0/lock")).st_mode & 0o777, 0o644)

    def test_another_version_between_two_starts(self):
        run = live.Run("", {"RANK0_HOST": "node0"}, {}, self.name, print)
        a = {"deploy": {"commit": "a"}, "kit_manifest_sha256": "k", "binary_sha256": "1"}
        self.assertEqual([run.unchanged([a, a]), run.unchanged([a, a])], [None, None])
        self.assertRaisesRegex(live.Refused, "another version", run.unchanged, [a, {**a, "binary_sha256": "2"}])

    def test_files_that_lead_elsewhere_are_not_written_through(self):
        box.prepare(self.folder, "X=1\n")
        os.mkdir(self.at(f"node0/{self.folder}/run/{self.rid}"))
        for f in ("guard.json", f"run/{self.rid}/stopping"):
            os.symlink(self.at("node0/" + f[-8:]), self.at(f"node0/{self.folder}/{f}"))
        with mock.patch.object(box.time, "sleep", lambda s, z=time.sleep: z(min(s, 0.1))):
            box.guard(self.folder, self.rid, 0.1, 60, False, "~/lock", 1)
        self.assertEqual([f for f in ("ard.json", "stopping") if os.path.exists(self.at("node0/" + f))], [])
        self.assertTrue(os.path.exists(self.at(f"node0/{self.folder}/ended")))

    def test_what_shows_up_late_or_cannot_be_asked_is_said(self):
        late = {}
        with mock.patch.object(box, "owned", lambda _: dict(late)), mock.patch.object(box, "locked", lambda _: late.update({4242: ("kit", False)})):
            self.assertEqual(self.sweep()["left"], ["kit process 4242"])
        with mock.patch.object(box.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 1, "", "no manager")):
            r = self.sweep(unit=True)
        self.assertIn("systemd", r["left"][0])
        self.assertTrue(r["ours"])

    def test_the_guard_stays_while_anything_is_left(self):
        with mock.patch.object(box, "owned", lambda _: {4242: ("rank", False)}), mock.patch.object(box, "guards", lambda _: self.fail("the guard was looked for")), \
                mock.patch.object(box, "hit", lambda *a: None), mock.patch.object(box.time, "monotonic", iter(range(0, 10 ** 6, 20)).__next__):
            self.assertIn("rank process 4242", self.sweep()["left"])

    def test_links_and_a_lost_lock(self):
        os.makedirs(self.at("node0/real"))
        self.write("node0/real/serve.conf", "keep\n", 0o644)
        os.makedirs(self.at("node0/" + self.top))
        os.symlink(self.at("node0/real"), self.at("node0/" + self.folder))
        for f in (lambda: self.sweep(), lambda: box.prepare(self.folder, "X=1\n")):
            self.assertRaisesRegex(box.Trouble, "is a link", f)
        self.assertEqual(self.text("node0/real/serve.conf"), "keep\n")
        os.unlink(self.at("node0/" + self.folder))
        box.prepare(self.folder, "X=1\n")
        self.assertRaisesRegex(box.Trouble, "GPU lock is gone", box.kit, self.folder, self.rid, self.at("kit/serve-rank0.sh"), ["start", "--locked"], 5)

    def test_a_server_that_cannot_be_seen(self):
        free = {"python": [3, 11], "pidfd": True, "proc": True, "missing": [], "engines": [], "lock": False, "listening": False, "link": False, "free_gib": 200, "busy": 0, "timeout": "x", "env": "x", "gpu_gib": 3.0}
        for change, why in (({}, None), ({"gpu_gib": 107.8}, "cannot be seen"), ({"link": True}, "link port")):
            boxes = types.SimpleNamespace(call=lambda *a, **k: {**free, **change})   # noqa: B023
            if why:
                self.assertRaisesRegex(live.Refused, why, live.idle, boxes, 100, 18090)
            else:
                live.idle(boxes, 100, 18090)


class Signals(Rig):
    tokens = 4000

    def test_ctrl_c_twice(self):
        p = self.start()
        self.until(lambda: os.path.exists(self.at("serving")), what="serving")
        time.sleep(1)
        os.kill(p.pid, signal.SIGINT)
        for _ in range(6):   # an impatient user
            time.sleep(0.2)
            if p.poll() is None:
                os.kill(p.pid, signal.SIGINT)
        self.assertEqual(p.wait(60), 1)
        self.gone()

    def test_a_signal_at_any_moment(self):
        for after in (0.3, 1.2, 2.0, 2.8, 3.6):
            with self.subTest(after):
                p = self.start()
                time.sleep(after)
                os.kill(p.pid, signal.SIGTERM)
                self.assertNotEqual(p.wait(60), 0)
                self.gone()
                shutil.rmtree(self.at("node1/" + live.FOLDER), True)
                shutil.rmtree(self.at("node0/" + live.FOLDER), True)

    def test_a_tool_that_is_killed(self):
        """Nobody renews the lease: each box ends its own rank and lock."""
        p = self.start()
        self.until(lambda: os.path.exists(self.at("serving")), what="serving")
        p.kill()
        p.wait()
        self.until(lambda: not self.living(), 40, "the guards' teardown")
        self.gone()


class Stubborn(Rig):
    tokens = 4000

    def test_a_rank_that_ignores_the_signal(self):
        self.flag("stubborn")
        p = self.start("--run", "--full")
        self.until(lambda: os.path.exists(self.at("serving")), what="serving")
        os.kill(p.pid, signal.SIGINT)
        self.assertEqual(p.wait(60), 1)
        self.gone()


class Link(Rig):
    tokens = 4000

    def reached(self, out):
        """The lost command was the one that was meant: rank 0's check had run and its answer had come."""
        self.assertIn("start 1 of 1", out)
        self.assertIn("rank 0's box did not answer", out)
        self.assertTrue(os.path.exists(self.at(f"node0/{live.FOLDER}/{self.run_name()}/s1/check.log")))
        self.assertTrue(os.path.exists(self.at("lost")))

    def test_a_start_that_arrives_after_the_teardown(self):
        """ssh lost the answer and the command is still on its way when both boxes are clean: it must start nothing."""
        self.flag("link", "late args....\\[..start 9")
        rc, out = self.go()
        self.assertEqual(rc, 1, out)
        self.reached(out)
        self.assertEqual(self.text("late-ran"), "", "the command came before the teardown was over: this test needs a longer delay")
        self.gone()
        self.until(lambda: self.text("late-ran"), 30, "the late command")
        time.sleep(1)
        self.assertFalse(os.path.exists(self.at("loading")))
        self.gone()

    def test_a_start_that_arrives_during_the_teardown(self):
        for wait in ("0", "0.5", "1.5"):
            with self.subTest(wait):
                self.flag("link", f"late args....\\[..start {wait}")
                rc, out = self.go()
                self.assertEqual(rc, 1, out)
                self.reached(out)
                self.until(lambda: self.text("late-ran"), 30, "the late command")
                time.sleep(1)
                self.gone()
                for f in ("late-ran", "lost", "loading", "serving"):
                    if os.path.exists(self.at(f)):
                        os.unlink(self.at(f))
                shutil.rmtree(self.at("node1/" + live.FOLDER), ignore_errors=True)

    def test_a_lock_whose_answer_was_lost(self):
        self.flag("link", "late args....\\[..lock 0.5")
        rc, out = self.go()
        self.assertEqual(rc, 1, out)
        self.reached(out)
        self.until(lambda: self.text("late-ran"), 30, "the late command")
        self.gone()

    def test_a_lock_that_was_taken_before_the_link_went(self):
        """No rank was ever started: nothing but the teardown would let the lock go within a day."""
        self.flag("link", "late args....\\[..lock done")
        rc, out = self.go()
        self.assertEqual(rc, 1, out)
        self.reached(out)
        self.assertTrue(os.path.exists(self.at(f"node0/{live.FOLDER}/{self.run_name()}/s1/run/{self.run_name()}-s1-r0/lock.pid")))
        self.gone()

    def test_a_link_that_goes_and_stays_away(self):
        """The far box ends its own rank; the tool claims nothing until --cleanup can ask."""
        p = self.start()
        self.until(lambda: os.path.exists(self.at("serving")), what="serving")
        self.flag("link", "down")
        rc = p.wait(90)
        out = self.text("out")
        self.assertEqual(rc, 1, out)
        self.assertIn("did not confirm", out)
        name = re.search(r"--cleanup (\S+)", out)[1]
        self.until(lambda: not self.living(), 40, "the guard's teardown")
        self.assertEqual(self.go("--cleanup", name)[0], 1)   # still no link: not claimed
        self.flag("link")
        rc, out = self.go("--cleanup", name)
        self.assertEqual(rc, 0, out)
        self.gone()

    def test_a_link_that_comes_back(self):
        p = self.start()
        self.until(lambda: os.path.exists(self.at("serving")), what="serving")
        self.flag("link", "down")
        time.sleep(3)
        self.flag("link")
        self.assertEqual(p.wait(90), 1)
        self.assertNotIn("did not confirm", self.text("out"))
        self.gone()


class Units(Rig):
    """SPAWN_UNIT=1: ranks, lock holders and guards as units of the user's systemd."""
    extra = "SPAWN_UNIT=1\n"

    def setUp(self):
        if not shutil.which("systemd-run") or subprocess.run(["systemd-run", "--user", "--quiet", "--wait", "true"], capture_output=True).returncode:
            self.skipTest("no systemd user manager")
        super().setUp()

    def test_a_whole_run_and_a_killed_tool(self):
        rc, out = self.go()
        self.assertIn(rc, (0, 4), out)
        self.gone()
        shutil.rmtree(self.at("node1/" + live.FOLDER), ignore_errors=True)
        os.unlink(self.at("serving"))
        p = self.start()
        self.until(lambda: os.path.exists(self.at("serving")), what="serving")
        self.assertTrue(any("holder" in x for x in self.living()), self.living())
        p.kill()
        p.wait()
        self.until(lambda: not self.living(), 40, "the guards' teardown")
        self.gone()


class Shells(Rig):
    login = next((x for x in ("fish", "tcsh", "zsh", "dash") if shutil.which(x)), "sh")

    def test_another_login_shell(self):
        rc, out = self.go()
        self.assertIn(rc, (0, 4), out)
        self.gone()


del Rig   # (only its subclasses are tests)


if __name__ == "__main__":
    unittest.main()
