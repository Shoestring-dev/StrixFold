"""What a calibration does on one box: start, look at and end only what carries this run's mark."""
import contextlib
import ctypes
import fcntl
import glob
import hashlib
import json
import os
import re
import shutil
import signal
import stat as statmod
import subprocess
import sys
import tempfile
import time

# a stop signals only processes that carry this mark, checked again through a pidfd just before
MARK = "STRIXFOLD_CALIBRATE"
GUARD = "STRIXFOLD_GUARD"   # marks the process that ends a start by itself when its lease is not renewed
ENGINES = ("ds4", "ds4-server", "ds4-bench", "tensorfold-nati", "tf-dsv41-lanes", "tf-dsv41-layer")  # serve_lib.sh serve_idle
LOCK = "/var/tmp/halo-gpu.lock"   # serve_lib.sh
GRACE_S = 120     # for a rank to close by itself after SIGTERM (serve.conf's STOP_TIMEOUT_S)


class Trouble(Exception):
    """Said to the user as it is."""


def home(path):
    return os.path.join(os.path.expanduser("~"), path)


def read(path, mode="rb"):
    try:
        with open(path, mode) as f:
            return f.read()
    except OSError:
        return b"" if "b" in mode else ""


def no_link(path, flags):
    """For open(): never through a link, so that nothing outside the run's folder is written."""
    return os.open(path, flags | os.O_NOFOLLOW, 0o600)


def tail(rid):
    """What serve_lib.sh serve_unit makes of a run id in a unit's name."""
    return re.sub(r"[^0-9A-Za-z]", "", rid)[-24:]


def mark(pid, rid):
    """How a process belongs to the run: "guard", "rank", "kit" (a script, a lock holder), or None."""
    env = read(f"/proc/{pid}/environ").split(b"\0")
    if f"{GUARD}={rid}".encode() in env:
        return "guard"
    if f"{MARK}={rid}".encode() in env:
        return "rank"
    if f"RUN_ID={rid}".encode() in env:
        return "kit"
    unit = re.search(r"/tfp-([a-z]+)\d-" + tail(rid) + r"\.service", read(f"/proc/{pid}/cgroup", "r"))
    return {"rank": "rank"}.get(unit[1], "kit") if unit else None


def stat(pid):
    """(name, state, parent) or None when it is gone."""
    s = read(f"/proc/{pid}/stat", "r")
    if ")" not in s:
        return None
    rest = s.rsplit(")", 1)[1].split()
    return s.split("(", 1)[1].rsplit(")", 1)[0], rest[0], int(rest[1])


def owned(rid):
    """{pid: "rank" | "holder" | "kit"} of this run's living processes, the guard and this one left out."""
    out, parent, me = {}, {}, os.getuid()
    for p in os.listdir("/proc"):
        if not p.isdigit() or int(p) == os.getpid():
            continue
        try:
            if os.stat(f"/proc/{p}").st_uid != me:
                continue
        except OSError:
            continue
        kind, s = mark(p, rid), stat(p)
        if kind in (None, "guard") or s is None or s[1] in "ZX":
            continue
        if kind == "kit" and b"lock_watch.sh" in read(f"/proc/{p}/cmdline"):
            kind = "holder"
        out[int(p)], parent[int(p)] = kind, s[2]
    for p, k in list(out.items()):   # the sleep inside lock_watch.sh
        if k == "kit" and out.get(parent[p]) == "holder":
            out[p] = "holder"
    return {p: (k, parent[p] in out and out[parent[p]] == k) for p, k in out.items()}


def kernel(number, *args):
    """A system call by its number (pidfd's are the same on every architecture): not every Python has them."""
    r = ctypes.CDLL(None, use_errno=True).syscall(ctypes.c_long(number), *(ctypes.c_long(x) for x in args))
    if r < 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))
    return r


def pidfd(pid):
    return kernel(434, pid, 0)


def hit(pid, rid, sig):
    """Signal a process of the run; a pid that is not the run's any more is left alone."""
    try:
        fd = pidfd(pid)
    except ProcessLookupError:
        return
    try:
        if mark(pid, rid):
            kernel(424, fd, int(sig), 0, 0)
    except ProcessLookupError:
        pass
    finally:
        os.close(fd)


def engines(names=ENGINES):
    """Engine processes of anybody: ["name (pid)"]."""
    out = []
    for p in os.listdir("/proc"):
        s = stat(p) if p.isdigit() else None
        if s and s[0] in names and s[1] not in "ZX":
            out.append(f"{s[0]} ({p})")
    return out


def listeners(port):
    """The sockets that listen on a port of this box, any address: {inode}."""
    out = set()
    for f in ("/proc/net/tcp", "/proc/net/tcp6"):
        text = read(f, "r")
        if not text and f.endswith("tcp"):
            raise Trouble("/proc/net/tcp cannot be read: who listens cannot be told")
        for line in text.splitlines()[1:]:
            v = line.split()
            if len(v) > 9 and v[3] == "0A" and int(v[1].rsplit(":", 1)[1], 16) == port:
                out.add(int(v[9]))
    return out


def owner(rid, port):
    """Who listens on the port: (None, "nobody"), (inode, "ours"), or (None, "other")."""
    seen = listeners(port)
    if not seen:
        return None, "nobody"
    ours = set()
    for pid, (kind, _) in owned(rid).items():
        if kind == "rank":
            for fd in glob.glob(f"/proc/{pid}/fd/*"):
                try:
                    m = re.match(r"socket:\[(\d+)\]", os.readlink(fd))
                except OSError:
                    continue
                if m:
                    ours.add(int(m[1]))
    return (seen.pop(), "ours") if len(seen) == 1 and seen <= ours else (None, "other")


class Door:
    """The test port: connects only while the socket listening there is the run's own rank's, before and after."""
    def __init__(self, rid, port):
        self.rid, self.port, self.inode = rid, port, None

    def look(self):
        """"nobody" | "ours" | "other"."""
        self.inode, who = owner(self.rid, self.port)
        return who

    def same(self):
        return self.inode is not None and listeners(self.port) == {self.inode}

    def connect(self, c):
        if not self.same():
            raise RuntimeError("the port is not the test server's any more")
        c.connect()
        if not self.same():
            c.close()
            raise RuntimeError("the port is not the test server's any more")
        return c


def program(name, *test):
    """The absolute path of a program that passes its test, or None."""
    for d in os.get_exec_path() + ["/usr/bin", "/bin"]:
        p = os.path.join(d, name)
        if os.path.isabs(p) and not re.search(r"\s", p) and os.access(p, os.X_OK):
            try:
                if subprocess.run([p, *test], stdin=subprocess.DEVNULL, capture_output=True, timeout=10).returncode == 0:
                    return p
            except (OSError, subprocess.TimeoutExpired):
                pass
    return None


def look(port, names=ENGINES, lock=LOCK, link=None):
    """What is said of this box before a start; changes nothing."""
    try:
        fd = pidfd(os.getpid())
        kernel(424, fd, 0, 0, 0)
        os.close(fd)
        exact = True
    except OSError:
        exact = False
    free = re.search(r"MemAvailable:\s+(\d+)", read("/proc/meminfo", "r"))
    busy = [int(x) for x in (read(f, "r").strip() for f in glob.glob("/sys/class/drm/card*/device/gpu_busy_percent")) if x.isdigit()]
    used = [sum(int(read(f"{d}/mem_info_{m}_used", "r").strip() or 0) for m in ("gtt", "vram")) / 2 ** 30 for d in glob.glob("/sys/class/drm/card*/device")]
    return {"gpu_gib": round(max(used), 1) if used else None, "link": bool(link and listeners(link)), "python": list(sys.version_info[:2]), "pidfd": exact, "engines": engines(names), "free_gib": int(free[1]) // 1048576 if free else None, "busy": max(busy) if busy else None,
            "listening": bool(listeners(port)), "proc": os.path.exists("/proc/net/tcp"), "lock": locked(lock), "env": program("env", "true"), "timeout": program("timeout", "-s", "TERM", "-k", "1", "5", "true"),
            "missing": [x for x in ("bash", "flock", "pgrep", "awk") if not any(os.access(os.path.join(d, x), os.X_OK) for d in os.get_exec_path())]}


def locked(path=LOCK):
    """Whether somebody holds the GPU lock."""
    try:
        fd = os.open(os.path.expanduser(path), os.O_RDONLY)
    except FileNotFoundError:
        return False
    except PermissionError:
        raise Trouble(f"{path} cannot be read by this user: whether the GPU lock is free cannot be told")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return False
    except OSError:
        return True
    finally:
        os.close(fd)


def reserve(folder):
    """A folder nobody else has."""
    os.umask(0o077)
    os.makedirs(home(os.path.dirname(folder)), exist_ok=True)
    os.mkdir(home(folder))
    return True


SOURCE = r"""
set -euo pipefail
dump() { local k; for k in $(compgen -v); do
  [[ $k =~ ^[A-Z][A-Z0-9_]*$ ]] || continue
  [[ $(declare -p "$k" 2>/dev/null) =~ ^declare\ -[a-zA-Z]*[aA] ]] && printf 'LIST\0%s\0' "$k" && continue
  printf '%s\0%s\0' "$k" "${!k-}"; done; }
load() { RANK=$1; [ -z "$CALIB_CONF" ] || source "$CALIB_CONF" >/dev/null 2>&1 </dev/null; dump; }
load "$1"; printf 'END\0\0'
"""
PATHS = ("DEPLOY_DIR", "BUNDLE", "MODEL_DIR", "RANK_CACHE", "DS_KIT", "ENGRAM_DIR", "TOKEN_MAP", "RUN_ROOT", "PROMPT_DISK_DIR", "VISION_DIR", "EDIT")   # serve_load expands these itself
CHANGING = re.compile(r"BASH.*|EPOCH.*|LINENO|RANDOM|SRANDOM|SECONDS|FUNCNAME|PIPESTATUS|DIRSTACK|CALIB_CONF|RANK|LIST|END|_")


def shell(path, rank):
    """A bash's upper-case variables after it sourced the file as serve_lib.sh does: strict, in a function."""
    try:
        v = subprocess.run(["bash", "-c", SOURCE, "bash", str(rank)], env={**os.environ, "CALIB_CONF": path}, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30).stdout.split("\0")
    except subprocess.TimeoutExpired:
        v = []
    if v[-3:-1] != ["END", ""]:
        raise Trouble("bash does not get to the end of this configuration (does it exit, fail, or wait for input?). Nothing was started")
    return list(zip(v[:-3:2], v[1:-3:2]))


def flat(text, rank):
    """{key: value} of all a configuration sets for this rank here: the test copy is written from these plain values."""
    os.umask(0o077)
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "serve.conf"), "w") as f:
            f.write(text)
        none, got = dict(shell("", rank)), shell(os.path.join(d, "serve.conf"), rank)
    lists = [v for k, v in got if k == "LIST" and not CHANGING.fullmatch(v) and v not in ("GROUPS",)]
    if lists:
        raise Trouble(f"{lists[0]} is a list: write it as a plain value. Nothing was started")
    out, me = {}, os.path.expanduser("~") + "/"
    for k, v in got:
        if CHANGING.fullmatch(k) or none.get(k) == v and not re.search(rf"\b{k}=", text):
            continue
        out[k] = "$HOME/" + v[len(me):] if k in PATHS and v.startswith(me) else v   # so that both boxes' copies can be the same bytes
    return out


def effective(folder, rank, keys):
    """What the kit will get of the test copy, DEPLOY_DIR expanded."""
    got = dict(shell(home(folder + "/serve.conf"), rank))
    if "DEPLOY_DIR" in got:
        got["DEPLOY_DIR"] = got["DEPLOY_DIR"].replace("$HOME", os.path.expanduser("~")).replace("${HOME}", os.path.expanduser("~"))
    return {k: got.get(k, "") for k in keys}


@contextlib.contextmanager
def gate(folder):
    """A start's commands and its end exclude each other: what a command starts is visible before the end looks."""
    f = None
    try:
        f = open(home(folder + "/gate"), "a", opener=no_link)
        for _ in range(100):
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                time.sleep(0.1)
    except OSError:
        pass   # a full disk must not keep anybody from ending a start
    try:
        yield
    finally:
        if f:
            f.close()


def own(folder):
    """Refuses a folder that is a link or somebody else's: what is written and renamed there must be the run's own."""
    for p in (folder, os.path.dirname(folder)):
        try:
            x = os.lstat(home(p))
        except FileNotFoundError:
            continue
        if statmod.S_ISLNK(x.st_mode) or x.st_uid != os.getuid():
            raise Trouble(f"~/{p} is a link or not this user's: nothing was touched")


def prepare(folder, text):
    """A start's folder with its test copy of serve.conf."""
    if os.path.exists(home(os.path.dirname(folder) + "/finished")):
        raise Trouble("this run was ended by --cleanup: nothing more is started")
    os.umask(0o077)
    own(folder)
    os.makedirs(home(folder + "/run"))
    with gate(folder):
        if os.path.exists(home(folder + "/ended")):
            raise Trouble("this start was already ended")
        with open(home(folder + "/serve.conf"), "x", opener=no_link) as f:
            f.write(text)
        renew(folder)
    return True


def renew(folder):
    with open(home(folder + "/lease"), "w", opener=no_link) as f:
        f.write(str(time.time()))


def pulse(folder):
    """Renews the lease for every line that comes; ends with the caller."""
    while sys.stdin.readline():
        renew(folder)


def spawn_guard(folder, rid, code, lease_s, deadline_s, unit, lock=LOCK, grace_s=GRACE_S):
    """Starts the guard, outside this session."""
    path = home(folder + "/guard.py")
    with open(path, "x", opener=no_link) as f:
        f.write(code + f"\nguard({folder!r}, {rid!r}, {lease_s!r}, {deadline_s!r}, {unit!r}, {lock!r}, {grace_s!r})\n")
    cmd, env = [sys.executable, "-I", path], {**os.environ, GUARD: rid}
    if unit:
        subprocess.run(["systemd-run", "--user", "--quiet", "--collect", "--unit", "strixfold-guard-" + tail(rid), f"--setenv={GUARD}={rid}", f"--setenv=HOME={os.path.expanduser('~')}", *cmd], check=True, stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
    else:
        with open(home(folder + "/guard.log"), "w", opener=no_link) as log:
            subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    return True


def guards(rid):
    """The guard's pids."""
    out = []
    for p in os.listdir("/proc"):
        s = stat(p) if p.isdigit() and int(p) != os.getpid() else None
        if s and s[1] not in "ZX" and mark(p, rid) == "guard":
            out.append(int(p))
    return out


def guard(folder, rid, lease_s, deadline_s, unit, lock=LOCK, grace_s=GRACE_S):
    """Runs until the test is over; ends it when the lease is not renewed for lease_s, or after deadline_s."""
    for s in (signal.SIGHUP, signal.SIGINT):
        signal.signal(s, signal.SIG_IGN)
    began = seen = time.monotonic()
    last = None
    while not os.path.exists(home(folder + "/ended")):
        try:
            now = os.stat(home(folder + "/lease")).st_mtime_ns
        except OSError:
            now = last
        t = time.monotonic()
        if now != last:
            last, seen = now, t
        if t - seen > lease_s or t - began > deadline_s:
            break
        time.sleep(min(1, lease_s / 5))
    r = {}
    for _ in range(720):   # an hour: a rank that hangs in the driver may take long. A caller's stop may be at work too: both do the same, and both look
        try:
            r = sweep(folder, rid, None, unit, (), lock, grace_s, by_guard=True)
            if not r["ours"]:
                break
        except (OSError, Trouble, subprocess.SubprocessError):
            pass
        time.sleep(5)
    try:
        with open(home(folder + "/guard.json"), "w", opener=no_link) as f:
            json.dump(r, f)
    except OSError:
        pass


def lock_file(lock):
    """Makes the shared GPU lock's file as the kit would: a private one would shut other users out for good."""
    with contextlib.suppress(FileExistsError):
        os.close(os.open(os.path.expanduser(lock), os.O_RDONLY | os.O_CREAT | os.O_EXCL, 0o666))


def kit(folder, rid, script, args, limit_s, lock=LOCK):
    """One of the kit's own commands (serve-rank0.sh, serve-rank1.sh) for this run: {"rc", "out"}."""
    if args[0] == "lock":
        lock_file(lock)   # before the umask below
    os.umask(0o077)
    if not os.path.exists(script):
        raise Trouble(f"{script} is missing: deploy first (docs/GETTING-STARTED.md)")
    env = {k: v for k, v in os.environ.items() if k not in ("QUIET_TAG", GUARD, MARK)}
    env.update(RUN_ID=rid, TF_SERVE_CONF=home(folder + "/serve.conf"))
    with open(home(folder + f"/{args[0]}.log"), "w+", opener=no_link) as log:   # a file: what a script leaves running must not hold a pipe open
        with gate(folder):
            if os.path.exists(home(folder + "/ended")):
                raise Trouble("this start was already ended")
            if args[0] == "start" and "holder" not in [k for k, _ in owned(rid).values()]:
                raise Trouble("this run's GPU lock is gone: no rank was started")
            p = subprocess.Popen([script, *args], env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        try:
            rc = p.wait(limit_s)
        except subprocess.TimeoutExpired:
            rc = None
        log.seek(0)
        return {"rc": rc, "out": log.read()[-2000:]}


def resolved(folder, rid, rank):
    """What the kit's own loader made of the test copy (serve-rankN.sh check)."""
    try:
        return json.loads(read(home(f"{folder}/run/{rid}/resolved-rank{rank}.json"), "r"))
    except ValueError:
        raise Trouble("the kit's check left no resolved configuration in the test's folder")


def alive(rid):
    """[ranks, guards] of the run that live here."""
    return [sum(k == "rank" for k, _ in owned(rid).values()), len(guards(rid))]


def last_words(folder, rid, rank):
    """The end of a rank's log, without the lines that hold token ids."""
    lines = read(home(f"{folder}/run/{rid}/rank{rank}.log")).decode(errors="replace").splitlines()
    return " | ".join(x[:300] for x in lines if '"ids"' not in x)[-600:]


def forget_tokens(folder, rid):
    """Takes the token ids that TRACE_ROUNDS writes out of an ended run's rank logs."""
    own(f"{folder}/run/{rid}")
    for p in glob.glob(home(f"{glob.escape(folder)}/run/{rid}/rank*.log")):
        with contextlib.suppress(FileNotFoundError):
            os.unlink(p + ".new")
        with open(p, "rb", opener=no_link) as f, open(p + ".new", "xb") as g:
            for line in f:
                g.write(re.sub(rb', "(ids|drawn|top2)": .*', b', "ids": "removed"}', line))
        os.replace(p + ".new", p)


def starts(folder):
    """The starts of a run on this box, or None when it never was here."""
    own(folder)
    return None if not os.path.isdir(home(folder)) else sorted(x for x in os.listdir(home(folder)) if os.path.isdir(home(f"{folder}/{x}")))


def revoke(folder):
    """From here on nothing can start for this run: its test copy becomes the sign of the end, which needs no space."""
    own(folder)
    try:
        os.makedirs(home(folder), exist_ok=True)
    except OSError:
        pass
    with gate(folder):
        try:
            os.rename(home(folder + "/serve.conf"), home(folder + "/ended"))
        except OSError:
            try:
                with open(home(folder + "/ended"), "a", opener=no_link):
                    pass
            except OSError:
                pass   # no copy and no space: a command of the kit finds no configuration, and prepare() cannot write one


def was(folder, key):
    """A setting of an ended start's test copy."""
    v = re.findall(rf"^{key}='?([^'\n]*)'?$", read(home(folder + "/ended"), "r"), re.M)
    return v[-1] if v else ""


def units(rid):
    """The kit's systemd units of this run that are not over; their names end with the run id's last 24 characters."""
    p = subprocess.run(["systemctl", "--user", "list-units", "--all", "--plain", "--no-legend", f"tfp-*-{tail(rid)}.service"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
    if p.returncode != 0:
        raise OSError(0, "systemd does not say which units are left")
    return [v[0] for v in (x.split() for x in p.stdout.splitlines()) if len(v) > 2 and v[2] not in ("inactive", "failed")]


def sweep(folder, rid, port, unit, names=ENGINES, lock=LOCK, grace_s=GRACE_S, by_guard=False):
    """Ends a start on this box; left: what still is, in words (empty: gone); ours: whether that is this run's."""
    os.umask(0o077)
    revoke(folder)
    port = int(was(folder, "SERVE_PORT") or 0) if port == "its own" else port
    unit = was(folder, "SPAWN_UNIT") == "1" if unit is None else unit
    try:
        own(f"{folder}/run/{rid}")
        if os.path.isdir(home(f"{folder}/run/{rid}")):
            with open(home(f"{folder}/run/{rid}/stopping"), "a", opener=no_link):   # first_light.sh down: rank 1 then leaves in good order
                pass
    except (OSError, Trouble):
        pass
    asked, killed, quiet, until = {}, False, 0, time.monotonic() + grace_s + 60

    def still():
        out = [f"{k} process {p}" for p, (k, _) in owned(rid).items()]
        if unit:
            try:
                out += [f"unit {x}" for x in units(rid)]
            except (OSError, subprocess.SubprocessError) as e:
                out.append(getattr(e, "strerror", None) or "systemd does not answer")
        return out

    while quiet < 2 and time.monotonic() < until:
        have = owned(rid)
        first = {p: v for p, v in have.items() if v[0] != "holder"}   # the lock is let go after the rank
        for p, (kind, inner) in (first or have).items():
            t = time.monotonic()
            if p not in asked:
                asked[p] = t
                if not (kind == "rank" and inner):   # timeout hands SIGTERM to the rank inside it
                    hit(p, rid, signal.SIGTERM)
            elif t - asked[p] > (grace_s if kind == "rank" else min(10, grace_s)):
                hit(p, rid, signal.SIGKILL)
                killed = killed or kind == "rank"
        if not have and unit:   # a unit whose start was still on its way
            try:
                for x in units(rid):
                    have[x] = None
                    subprocess.run(["systemctl", "--user", "stop", x], stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
            except (OSError, subprocess.SubprocessError):
                pass   # still() says so
        quiet = 0 if have else quiet + 1
        time.sleep(0.5)
    left = still()
    if not left:
        try:
            forget_tokens(folder, rid)
        except (OSError, Trouble) as e:   # a full disk, say
            left.append(f"no process, but the token ids of the replies in ~/{folder}/run/{rid}/rank0.log ({e}): delete that file")
        if not os.path.exists(home(folder + "/ended")):
            left.append(f"no process, but ~/{folder} could not be marked as ended (a full disk?): a late command could still start")
    if not by_guard and not left:   # while anything is left the guard stays at it
        for sig in (None, signal.SIGTERM, signal.SIGKILL):   # it sees "ended" within a second or two and leaves by itself
            for p in guards(rid) if sig else ():
                hit(p, rid, sig)
            for _ in range(16):
                if not guards(rid):
                    break
                time.sleep(0.5)
        left += [f"guard process {p}" for p in guards(rid)]
    ours = bool(left)
    for _ in range(10):
        if not locked(lock):
            break
        time.sleep(0.5)
    else:
        left.append("the GPU lock is held" + ("" if left else " (not by this run)"))
    other = "" if ours else " (not by this run)"
    left += [f"engine {x} runs{other}" for x in engines(names)] if names else []
    if port and listeners(port):
        left.append(f"something listens on port {port}{other}")
    late = [x for x in still() if x not in left]   # the last word, after everything else
    return {"left": left + late, "killed": killed, "ours": ours or bool(late)}


def hardware():
    """What the box is, for the measurement file."""
    first = lambda text: text.strip().split("\n")[0].strip()   # noqa: E731
    cpu = re.search(r"^model name\s*:\s*(.+)$", read("/proc/cpuinfo", "r"), re.M)
    gfx = [m[1] for f in sorted(glob.glob("/sys/class/kfd/kfd/topology/nodes/*/properties")) for m in [re.search(r"^gfx_target_version ([1-9]\d*)$", read(f, "r"), re.M)] if m]
    return {"cpu": cpu[1].strip() if cpu else "", "product": first(read("/sys/class/dmi/id/product_name", "r")), "kernel": os.uname().release, "gfx": gfx[0] if gfx else "",
            "profile": first(read("/sys/firmware/acpi/platform_profile", "r"))}


def machine():
    """What tells this box from the other: the running kernel's own id, the same inside a container."""
    text = read("/proc/sys/kernel/random/boot_id", "r").strip()
    if not text:
        raise Trouble("the kernel does not say its boot id")
    return hashlib.sha256(text.encode()).hexdigest()


def finish(folder):
    """Marks a run whose every start is confirmed gone on both boxes; only such a folder is ever removed."""
    own(folder)
    if os.path.isdir(home(folder)):
        with open(home(folder + "/finished"), "a", opener=no_link):
            pass
    return True


def clean(folder):
    """Removes the runs in `folder` that finish() marked. -> (removed, kept)"""
    gone, kept = [], []
    own(folder)
    top = home(folder)
    for name in sorted(os.listdir(top)) if os.path.isdir(top) else ():
        p = os.path.join(top, name)
        if not re.fullmatch(r"\d{8}T\d{6}Z[0-9a-f]{4}", name) or os.path.islink(p) or not os.path.isdir(p):
            continue
        if not os.path.isfile(p + "/finished") or os.path.islink(p + "/finished"):
            kept.append(name)
            continue
        shutil.rmtree(p)
        gone.append(name)
    return gone, kept


def serve(call):
    """Runs one call from live.py and prints its result behind a word no login script prints."""
    try:
        r = {"ok": globals()[call["do"]](**call["with"])}
    except (Trouble, OSError, subprocess.SubprocessError) as e:
        r = {"trouble": f"{e}" if isinstance(e, Trouble) else f"{type(e).__name__}: {e}"}
    print("\nSTRIXFOLD-BOX " + json.dumps(r), flush=True)
