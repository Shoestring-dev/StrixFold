#!/usr/bin/env python3
"""agentic_eval.py [options]: a small multi-turn repository-fix eval over any OpenAI-compatible endpoint.

Each task is a directory under agentic/: repo/ (the starting tree, copied to a fresh temp dir per run), task.json
(prompt, allowed tools, step limit, timeout, the visible `test` command and the hidden `grade` command), and hidden/
(a grader that lives outside the workspace). The model may call read_file, write_file and run_tests only; the runner
applies them in the copy, then runs the hidden grader. A task passes only when the grader exits 0. No network is
needed by the tasks, every subprocess has a timeout, and paths are held inside the temp copy.

The dry run drives the repository's scripted fake server (zig/tests/server/fake_serve) instead of a GPU: it appends
`@script=fake-<task>-<step>` to the system message, which is how fake_serve picks its reply. Those replies live in
agentic/fake/scripts.json; they prove the harness end to end, never a model's quality.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTIC = os.path.join(HERE, "agentic")
MAX_READ = 64 << 10
MAX_WRITE = 64 << 10
MESSAGE_TAIL = 4000
GRADE_TAIL = 8000
DEFAULT_MAX_TOKENS = 1024
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # an environment proxy must not intercept local runs

SYSTEM = (
    "You are a software engineer fixing a small Python repository. Work only through the provided tools and use "
    "workspace-relative paths. read_file shows a file, write_file replaces a whole file, and run_tests runs the "
    "repository's test suite. Do not use the network. When the tests pass, reply with a short summary and make no "
    "tool calls."
)

TOOL_SPECS = {
    "read_file": {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file from the workspace (at most 64 KiB).",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Workspace-relative path"}},
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    "write_file": {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Replace a file with content (UTF-8, at most 64 KiB); creates it if needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Workspace-relative path"},
                    "content": {"type": "string", "description": "The file's complete new contents"},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        },
    },
    "run_tests": {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the repository's test command and return its exit status and output.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
}


class ToolError(Exception):
    pass


def tail_text(text, limit):
    if len(text) <= limit:
        return text
    return f"... [{len(text) - limit} earlier bytes omitted]\n" + text[-limit:]


def clean_env(workspace):
    """A small environment for task subprocesses: no inherited secrets, proxies pointed at a closed port."""
    python_dir = os.path.dirname(sys.executable)
    path = os.pathsep.join([python_dir, os.environ.get("PATH", "/usr/bin:/bin")])
    return {
        "PATH": path,
        "HOME": workspace,
        "TMPDIR": workspace,
        "PYTHONPATH": workspace,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "http_proxy": "http://127.0.0.1:9",
        "https_proxy": "http://127.0.0.1:9",
        "HTTP_PROXY": "http://127.0.0.1:9",
        "HTTPS_PROXY": "http://127.0.0.1:9",
        "NO_PROXY": "",
    }


def run_bounded(cmd, cwd, timeout, env, limit=GRADE_TAIL):
    """Run cmd with a timeout, the whole process group killed on expiry; return exit/timed_out/tail/wall_s."""
    started = time.monotonic()
    with tempfile.TemporaryFile() as sink:
        try:
            proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=sink,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as e:
            return {"exit": None, "timed_out": False, "wall_s": round(time.monotonic() - started, 3),
                    "output": f"{type(e).__name__}: {e}"}
        timed_out = False
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            code = proc.wait()
        sink.seek(0, os.SEEK_END)
        size = sink.tell()
        sink.seek(max(0, size - limit))
        raw = sink.read()
    text = raw.decode("utf-8", "replace")
    if size > limit:
        text = f"... [{size - limit} earlier bytes omitted]\n" + text
    return {"exit": code, "timed_out": timed_out, "wall_s": round(time.monotonic() - started, 3), "output": text}


def repo_files(root):
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for name in sorted(filenames):
            files.append(os.path.relpath(os.path.join(dirpath, name), root).replace(os.sep, "/"))
    return files


def load_tasks():
    tasks = []
    for name in sorted(os.listdir(AGENTIC)):
        directory = os.path.join(AGENTIC, name)
        manifest = os.path.join(directory, "task.json")
        if not os.path.isfile(manifest):
            continue
        with open(manifest, encoding="utf-8") as handle:
            task = json.load(handle)
        task.setdefault("id", name)
        task["_dir"] = directory
        for key in ("prompt", "id"):
            if not isinstance(task.get(key), str) or not task[key].strip():
                raise ValueError(f"{manifest}: {key} must be a non-empty string")
        for key in ("test", "grade"):
            cmd = task.get(key)
            if not isinstance(cmd, list) or not cmd or not all(isinstance(x, str) and x for x in cmd):
                raise ValueError(f"{manifest}: {key} must be a non-empty list of strings")
        tools = task.get("tools")
        if not isinstance(tools, list) or not tools or any(t not in TOOL_SPECS for t in tools):
            raise ValueError(f"{manifest}: tools must list some of {', '.join(TOOL_SPECS)}")
        for key, floor in (("max_steps", 1), ("timeout_s", 1), ("test_timeout_s", 1)):
            value = task.get(key)
            if not isinstance(value, int) or value < floor:
                raise ValueError(f"{manifest}: {key} must be an integer >= {floor}")
        if not os.path.isdir(os.path.join(directory, "repo")):
            raise ValueError(f"{manifest}: repo/ is missing")
        tasks.append(task)
    if not tasks:
        raise ValueError(f"no tasks found under {AGENTIC}")
    return tasks


def resolve_command(task, key, workspace):
    return [part.replace("{task}", task["_dir"]).replace("{workspace}", workspace) for part in task[key]]


def workspace_path(root, rel):
    if not isinstance(rel, str) or not rel.strip():
        raise ToolError("path must be a non-empty string")
    if os.path.isabs(rel) or rel.startswith("~"):
        raise ToolError("path must be workspace-relative")
    parts = rel.replace("\\", "/").split("/")
    if any(part == ".." for part in parts):
        raise ToolError("path may not contain '..'")
    target = os.path.realpath(os.path.join(root, rel))
    if target != root and not target.startswith(root + os.sep):
        raise ToolError("path escapes the workspace")
    return target


def execute_tool(task, workspace, name, arguments, deadline):
    """Apply one allowed tool call in the workspace copy; return (message text for the model, compact record)."""
    if name not in task["tools"]:
        return f"error: tool {name!r} is not allowed; available: {', '.join(task['tools'])}", {"error": "not_allowed"}
    if not isinstance(arguments, dict):
        return "error: arguments must be a JSON object", {"error": "bad_arguments"}
    if name == "read_file":
        try:
            path = workspace_path(workspace, arguments.get("path"))
            if not os.path.isfile(path):
                raise ToolError("not a file")
            size = os.path.getsize(path)
            with open(path, "rb") as handle:
                raw = handle.read(MAX_READ + 1)
        except (ToolError, OSError) as e:
            return f"error: {e}", {"error": str(e)}
        text = raw[:MAX_READ].decode("utf-8", "replace")
        if size > MAX_READ:
            text += f"\n... [file is {size} bytes; only the first {MAX_READ} are shown]"
        return text, {"bytes": size}
    if name == "write_file":
        content = arguments.get("content")
        if not isinstance(content, str):
            return "error: content must be a string", {"error": "bad_content"}
        raw = content.encode("utf-8")
        if len(raw) > MAX_WRITE:
            return f"error: content is {len(raw)} bytes; the limit is {MAX_WRITE}", {"error": "too_large"}
        try:
            path = workspace_path(workspace, arguments.get("path"))
            if os.path.isdir(path):
                raise ToolError("path is a directory")
            os.makedirs(os.path.dirname(path) or workspace, exist_ok=True)
            with open(path, "wb") as handle:
                handle.write(raw)
        except (ToolError, OSError) as e:
            return f"error: {e}", {"error": str(e)}
        return f"wrote {len(raw)} bytes to {os.path.relpath(path, workspace)}", {"bytes": len(raw)}
    if name == "run_tests":
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return "error: the task's time budget is exhausted", {"exit": None, "timed_out": True}
        timeout = min(float(task["test_timeout_s"]), remaining)
        result = run_bounded(resolve_command(task, "test", workspace), workspace, timeout, clean_env(workspace),
                             limit=MESSAGE_TAIL)
        status = f"timed out after {timeout:.0f}s" if result["timed_out"] else f"exit {result['exit']}"
        text = f"{status} in {result['wall_s']:.2f}s\n{result['output']}"
        return tail_text(text, MESSAGE_TAIL), {"exit": result["exit"], "timed_out": result["timed_out"],
                                               "wall_s": result["wall_s"]}
    return f"error: tool {name!r} is not implemented", {"error": "unknown"}


def endpoint_url(base_url):
    base = base_url.rstrip("/")
    if base.endswith("/v1/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def chat(cfg, messages, tools, max_tokens, timeout):
    body = {
        "model": cfg.model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "max_tokens": max_tokens,
        "temperature": cfg.temperature,
        "stream": False,
    }
    if cfg.top_k is not None:
        body["top_k"] = cfg.top_k
    if cfg.seed is not None:
        body["seed"] = cfg.seed
    request = urllib.request.Request(endpoint_url(cfg.base_url), json.dumps(body).encode("utf-8"),
                                     {"Content-Type": "application/json"})
    try:
        with OPENER.open(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:2000]
        raise RuntimeError(f"HTTP {e.code}: {detail}") from e
    except Exception as e:  # connection, DNS, timeout, TLS: one recorded error, the batch moves on
        raise RuntimeError(f"{type(e).__name__}: {e}") from e
    try:
        reply = json.loads(raw)
    except ValueError as e:
        raise RuntimeError(f"reply is not JSON: {raw[:500]!r}") from e
    if reply.get("error"):
        raise RuntimeError(f"server error: {json.dumps(reply['error'])[:1000]}")
    if not reply.get("choices"):
        raise RuntimeError(f"reply has no choices: {json.dumps(reply)[:1000]}")
    return reply


def assistant_message(message):
    """The assistant turn echoed back on the next request, with the fields a tool loop needs."""
    out = {"role": "assistant", "content": message.get("content") or ""}
    if message.get("reasoning_content"):
        out["reasoning_content"] = message["reasoning_content"]
    if message.get("tool_calls"):
        out["tool_calls"] = message["tool_calls"]
    return out


def normalize_calls(message, step):
    """(id, name, arguments, problem, echoed call): arguments parse to an object, or carry an error marker."""
    calls = []
    for index, raw in enumerate(message.get("tool_calls") or []):
        function = raw.get("function") or {}
        name = function.get("name") if isinstance(function, dict) else None
        value = function.get("arguments") if isinstance(function, dict) else None
        args, problem = {}, None
        if isinstance(value, str):
            if value.strip():
                try:
                    args = json.loads(value)
                except ValueError as e:
                    problem = f"arguments are not JSON: {e}"
        elif isinstance(value, dict):
            args = value
        elif value is not None:
            problem = "arguments are neither a string nor an object"
        if not isinstance(args, dict):
            problem = problem or "arguments are not a JSON object"
            args = {}
        call_id = raw.get("id") or f"call_{step}_{index}"
        echoed = {"id": call_id, "type": raw.get("type") or "function",
                  "function": {"name": name or "", "arguments": json.dumps(args, ensure_ascii=False)}}
        calls.append((call_id, name or "", args, problem, echoed))
    return calls


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def run_task(task, cfg):
    workspace = os.path.realpath(tempfile.mkdtemp(prefix=f"agentic-{task['id']}-"))
    started = time.monotonic()
    deadline = started + task["timeout_s"]
    max_steps = cfg.steps or task["max_steps"]
    max_tokens = cfg.max_tokens or task.get("max_tokens") or DEFAULT_MAX_TOKENS
    files = repo_files(os.path.join(task["_dir"], "repo"))
    shutil.copytree(os.path.join(task["_dir"], "repo"), workspace, dirs_exist_ok=True)
    tools = [TOOL_SPECS[name] for name in task["tools"]]
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": task["prompt"] + "\n\nStarting files:\n" +
         "\n".join(f"  {path}" for path in files)},
    ]
    record = {
        "id": task["id"], "prompt": task["prompt"], "workspace": workspace, "pass": False, "status": "running",
        "hit_step_limit": False, "steps": 0, "tool_calls": 0, "repeat_calls": 0, "prompt_tokens": 0,
        "completion_tokens": 0, "usage_replies": 0, "wall_s": None, "finish_reasons": [], "hit_max_tokens": False,
        "final_answer": "", "error": None, "transcript": [], "test": None,
    }
    seen, final = set(), ""
    try:
        while record["steps"] < max_steps:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                record["status"], record["error"] = "timeout", f"task budget of {task['timeout_s']}s is spent"
                break
            if cfg.dry_run:
                messages[0]["content"] = SYSTEM + f"\n\n@script=fake-{task['id']}-{record['steps']}"
            try:
                reply = chat(cfg, messages, tools, max_tokens, min(cfg.request_timeout, remaining))
            except RuntimeError as e:
                record["status"], record["error"] = "request_error", str(e)
                break
            record["steps"] += 1
            choice = reply["choices"][0]
            message = choice.get("message") or {}
            content = message.get("content") or ""
            record["finish_reasons"].append(choice.get("finish_reason") or "")
            record["hit_max_tokens"] |= choice.get("finish_reason") == "length"
            usage = reply.get("usage") or {}
            if usage:
                record["usage_replies"] += 1
            for key in ("prompt_tokens", "completion_tokens"):
                if isinstance(usage.get(key), int):
                    record[key] += usage[key]
            calls = normalize_calls(message, record["steps"])
            if not calls:
                final = content or message.get("reasoning_content") or ""
                record["status"] = "finished"
                break
            assistant = assistant_message(message)
            assistant["tool_calls"] = [echoed for _, _, _, _, echoed in calls]
            messages.append(assistant)
            for call_id, name, args, problem, _ in calls:
                record["tool_calls"] += 1
                key = (name, canonical(args))
                if key in seen:
                    record["repeat_calls"] += 1
                else:
                    seen.add(key)
                if problem:
                    result, meta = f"error: {problem}", {"error": problem}
                else:
                    if cfg.dry_run and cfg.show_calls:
                        print(f"  {task['id']} step {record['steps']}: {name}({canonical(args)[:160]})", flush=True)
                    result, meta = execute_tool(task, workspace, name, args, deadline)
                messages.append({"role": "tool", "tool_call_id": call_id, "content": result})
                entry = {"step": record["steps"], "name": name, "arguments": args, "result": tail_text(result, 400)}
                entry.update(meta)
                record["transcript"].append(entry)
        else:
            record["hit_step_limit"] = True
            record["status"] = "step_limit"
        record["final_answer"] = tail_text(final, 2000)
        test_cmd = resolve_command(task, "grade", workspace)
        remaining = max(1.0, min(float(task["test_timeout_s"]), deadline - time.monotonic()))
        test = run_bounded(test_cmd, workspace, remaining, clean_env(workspace), limit=GRADE_TAIL)
        record["test"] = {
            "command": [part.replace(workspace, "{workspace}").replace(task["_dir"], "{task}") for part in test_cmd],
            "exit": test["exit"], "timed_out": test["timed_out"], "wall_s": test["wall_s"],
            "output": test["output"],
        }
        record["pass"] = test["exit"] == 0 and record["status"] in ("finished", "step_limit")
    finally:
        record["wall_s"] = round(time.monotonic() - started, 3)
        if cfg.keep_workspaces:
            print(f"kept {task['id']}: {workspace}", flush=True)
        else:
            shutil.rmtree(workspace, ignore_errors=True)
            record["workspace"] = None
    return record


def verify_tasks(tasks):
    """Run the visible and hidden commands on untouched starting repos: both must fail, or the task is mis-authored."""
    rows, ok = [], True
    for task in tasks:
        workspace = tempfile.mkdtemp(prefix=f"verify-{task['id']}-")
        try:
            shutil.copytree(os.path.join(task["_dir"], "repo"), workspace, dirs_exist_ok=True)
            env = clean_env(workspace)
            visible = run_bounded(resolve_command(task, "test", workspace), workspace, task["test_timeout_s"], env)
            hidden = run_bounded(resolve_command(task, "grade", workspace), workspace, task["test_timeout_s"], env)
        finally:
            shutil.rmtree(workspace, ignore_errors=True)
        good = visible["exit"] not in (0, None) and not visible["timed_out"] and \
            hidden["exit"] not in (0, None) and not hidden["timed_out"]
        ok = ok and good
        rows.append((task["id"], visible, hidden, good))
    width = max([len(r[0]) for r in rows] + [4])
    print(f"{'task':{width}}  {'visible':>9}  {'hidden':>9}  starting repo")
    for name, visible, hidden, good in rows:
        def cell(result):
            if result["timed_out"]:
                return "timeout"
            return "fail" if result["exit"] not in (0, None) else f"exit {result['exit']}"
        print(f"{name:{width}}  {cell(visible):>9}  {cell(hidden):>9}  {'broken (good)' if good else 'NOT BROKEN'}")
    passed = sum(1 for row in rows if row[3])
    print(f"starting repos that fail both commands: {passed}/{len(rows)}")
    return 0 if ok else 1


def preflight(cfg):
    base = cfg.base_url.rstrip("/")
    if base.endswith("/v1/chat/completions"):
        base = base[: -len("/v1/chat/completions")]
    elif base.endswith("/v1"):
        base = base[:-3]
    url = base + "/v1/models"
    try:
        OPENER.open(url, timeout=5).read()
        return True, ""
    except urllib.error.HTTPError as e:
        return True, f"server answered HTTP {e.code} to {url}"  # it is listening; the chat route is what matters
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def print_table(records):
    width = max([len(r["id"]) for r in records] + [4])
    print(f"{'task':{width}}  {'result':<6}  {'steps':>5}  {'calls':>5}  {'rep':>4}  {'prompt':>8}  "
          f"{'compl':>8}  {'wall_s':>7}")
    for r in records:
        print(f"{r['id']:{width}}  {('PASS' if r['pass'] else 'FAIL'):<6}  {r['steps']:>5}  {r['tool_calls']:>5}  "
              f"{r['repeat_calls']:>4}  {r['prompt_tokens']:>8}  {r['completion_tokens']:>8}  "
              f"{r['wall_s']:>7.1f}")
    passed = sum(1 for r in records if r["pass"])
    print(f"pass rate: {passed}/{len(records)} ({100.0 * passed / len(records):.1f}%)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     epilog="Tasks live under tools/dsv41-hip/agentic/. "
                                            "The dry run needs fake_serve on 127.0.0.1:8903 (see AGENTIC.md).")
    parser.add_argument("--base-url", default=None, help="server origin (default http://127.0.0.1:8000; dry: :8903)")
    parser.add_argument("--model", default=None, help="served model name (dry run defaults to 'fake')")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None, help="override every task's step limit")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help=f"reply cap (default per task, else {DEFAULT_MAX_TOKENS})")
    parser.add_argument("--request-timeout", type=float, default=300.0, help="per-request timeout, seconds")
    parser.add_argument("--out", default="receipts.json", help="receipts file (default receipts.json)")
    parser.add_argument("--only", default=None, help="comma-separated task ids")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true",
                       help="use fake_serve's scripted replies and @script= turn hints (no GPU, no model)")
    group.add_argument("--verify-tasks", action="store_true",
                       help="check that every task's visible and hidden commands fail on its starting repo")
    parser.add_argument("--keep-workspaces", action="store_true", help="keep each task's temp workspace")
    parser.add_argument("--show-calls", action="store_true", help="print each dry-run tool call as it runs")
    cfg = parser.parse_args()
    if cfg.steps is not None and cfg.steps < 1:
        parser.error("--steps must be >= 1")
    if cfg.max_tokens is not None and cfg.max_tokens < 1:
        parser.error("--max-tokens must be >= 1")
    if cfg.request_timeout <= 0:
        parser.error("--request-timeout must be positive")
    if cfg.dry_run:
        cfg.base_url = cfg.base_url or "http://127.0.0.1:8903"
        cfg.model = cfg.model or "fake"
    else:
        cfg.base_url = cfg.base_url or "http://127.0.0.1:8000"
        if not cfg.model and not cfg.verify_tasks:
            parser.error("--model is required (unless --dry-run or --verify-tasks)")
    try:
        tasks = load_tasks()
    except (OSError, ValueError) as e:
        print(f"agentic_eval: {e}", file=sys.stderr)
        return 2
    if cfg.only:
        wanted = [x.strip() for x in cfg.only.split(",") if x.strip()]
        known = {t["id"] for t in tasks}
        missing = [x for x in wanted if x not in known]
        if missing:
            print(f"agentic_eval: unknown task id(s) {', '.join(missing)}; known: {', '.join(sorted(known))}",
                  file=sys.stderr)
            return 2
        tasks = [t for t in tasks if t["id"] in wanted]
    if not tasks:
        print("agentic_eval: no tasks selected", file=sys.stderr)
        return 2
    if cfg.verify_tasks:
        return verify_tasks(tasks)
    if cfg.dry_run:
        alive, note = preflight(cfg)
        if not alive:
            print(f"agentic_eval: dry run needs fake_serve at {cfg.base_url} ({note}).", file=sys.stderr)
            print("  ZIG=$HOME/opt/zig-aarch64-macos-0.17.0/zig bash zig/tests/server/build.sh", file=sys.stderr)
            print("  ./zig-out/server/fake_serve serve tools/dsv41-hip/agentic/fake --port 8903", file=sys.stderr)
            return 2
        print(f"dry run: {cfg.base_url} model={cfg.model}; replies come from agentic/fake/scripts.json, not a model",
              flush=True)
    records = []
    for task in tasks:
        record = run_task(task, cfg)
        records.append(record)
        print(f"{record['id']}: {'PASS' if record['pass'] else 'FAIL'} ({record['status']})", flush=True)
        if record["error"]:
            print(f"  error: {record['error']}", flush=True)
    print()
    print_table(records)
    receipts = {
        "tool": "agentic_eval",
        "version": 1,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_url": cfg.base_url,
        "model": cfg.model,
        "dry_run": cfg.dry_run,
        "sampling": {"temperature": cfg.temperature, "top_k": cfg.top_k, "seed": cfg.seed},
        "max_tokens": cfg.max_tokens,
        "tasks": records,
        "summary": {"passed": sum(1 for r in records if r["pass"]), "total": len(records),
                    "pass_rate": round(sum(1 for r in records if r["pass"]) / len(records), 4)},
    }
    out_dir = os.path.dirname(os.path.abspath(cfg.out))
    os.makedirs(out_dir, exist_ok=True)
    with open(cfg.out, "w", encoding="utf-8") as handle:
        json.dump(receipts, handle, indent=1, ensure_ascii=False)
        handle.write("\n")
    print(f"receipts: {cfg.out}")
    return 1 if any(r["status"] == "request_error" for r in records) else 0


if __name__ == "__main__":
    sys.exit(main())
