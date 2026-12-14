# AGENTIC: a multi-turn repository-fix smoke test

`agentic_eval.py` drives an OpenAI-compatible `/v1/chat/completions` endpoint with tools and a multi-turn loop, and
scores whole tasks pass/fail. It exists because the published quality numbers (MMLU-Pro, HumanEval+) are single-shot
and cannot see the failures agent use produces: repeated tool calls, reasoning replay drift, replies that run to
max_tokens, tools that stop being used on long histories, and repairs that need more than one file.

## What it measures, and what it does not

It measures one thing: **can the served model, through `read_file` / `write_file` / `run_tests` over several turns,
turn a small broken repository into one that passes a hidden test it was never shown?** Each run records steps, tool
calls, repeat calls (same tool and same arguments as an earlier call in the same task), prompt and completion tokens,
wall time, finish reasons, whether the step limit or `max_tokens` was hit, the final hidden-test output, and the
transcript.

It does **not** support any quality claim about DeepSeek-V4.1-Flash or this port. There are three tasks, written
alongside the harness; **n=3 is a smoke test, not a benchmark result**. The pass rate here
is not comparable to MMLU-Pro, HumanEval+, or the sibling fork's 19-task Agentic19 numbers. Treat it as a wiring and
regression check: it can prove the endpoint completes a tool loop, that the adapter can edit code, and that a change
did not break that ability. It cannot rank two models or two checkpoints.

## Layout

```
tools/dsv41-hip/agentic_eval.py          the runner
tools/dsv41-hip/agentic/<task>/
  task.json                              prompt, tools, step limit, timeout, visible test, hidden grade
  repo/                                  the starting repository copied into a temp dir per run
  hidden/                                graders, outside the model's workspace
tools/dsv41-hip/agentic/fake/            a copied vocab.json and the scripted replies for --dry-run
```

`task.json`:

```json
{
 "id": "off-by-one-pages",
 "prompt": "what the model is asked to do",
 "tools": ["read_file", "write_file", "run_tests"],
 "max_steps": 10,
 "timeout_s": 180,
 "test_timeout_s": 30,
 "test":  ["python3", "-m", "unittest", "discover", "-s", ".", "-p", "test_*.py"],
 "grade": ["python3", "{task}/hidden/test_pager_hidden.py", "{workspace}"]
}
```

`test` is what the model's `run_tests` call executes. `grade` is the hidden command that decides pass/fail; it runs
once after the loop, even if the model stops early or runs out of steps. `{task}` is the task directory and
`{workspace}` the temp copy. A task passes only when `grade` exits 0 and the request loop did not fail. Hitting the
step limit or `max_tokens` is recorded and does not by itself fail a task that is actually fixed.

The tools are deliberately tiny and bounded: `read_file` and `write_file` take workspace-relative paths (no `..`, no
absolute paths, realpath checked), 64 KiB each way; `run_tests` takes no arguments and runs the visible command.
There is no shell tool, so task commands come only from `task.json`, never from model output.

The three tasks:

| Task | What it exercises |
|---|---|
| `off-by-one-pages` | read a module, see a wrong slice, replace one file, rerun tests (3 calls) |
| `invoice-two-files` | two failing tests; fixing the report exposes that `money.py` also needs a change (two writes, two test runs) |
| `cached-settings` | looks correct on reading; only `run_tests` shows that returned lists alias the cache |

The visible tests fail on each starting repo, and each hidden grader is stricter than its visible test (edge pages,
odd cents, list aliasing and `reset_cache`). `--verify-tasks` re-checks that every starting repo is honestly broken.

## Running it

### Dry run, no GPU: the repository's scripted fake server

The dry run proves the harness end to end: HTTP tool calls, multi-turn history, file edits, hidden grading, receipts.
It proves nothing about a model, because the replies are scripted in `agentic/fake/scripts.json`. `fake_serve` picks
a reply by the last `@script=NAME` in the prompt, so `--dry-run` alone appends `@script=fake-<task>-<step>` to the
system message; a real run never sends that marker.

```
# once, on any box with Zig 0.17.0
ZIG=$HOME/opt/zig-aarch64-macos-0.17.0/zig bash zig/tests/server/build.sh

# terminal 1: the scripted engine on the copied fixtures (the shared parity fixtures are untouched)
./zig-out/server/fake_serve serve tools/dsv41-hip/agentic/fake --port 8903

# terminal 2
python3 tools/dsv41-hip/agentic_eval.py --dry-run --out /tmp/receipts-dry.json
python3 tools/dsv41-hip/agentic_eval.py --verify-tasks          # no server needed
```

Expected dry-run table (measured 2026-12-13, 3/3; the token counts are fake-engine counts):

```
task               result  steps  calls   rep    prompt     compl   wall_s
cached-settings    PASS        5      4     1     17733      1165      0.1
invoice-two-files  PASS        7      6     1     22656      1066      0.1
off-by-one-pages   PASS        4      3     0      8836       610      0.1
pass rate: 3/3 (100.0%)
```

`rep` is 1 for the two tasks that call `run_tests` twice with the same arguments: that is the repeat-call counter
working, not a model failure.

### The pair, with a real model

The server is on node0 (rank 0) at `127.0.0.1:18080` and is served as `dsv41` per `serve.conf`. Run the harness on
node0 (or tunnel the port; the server binds localhost by default):

```
python3 tools/dsv41-hip/agentic_eval.py \
    --base-url http://127.0.0.1:18080 --model dsv41 \
    --temperature 0 --top-k 20 --seed 1234 \
    --out receipts-agentic.json
```

For a sampled run use the settings under test; `--top-k` and `--seed` are sent only when given, and temperature is
always sent (default 0). `--steps` overrides every task's limit, `--max-tokens` caps each reply
(default 1024, or the task's own), `--only id[,id]` selects tasks, and `--out` is the receipts file. The server's
`THINKING` setting applies; with thinking on, `max_tokens` counts reasoning tokens too, so leave headroom.

The model must offer tool calling. The runner sends all tools permitted by the task, `tool_choice: "auto"`, and
non-streamed requests. A reply with no tool calls ends the loop; every tool call is executed in the temp copy in
order, and its result is appended as a `tool` message before the next request.

## Receipts

`--out receipts.json` writes one record per task: `pass`, `status` (`finished`, `step_limit`, `timeout`,
`request_error`), `hit_step_limit`, `steps`, `tool_calls`, `repeat_calls`, `prompt_tokens`, `completion_tokens`,
`hit_max_tokens`, `finish_reasons`, `wall_s`, `final_answer`, the full `transcript` (each call's name, arguments,
result, exit status, wall time), and `test` with the hidden command, exit, timeout flag and output tail. The
top-level `summary` is the pass count and rate. A transport failure is recorded and the batch continues.

## Safety and honesty

- The starting repo is copied to a fresh temp dir; edits and tests happen there, and the hidden grader lives outside
  it. Paths are realpath-checked against the copy. The temp dir is removed unless `--keep-workspaces` is given.
- Every subprocess has a deadline (per task and per test command); on expiry the whole process group is killed.
  The HTTP request timeout is `--request-timeout` clipped to the task's remaining budget.
- Tasks get a stripped environment with `HOME`/`TMPDIR` in the workspace and proxies pointed at a closed port, and
  the visible/hidden commands are authored in `task.json` (no shell, no model input). This is **not** a sandbox:
  the test commands import the model's code and run it as your user, and the proxy variables only catch accidental
  HTTP. Run only tasks you trust, and do not put secrets in the environment.
- The fake fixtures under `agentic/fake/` are a copy (`vocab.json`) plus new scripts; the shared
  `zig/tests/server/fixtures/` files that the parity goldens use are not modified.

## Adding a task

Create `agentic/<id>/` with `repo/`, `hidden/` and `task.json`, then run
`python3 tools/dsv41-hip/agentic_eval.py --verify-tasks --only <id>`: both the visible and the hidden command must
fail on the untouched starting repo, or the task is measuring nothing. Keep the prompt precise about the required
behavior, keep the visible test honest, and make the hidden grader stricter but not clairvoyant. For a dry-run
fixture, add `fake-<id>-<step>` replies to `agentic/fake/scripts.json` in the same chunk format as the shared
fixtures (`"chunks": [["text"], ["<|im_end|>"]]`).
