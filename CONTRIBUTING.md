# Contributing to StrixFold

StrixFold runs DeepSeek-V4.1-Flash across two AMD Strix Halo boxes. It is a fork of TensorFold. This page is about
pull requests to StrixFold. A change to TensorFold itself (Metal, CUDA, other models) belongs in
[TensorFold's repository](https://github.com/ashhart/TensorFold), whose own guide is kept
[here](docs/upstream/CONTRIBUTING.md).

You don't need two boxes to help. Docs, tools, host tests and results from your hardware are all welcome.

## Before you start

- **One change per pull request.** Two fixes that don't need each other are two pull requests. If one needs another,
  say so in the description.
- **Open an issue first** for a large change: a new transport, a new model, or anything that changes the arithmetic.
- **Start from the latest `main`.** We rebase a pull request onto `main` before it lands. Your commits keep your name.

## Rules for the code

- **The default output must not change.** With the shipped `serve.conf`, the same request gives the same logits and the
  same reply as `main`, drafts on or off. A bug fix that has to change them says so, and says why the new output is right.
- **A new setting is off by default.** Leaving it empty, or out of the file, must give exactly what `main` does. A
  speed-up with the same bits can be on by default if it passes the gate below that way, with a value that turns it off.
- **A new setting is documented** in [serve.conf](tools/dsv41-hip/serve.conf) beside its key: what it does, its valid
  values, what empty means, and whether it goes to rank 0, rank 1 or both. If it changes how someone would tune a pair,
  add it to [docs/TUNING.md](docs/TUNING.md) too. `serve_lib.sh` refuses a bad value and names the key.
- **A setting that both ranks must share** goes into the handshake, so a mismatch is refused at start.
- **If a path isn't bit-exact, say so** in `serve.conf` and in the pull request. It can only be opt-in.
- **Never hang.** When something fails, the pair must end with an error, not leave one box waiting for the other.

## Build and test

Use the Zig version in `.zig-version` (0.17.0).

**On any Linux machine, with no AMD GPU:**

```sh
zig build test test-server                 # unit tests: engine core, DeepSeek family, server
for t in tools/dsv41-hip/test_serve_*.sh; do "$t" || echo "FAILED $t"; done    # serve.conf keys
python3 tools/strixfold/test_doctor.py     # the doctor, and what it quotes from the guides
python3 tools/zig/lean_check.py --count    # style: fails if there are more problems than before
```

On Linux, `zig build test` alone leaves out the server's tests. A Mac is not enough: there the same command also builds
TensorFold's Metal parts, and tests that make Linux calls fail.

**With ROCm installed,** set up as in [Getting started](docs/GETTING-STARTED.md):

```sh
tools/dsv41-hip/zig_build.sh test test-server test-dsv41-hip-host      # adds the HIP host tests; no GPU work
```

`zig_build.sh` is written for a Strix Halo box. It needs systemd, looks for Zig at `~/opt/zig/zig` (set `ZIG` for another
path), runs 8 jobs and pins them to cores 8-15 and 24-31. On a smaller machine, or one without systemd, call Zig itself
and choose the number of jobs:

```sh
zig build test test-server test-dsv41-hip-host -j4
```

**On a Strix Halo box,** the GPU tests too. They need the Triton kit from
[BUILD_AND_RUN.md, section 2](tools/dsv41-hip/BUILD_AND_RUN.md#2-build-node1-from-a-clean-committed-tree):

```sh
tools/dsv41-hip/zig_build.sh native-hip dsv41-hip-gpu-test -Dhip-triton-kit=$HOME/tfp/tri/kit/gfx1151
tools/dsv41-hip/run_gpu_tests.sh
```

Add a test that fails without your change and passes with it. If you can't, say why. A new `serve.conf` key gets a
`test_serve_*.sh` like the ones there.

`lean_check.py` checks `zig/` and `tools/zig/`: files up to 600 lines, and comments of one line, up to 120 columns.
`main` already has many problems, so `--count` compares yours with the number in `tools/zig/lean_count.txt` and fails only
if you add some. Without `--count` it lists them all. If you removed some, lower the number in that file.

GitHub runs the tests that need no GPU on every pull request: the Zig tests, the shell and Python tests, and the lean
check ([host-tests.yml](.github/workflows/host-tests.yml)). It does not run the HIP host tests or anything on a GPU, and a
green run does not replace the two-box gate.

## Evidence

Say what you ran and what came out, and what you did not run. "Not run, I have no RDMA card" is a good answer. A pull
request without that line costs everyone a round of questions.

| Your change | What we need |
|---|---|
| Docs only | Nothing to run. Say where each number comes from |
| Host code, scripts, tests | The host tests: passed, failed and skipped, on yours and on `main` |
| Engine or kernels | The host and GPU tests. If you have a pair: the same requests on `main` and on yours, with the same logits hashes and replies |
| Speed | Before and after on the same pair, same settings and prompts, in turns (main, yours, main, yours). Give every run, not only the best |
| A new setting | The above with it off, and what it does when on |
| A failure that ended or hung a pair | How to cause it, and both ranks' last log lines before and after |
| RDMA, other packs, other hardware | Your own runs. We have USB4 only, and can't check these for you |

For a speed or output claim, name the commit, the boxes, the link, ROCm and the kernel, the model pack, and every
`serve.conf` key you changed. [RESULTS.md](docs/RESULTS.md#how-we-measure) says how we measure.

## The two-box gate

Before an engine change lands, we run it on our own pair: two Bosgame M5s, TCP over two USB4 cables. You don't have to run
this yourself, but it is what decides.

1. Your branch is rebased on `main`, built, and deployed to both boxes. Several pull requests may be gated together.
2. The lane gate ([lane_gate.sh](tools/dsv41-hip/qual/lane_gate.sh)) sends the same eight requests to `main` and to your
   build. It runs on 1017 with drafts off, on 1017 with drafts on, and on 1214.
3. Every prompt's logits SHA-256 and every reply must equal `main`'s: 8 of 8 in each run.
4. If the change is about speed or could cost some, we time both builds in turns on the same prompts.
5. If it adds a setting, the gate runs with the setting off. We also try it on when our boxes can.

We post the result in the pull request. A change that doesn't reach the engine, such as docs or a host tool, skips the gate.

To run the lane gate on your own pair, read the top of `lane_gate.sh`: it takes a configuration, a name and a file of
requests, and writes each request's logits hash and reply hash to `lane.json`.

## Commits and privacy

- Small commits, one topic each. The first line says what changes and where, as in `git log`.
- For code ported from TensorFold or another project, keep its author on the commit, name the source commit, and add
  a line to [CHANGES.md](CHANGES.md). Other code needs its licence in `THIRD_PARTY_NOTICES.md`.
- Use a public name and a GitHub noreply address. No tool co-author lines.
- Leave out private host names, home directories, addresses and keys, in code, logs and test files alike.

## Results and bugs

- **Numbers from your pair:** the **Results from your hardware** issue form
  ([what to run](docs/COMMUNITY-RESULTS.md#add-yours)).
- **A bug:** the **Bug report** issue form. It asks for the commit, both boxes, the link, ROCm and the kernel, the
  `serve.conf` keys you changed and both ranks' logs (`rank0.log`, `rank1.log`). Add a request that shows the bug. Read the
  logs before you post them: they name your paths and hosts.
- **A security problem:** not an issue. [SECURITY.md](SECURITY.md) says how to report it privately.
- **Setup help:** the [Discord](https://discord.gg/D4FgAJnKd9) is fastest.

## Licence

StrixFold is Apache-2.0, as TensorFold is, and contributions are under the same licence. The one exception is the kernel
module in `tools/m5-usb4/`, which is GPL-2.0. Model weights keep their own licences.
