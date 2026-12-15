# StrixFold

> **`jmejiaperez` (promoted live, `0a80194b`):** integrates orenaksakal's December 2026 source changes with our
> Mellanox 100 GbE RoCEv2 zero-copy DMA-BUF path, Round 1 & 2 bit-exact FP32 HIP prefill optimizations,
> `/mnt/engram` USB NVMe Engram staging, and the overhauled `/dashboard` Telemetry Command Center — fully qualified
> through **1,000,000 tokens** (`100%` bit-exact FP32, `copied_bytes=0`). See
> [DMA prefill optimization results](tools/dsv41-hip/DMA-PREFILL-OPT-RESULTS.md) and
> [upstream integration notes](tools/dsv41-hip/UPSTREAM-INTEGRATION.md).

[![Discord](https://img.shields.io/badge/Discord-StrixFold-5865F2?logo=discord&logoColor=white)](https://discord.gg/D4FgAJnKd9)
[![X](https://img.shields.io/badge/X-@Shoestring__Dev-000000?logo=x&logoColor=white)](https://x.com/Shoestring_Dev)

TensorFold for AMD Strix Halo: DeepSeek-V4.1-Flash on two Strix Halo boxes, split across both over plain USB4
networking.

This is a fork of [TensorFold](https://github.com/ashhart/TensorFold) by way of
[Bertholomus AI's DeepSeek fork](https://github.com/bertholomus/TensorFold). It adds an AMD HIP backend, kernels
written for Strix Halo (gfx1151), and tensor parallel across two boxes over their USB4 ports. On two Ryzen AI Max+ 395
machines it runs DeepSeek-V4.1-Flash at about 94% of the speed of two NVIDIA DGX Sparks on this fork's six-prompt
suite (the original StrixFold main benchmark was 72%), with the same output quality.

![One chat: 68.0 tokens per second for this fork, 52.8 for StrixFold main, against 13.3 for the previous engine and about 73 for two DGX Sparks](docs/img/one-chat.svg)

![Prompt reading: 1,721 tokens per second for this fork, 1,543 for StrixFold main, against about 270 for the previous engine and 2,180 for two DGX Sparks](docs/img/prompt-reading.svg)

![Several chats at once: StrixFold main from 52.8 to 108 tokens per second, this fork from 68.0 to 139.1](docs/img/several-chats.svg)

## Results

| | One chat | Prompt reading | Eight chats at once |
|---|---:|---:|---:|
| DwarfStar, the previous two-box engine (18 Oct 2026) | 13.3 tok/s | ~270 tok/s | |
| This port, first run (19 Oct) | 20.6 tok/s | 829 tok/s | |
| StrixFold main, eight-category benchmark (20 Oct 2026) | **52.8 tok/s** | **1,543 tok/s** | **108 tok/s** |
| **This fork, served 2026-12-12** | **68.0 tok/s** | **1,721 tok/s** | **139.1 tok/s** |
| 2 × DGX Spark, same weights (reference) | ≈73 tok/s | 2,180 tok/s | |

- StrixFold main is 72.3% of two DGX Sparks on one chat and 70.8% on prompt reading; this fork is 93.2% and 78.9%.
- The StrixFold main row is the original eight-category benchmark. This fork's one-chat and prompt-reading columns are
  `hb.py` on a freshly started server (six fixed 400-token prompts; an 11,667-token prompt). The eight-chat column is
  the median of three warm runs of eight concurrent 400-token chats (the 2-8 curve in the figure moves 136-139 tok/s).
  The pair runs STREAMS=4; 32-row rounds are available but not selected. The one-chat aggregate is 68.0 (code 85.0 /
  prose 48.4 / JSON 83.2). The prompt sets differ, so compare rows within their own suite.

### Mellanox 100 GbE RoCEv2 DMA-BUF prefill results (`jmejiaperez` Round 3)

The USB4 figures above are upstream `orenaksakal/StrixFold` results. On a two-node Mellanox 100 GbE RoCEv2 DMA-BUF pair (`/mnt/engram` USB NVMe), **`jmejiaperez-clean` Round 3** enables fused atomic MoE by default on TP2 HIP (`TF_DS_PREFILL_MOE_ATOMIC=0` selects the 0-ULP bit-exact path). Pre-rebase Round 3 (12–13 Dec 2026) reached **1,920 tok/s** bit-exact (`88.1%` of two DGX Sparks) and **1,945 tok/s** atomic (`89.2%`) at 32K–65K, and **598.6 s** (`9m 59s`, `1,670 tok/s`) bit-exact / **595.8 s** (`9m 56s`, `1,679 tok/s`) atomic at 1,000,000 tokens. Post-rebase cold-gated TP2 verification on `47e71e27` (15 Dec 2026) confirmed 100% 0-ULP bit-exact SHA parity and matching speed (**1,940 tok/s** atomic / **1,915 tok/s** bit-exact at 32K, **1,894** / **1,868** at 250K, **1,798** at 500K, **1,660** at 1M; controlled cold 500K R0 A/B **1,777.6** vs untouched Dec 13 binary **1,780.6 tok/s**, −0.17%). Historical `19e0e7d → 7c845b7` baselines remain in [ORIGINAL-TO-CURRENT.md](tools/dsv41-hip/ORIGINAL-TO-CURRENT.md) and [LONG-CONTEXT-COMPARISON.md](tools/dsv41-hip/LONG-CONTEXT-COMPARISON.md).

![Prompt reading across context length from 4K to 1,000,000 tokens: jmejiaperez-clean (47e71e27) cold-gated TP2 parity sweep reaches 1,940 tok/s default atomic and 1,915 tok/s bit-exact at 32K, 1,894 / 1,868 at 250K, 1,798 / 1,762 at 500K (controlled A/B 1,777.6 vs Dec 13 binary 1,780.6), and 1,660 / 1,639 at 1M, matching Dec 13 Round 3 reference and ahead of StrixFold main (1,281–1,379 and 1,071) and original Mellanox 19e0e7d (1,489–1,571 and 995)](docs/img/prefill-scaling-main-vs-now.svg)

| Context | `StrixFold main` (USB4) | Original Mellanox `19e0e7d` | Round 2 (`0a80194b`) | **Round 3 (0-ULP bit-exact, `MOE_ATOMIC=0`)** | **Round 3 Default Atomic (TP2 HIP)** | Gain vs `StrixFold main` |
|---:|---:|---:|---:|---:|---:|---:|
| **`4K`** | `1,281 tok/s` | `1,489 tok/s` (`2.75 s`) | `1,764 tok/s` (`2.32 s`) | **`1,767 tok/s`** (`2.32 s`) | **`1,797 tok/s`** (`2.28 s`) | **`+37.9%`** *(atomic: `+40.3%`)* |
| **`32K`** | `1,377 tok/s` | `1,571 tok/s` (`20.9 s`) | `1,870 tok/s` (`17.5 s`) | **`1,920 tok/s`** (`17.1 s`) | **`1,940 tok/s`** (`16.9 s`) | **`+39.4%`** *(atomic: `+40.9%`)* |
| **`48K–65K`** | `1,379 tok/s` *(48K)* | `1,560 tok/s` *(65K)* | `1,872 tok/s` *(65K; 60K: `1,880`)* | **`1,919 tok/s`** (`34.1 s`) | **`1,945 tok/s`** (`33.7 s`) | **`+39.2%`** *(atomic: `+41.0%`)* |
| **`131K`** | — | `1,116 tok/s` *(128K)* | `1,853 tok/s` (`70.7 s`) | **`1,903 tok/s`** (`68.9 s`) | **`1,925 tok/s`** (`68.1 s`) | `+49.5 tok/s` vs R2 |
| **`250K`** | — | `1,113 tok/s` | `1,830 tok/s` (`136.6 s`) | **`1,861 tok/s`** (`134.4 s` / `2m 14s`) | **`1,887 tok/s`** (`132.5 s` / `2m 12s`) | `+30.7 tok/s` vs R2 *(atomic: `+57.5`)* |
| **`500K`** | — | `971 tok/s` (`524.5 s` / `8m 44s`) | `1,741 tok/s` (`287.2 s` / `4m 47s`) | **`1,792 tok/s`** (`279.0 s` / `4m 39s`) | **`1,807 tok/s`** (`276.7 s` / `4m 37s`) | **`+84.6%` (`-4m 05s` vs `19e`)** *(atomic: `+86.1%`)* |
| **`1,000,000`** | `1,071 tok/s` (`962 s` / `16m 02s`) | `995 tok/s` (`1,005 s` / `16m 45s`) | `1,643 tok/s` (`609 s` / `10m 09s`) | **`1,670 tok/s`** (**`599 s` / `9m 59s`**) | **`1,679 tok/s`** (**`596 s` / `9m 56s`**) | **`+56.0%` (`-6m 03s`)** *(atomic: `+56.7%`)* |

Full 10-point `1,024 → 1,000,000` Before vs Now TTFT & prefill data, bit-exact FP32 vocab SHA-256 receipts, and kernel ablation logs: [tools/dsv41-hip/DMA-PREFILL-OPT-RESULTS.md](tools/dsv41-hip/DMA-PREFILL-OPT-RESULTS.md) ([full 1K–1M chart](tools/dsv41-hip/dma-prefill-before-now-1k-1m.svg)).

- Writing speeds are with drafting on, the shipped default (`DRAFTS=1` in `serve.conf`). With it off, one chat writes
  about 32 tok/s. Drafting gives exactly the same text either way.
- Writing speed holds at long context: from an empty prompt to 48K tokens of context it drops about 4%
  ([Speed at long context](docs/RESULTS.md#speed-at-long-context)).
- Quality matches the Spark build: MMLU-Pro 84.8%, HumanEval+ 92%.
- Context windows from 16K up to 1M tokens.
- How each upstream USB4 number was measured, with the raw tables: [docs/RESULTS.md](docs/RESULTS.md).
- Numbers from other people's boxes: [docs/COMMUNITY-RESULTS.md](docs/COMMUNITY-RESULTS.md). Add yours.

### Latest live pair (2026-12-12)

On `main` (the measured `COPY_WIDTH=16` and `FILL_CUT_IN=4096` wins, the shared expert's side stream
`SHARED_OVERLAP=1`, the grouped short-prompt cut-in `CUTIN_GROUP_MAX=3`, the shared pass for two short prompts, and
auto fill rounds), 4 streams / 1M context, the same `hb.py` six-prompt suite gives:

- One chat, 400 tokens: **68.0 tok/s** aggregate (code 85.0 / prose 48.4 / JSON 83.2)
- Prompt reading, real text: **1,720.7 tok/s** at 8K, **1,814.7 tok/s** at 32K
- Grouped cut-in: four shorts behind a 36K cold read **4.50 s median / 4.58 s max**; one at a time 4.41 s each
  (17.6 s for the four)
- Eight chats: **133.6 tok/s** aggregate cold, **139.1** warm; four chats **137.4** warm, and the 2-8 curve holds
  136-139. `STREAMS=8` gave the same cold total as 4 streams and lost ~9% at four chats, so the pair runs 4.
  `ROUND_ROWS=32` adds ~5% on greedy bursts but not on sampled multi-turn sessions, so the pair keeps 16
- A cold read beside three answering chats leaves them **13.0 tok/s** (`FILL_ROUNDS_AUTO=1`, three rounds a stream),
  against 2.4 with one round a slice, and the read takes 57.8 s instead of 41.8
- Two short prompts (at most 8 tokens each) in one shared pass: a burst of eight deterministic 7-token prompts
  **0.524 s -> 0.419 s** (1.25x), the same text either way; the same text on `PROMPT_BATCH=0`

The 2026-12-10 table above is the published comparison; these are the current build's runs of the same suites. Raw
runs `20261212T191605Z` (hb.py, fresh server) and `20261212T191739Z` (1-8 chats, cut-ins), deploy on `main`.

### After the December merge (`fb1be5c`, 2026-12-14)

Same `hb.py` suite and server settings, on a freshly started pair (run `20261214T051156Z`), then the same suite again
on the same server:

| | One chat | Prompt reading 8K | Prompt reading 32K | Eight chats |
|---|---:|---:|---:|---:|
| First run (cold graph cache) | 68.6 tok/s | 1,710.5 tok/s | 1,809.6 tok/s | not run |
| Second run (same server, warm) | **158.6 tok/s** | 1,721.6 tok/s | 1,816.5 tok/s | not run |

Cold is within 1% of the 2026-12-12 row (68.0 / 1,721 / 1,814.7): the merge changes no steady-state path, which is
what the code review predicted. The warm run is 2.3x the cold one because the round graph cache is populated; that is
the engine's existing warm-up, not a gain of this merge (the old build's warm run was not taken). The one-chat cold
split is code 85.64 / prose 48.98 / JSON 83.55. Eight chats were not re-run on this build.

### December 2026: this tree, measured

These are protocol and host-memory numbers measured in this tree, not decode speed. The speed tables above are the
pair's own runs; the engine switches below keep the same bytes and have not been timed on the pair, so re-run it
before comparing throughput.

| Change | Before | After | Measured with |
|---|---|---|---|
| A replayed assistant turn's thinking sent as `reasoning` (vLLM, LiteLLM's `hosted_vllm`) | read as nothing: 26 prompt tokens | read as `reasoning_content`: 94 | `fake_serve`, the same history with and without the field |
| `--drop-reasoning-history` | — | 26 prompt tokens, the reply's own reasoning still streams | the same request, flag on |
| A stream silent before its first token | nothing for 126 s, which a proxy cuts | `: keepalive` at 25 s, on by default | `curl -N` with timestamps, a scripted 26 s wait |
| Six pictures, each preparing 4 MiB of scratch | 25.2 MB retained for the request | 6.9 MB peak, 0.6 MB retained | accounting allocator in `image_scratch_test.zig` |
| The rounds' graph cache | unbounded for the process's life | 128 stretches, the least recently replayed evicted | host test in `round.zig` |
| A multi-turn tool loop | — | 3/3 dry run | `tools/dsv41-hip/agentic_eval.py --dry-run` |

The 4 MiB per picture is the test's synthetic preparation; a full-size screenshot prepares more, so the pair's saving
is larger. The three tasks are a smoke test of the harness, not a model score. The raw tables and what changed in
this tree are in [docs/RESULTS.md](docs/RESULTS.md#december-2026-host-side-changes).

Setting up with an AI coding tool? Read [docs/AI-SETUP.md](docs/AI-SETUP.md) yourself first: it says what changes on your boxes and
has the lines to give the tool. **New (November 2026):** tested on made-up boxes and on our own pair of Bosgame M5s, not yet on a
fresh pair. Tell us where it gets stuck.

New boxes? [docs/GETTING-STARTED.md](docs/GETTING-STARTED.md) goes step by step from two AMD Ryzen AI Halo boxes
or two Bosgame M5s to a first answer and a benchmark. Owners also run it on Framework Desktops, Minisforum MS-S1 Maxes,
GMKtec EVO-X2s and Beelink GTR9 Pros: [docs/HARDWARE.md](docs/HARDWARE.md) lists each and what to watch for.

## Tested on

| | |
|---|---|
| Boxes | 2 × AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), 128 GB unified memory each |
| Link | two USB4 cables (thunderbolt_net), MTU 1500 on both |
| GPU stack | ROCm 10.0.0-4 (HIP 7.15, clang 23), Linux kernel 7.2.7 |
| Toolchain | Zig 0.17.0, Python 3.13 |
| Model | DeepSeek-V4.1-Flash-1017 as an EXL3 2.9 bpw pack (211 GB), plus its Engram shards (203 GB). Not included: download them yourself. |

No NVIDIA driver, CUDA or NCCL is used. Text is the default; image input runs on the GPU with `MODALITIES=text_image`
(the model's vision tower on the first box; setup and limits in
[tools/dsv41-hip/ADAPTER.md](tools/dsv41-hip/ADAPTER.md) 8.1). Images can also go through a small local vision model:
[docs/LOOK-AT-IMAGE.md](docs/LOOK-AT-IMAGE.md).

## What this fork adds

- An AMD HIP backend for the DeepSeek-V4.1 family. The branch this fork started from had no HIP code; TensorFold's main
  line has its own HIP backend, and the DeepSeek and two-box USB4 changes are being moved onto it as small pull requests
  ([#2065](https://github.com/ashhart/TensorFold/issues/2065), [#2066](https://github.com/ashhart/TensorFold/issues/2066)).
- Strix Halo kernels for the EXL3 weights, sparse attention, top-k and the routed experts.
- Tensor parallel across two boxes over plain USB4 networking, with prompt reading running while data moves between
  them, and the traffic split over both cables.
- Drafting that gives exactly the same text with drafts on or off, and switches itself off when six or more chats are
  running.
- The shared expert's gate/up/down overlapping the routed experts on a side stream on this pair
  (`TF_DS_SHARED_OVERLAP`; bit-exact, a small decode gain; off in `serve.conf`, on in the served config).
- Grouped short-prompt cut-in: a cold long read yields to up to `CUTIN_GROUP_MAX` waiting short prompts per slice
  (the lab's auto-group cap; 3 on this 4-lane pair: short TTFT median 3.05 s, max 5.45 s vs 6.39 / 9.90 s one at a
  time; the long read unchanged). Off by default (`CUTIN_GROUP_MAX=1`); 3 in the served config.
- Long context up to 1M tokens, and a fix for a crash between the two boxes on long prompts.
- Output checks (logits hashes and decode receipts) and the benchmark tools, so you can verify your own build.
- A replayed assistant turn's thinking is read where the template expects it (`reasoning` as well as
  `reasoning_content`), and `--drop-reasoning-history` hides it from the template for long agent runs.
- An SSE keepalive on by default at 25 s, so a long cold prompt behind a proxy is not cut as an idle stream.
- A bounded round-graph cache (`TF_DS_GRAPH_CAP`) and a rank-cache read-ahead (`TF_DS_LOAD_PREFETCH`), both keeping
  the same bytes and output.
- A multi-turn tool-use harness with three real repo-fix tasks and a dry run against the local fake server:
  [tools/dsv41-hip/AGENTIC.md](tools/dsv41-hip/AGENTIC.md).

The full list, file by file, is in [CHANGES.md](CHANGES.md).

## Build and run

The commands this port runs, in order (build, prepare the inputs, serve, check, benchmark), are in
[tools/dsv41-hip/BUILD_AND_RUN.md](tools/dsv41-hip/BUILD_AND_RUN.md). From new boxes, start with
[docs/GETTING-STARTED.md](docs/GETTING-STARTED.md): it puts the setup guides and these commands in order.

On a Bosgame M5 (same chip, ships with Windows), first follow [docs/BOSGAME-M5.md](docs/BOSGAME-M5.md): BIOS, Debian
13, the 7.2.7 kernel with Secure Boot on, ROCm 10.0, and the fans for long loads.

Driving it from an agent harness (tool calls, and keeping agents out of repeat loops):
[docs/AGENTS.md](docs/AGENTS.md).

Images: natively with `MODALITIES=text_image` (tools/dsv41-hip/ADAPTER.md 8.1), or for a text-only server through a
small local vision model that describes them and answers follow-up questions:
[docs/LOOK-AT-IMAGE.md](docs/LOOK-AT-IMAGE.md).

## Tuning the two boxes

What made the link between the boxes fast and steady (MTU, which traffic goes on which cable, TCP retransmit floors,
power settings) is in [docs/TUNING.md](docs/TUNING.md). Most of it applies to any two-box Strix Halo setup.

## Known limits

- Our numbers come from this exact setup. Other Strix Halo boxes, ROCm versions and cables may behave differently;
  what owners have found so far is in [docs/HARDWARE.md](docs/HARDWARE.md).
- Images are off unless `MODALITIES=text_image` is set. A request then takes at most 32 images (`MAX_IMAGES`),
  134,217,728 decoded pixels and 4,096 image tokens in all (`MAX_IMAGE_TOKENS` raises the last, up to 65,536); past
  any of them it is refused with a 400.
- Provided as-is. Issues are welcome; support is best effort.

## Community

Setup help, benchmarks, model recipes and two-box tuning are on the [StrixFold Discord](https://discord.gg/D4FgAJnKd9).
Bug reports are welcome there or as GitHub issues. Measured StrixFold on your own boxes? Send the numbers with the
**Results from your hardware** issue form and they go on [docs/COMMUNITY-RESULTS.md](docs/COMMUNITY-RESULTS.md).
News and releases are also posted on X as [@Shoestring_Dev](https://x.com/Shoestring_Dev).

## Credits and licence

Apache-2.0, as upstream. TensorFold is by Ash Hart and the TensorFold contributors. The DeepSeek-V4.1 family this
builds on is by Bertholomus AI (Albert Lee). The EXL3 weight format follows ExLlamaV3 (MIT), credited in the kernel
files. Upstream's LICENSE and notices are unchanged; this fork's changes are listed in [CHANGES.md](CHANGES.md) and
the NOTICE file. Upstream's own README is kept at [docs/UPSTREAM-README.md](docs/UPSTREAM-README.md).
