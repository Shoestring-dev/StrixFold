# StrixFold

[![Discord](https://img.shields.io/badge/Discord-StrixFold-5865F2?logo=discord&logoColor=white)](https://discord.gg/D4FgAJnKd9)
[![X](https://img.shields.io/badge/X-@Shoestring__Dev-000000?logo=x&logoColor=white)](https://x.com/Shoestring_Dev)

TensorFold for AMD Strix Halo: DeepSeek-V4.1-Flash on two Strix Halo boxes, split across both over plain USB4
networking or RDMA.

This is a fork of [TensorFold](https://github.com/ashhart/TensorFold) by way of
[Bertholomus AI's DeepSeek fork](https://github.com/bertholomus/TensorFold). It adds an AMD HIP backend, kernels
written for Strix Halo (gfx1151), and tensor parallel across two boxes over their USB4 ports. On two Ryzen AI Max+ 395
machines it runs DeepSeek-V4.1-Flash at about 81% of the speed of two NVIDIA DGX Sparks in one chat, with the same output
quality.

![One chat: 59.5 tokens per second on 18 December, against 52.8 on 20 October, 13.3 for the previous engine and about 73 for two DGX Sparks](docs/img/one-chat.svg)

![Prompt reading: 1,424 tokens per second on 18 December on two Bosgame M5s, against 1,543 on 20 October on two Ryzen AI Halo boxes, about 270 for the previous engine and 2,180 for two DGX Sparks](docs/img/prompt-reading.svg)

![Several chats at once: 59.5 tokens per second for one chat and 104 for eight on 18 December, against 52.8 to 108 on 20 October](docs/img/several-chats.svg)

## Since October

This page first went up on 28 October: one pair of AMD Ryzen AI Halo boxes, DeepSeek's 1017 release, text only, one
contributor. Since then:

- **Faster writing:** one chat 52.8 → 59.5 tok/s, now 81% of two DGX Sparks (72% then), measured the same way on our
  pair of Bosgame M5s ([December run](docs/RESULTS.md#december-on-two-bosgame-m5s)), and about the same on 1214.
- **DeepSeek's December release, 1214,** runs beside 1017, from either published EXL3 pack:
  [docs/DEEPSEEK-1214.md](docs/DEEPSEEK-1214.md).
- **RDMA between the boxes,** through network cards such as ConnectX, or over the USB4 cables themselves:
  [docs/TUNING.md](docs/TUNING.md).
- **Images,** read on the GPU with `MODALITIES=text_image`, or through a small local vision model:
  [docs/LOOK-AT-IMAGE.md](docs/LOOK-AT-IMAGE.md).
- **Kept prompt states on disk** (`PROMPT_DISK_GIB`), so a long conversation resumes after a restart without being
  read again, and, opt-in, inside replies (`REPLY_STATES=1`), so a chat's next turn starts sooner.
- **For agent harnesses,** a guard that ends thinking loops, and a guide to tool calls and repeat loops:
  [docs/AGENTS.md](docs/AGENTS.md).
- **Seven kinds of Strix Halo box,** on Debian, Ubuntu, Fedora and Void Linux: [docs/HARDWARE.md](docs/HARDWARE.md).
- **Setup help:** a step-by-step guide from new boxes to a first answer
  ([docs/GETTING-STARTED.md](docs/GETTING-STARTED.md)), a checker for your downloads (`tools/strixfold/doctor.py`),
  and a guide for setting up with an AI coding tool ([docs/AI-SETUP.md](docs/AI-SETUP.md)).
- **87 merged pull requests from 10 contributors,** and results from eight owners' pairs in
  [docs/COMMUNITY-RESULTS.md](docs/COMMUNITY-RESULTS.md).

Engine pull requests merge after a two-box run shows that the default settings still give main's logits and replies,
on both releases. On owners' pairs, one chat writes 63-74 tok/s on the benchmark's code case and 40-42 on prose.

## Results

| | One chat | Prompt reading | Eight chats at once |
|---|---:|---:|---:|
| DwarfStar, the previous two-box engine (18 Oct 2026) | 13.3 tok/s | ~270 tok/s | |
| This port, first run (19 Oct) | 20.6 tok/s | 829 tok/s | |
| This port, two-cable build (20 Oct) | 52.8 tok/s | 1,543 tok/s | 108 tok/s |
| This port now (18 Dec, two Bosgame M5s) | **59.5 tok/s** | 1,424 tok/s | 104 tok/s |
| This port now, 1214 (Dec, owners' pairs, approximate) | **≈60 tok/s** | **≈1,400 tok/s** | **≈100 tok/s** |
| 2 × DGX Spark, same weights (reference) | ≈73 tok/s | 2,180 tok/s | |

- One chat is 81.4% of two DGX Sparks (72.3% on 20 October). Prompt reading is 65.3% on our M5 pair, against 70.8% on
  October's Halo pair; the two pairs differ in power mode and links ([December run](docs/RESULTS.md#december-on-two-bosgame-m5s)).
- The 1214 row is approximate, from owners' 1214 runs below and our 18 December run: 1214 writes at 1017's speed,
  and reads prompts up to about 10% slower with LibertAI's pack.
- Writing speeds are with drafting on, the shipped default (`DRAFTS=1` in `serve.conf`). With it off, one chat writes
  about 32 tok/s. Drafting gives exactly the same text either way.
- Writing speed holds at long context: from an empty prompt to 48K tokens of context it drops about 4%
  ([Speed at long context](docs/RESULTS.md#speed-at-long-context)).
- Quality matches the Spark build: MMLU-Pro 84.8%, HumanEval+ 92%.
- Context windows from 16K up to 1M tokens.
- How each number was measured, with the raw tables: [docs/RESULTS.md](docs/RESULTS.md).
- Numbers from other people's boxes: [docs/COMMUNITY-RESULTS.md](docs/COMMUNITY-RESULTS.md). Add yours.

**DeepSeek-V4.1-Flash-1214 on owners' pairs** (drafts on):

| Who | Boxes and link | One chat | Prompt reading, cold | Several chats |
|---|---|---:|---:|---:|
| twotwenty (18 Dec, Discord) | 2 × Framework Desktop, TCP over two USB4 cables | code 77.1, prose 38.2 tok/s | 1,524 tok/s at 64K, 1,374 at 127K | |
| wilkilla ([DEEPSEEK-1214.md](docs/DEEPSEEK-1214.md#results)) | 2 × Minisforum MS-S1 Max, two USB4 cables | code 71.0, chat 52.5 tok/s | 1,248–1,350 tok/s at 54K–278K | 73.1 tok/s, 4 at once |

Setting up with an AI coding tool? Read [docs/AI-SETUP.md](docs/AI-SETUP.md) yourself first: it says what changes on your boxes and
has the lines to give the tool. It has been tested on made-up boxes and on our own pair of Bosgame M5s, not yet on a fresh
pair. Tell us where it gets stuck.

New boxes? [docs/GETTING-STARTED.md](docs/GETTING-STARTED.md) goes step by step from two AMD Ryzen AI Halo boxes
or two Bosgame M5s to a first answer and a benchmark. Owners also run it on Framework Desktops, Minisforum MS-S1 Maxes,
GMKtec EVO-X2s, Beelink GTR9 Pros, and Acemagic F9As paired with Bosgame M5s: [docs/HARDWARE.md](docs/HARDWARE.md) lists each and what to watch for.

StrixFold is built for systemd distributions. If you would rather not run systemd, it also works on Void Linux with
runit: [docs/VOID-RUNIT.md](docs/VOID-RUNIT.md) is the container route. That route is not maintained upstream, so treat
it as a worked example rather than a supported platform.

## Tested on

| | |
|---|---|
| Boxes | 2 × AMD Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), 128 GB unified memory each: AMD Ryzen AI Halo boxes for the October numbers, two Bosgame M5s in their stock power mode for December's |
| Link | two USB4 cables (thunderbolt_net), MTU 1500 on both; the M5s at 20 Gb/s per lane, without their optional host-to-host setting |
| GPU stack | ROCm 10.0.0-4 (HIP 7.15, clang 23), Linux kernel 7.2.7 |
| Toolchain | Zig 0.17.0, Python 3.13 |
| Model | DeepSeek-V4.1-Flash-1017 as an EXL3 2.9 bpw pack (211 GB), plus its Engram shards (203 GB). Not included: download them yourself. 1214 runs too: [docs/DEEPSEEK-1214.md](docs/DEEPSEEK-1214.md). |

No NVIDIA driver, CUDA or NCCL is used. Text is the default; image input runs on the GPU with `MODALITIES=text_image`
(the model's vision tower on the first box; setup and limits in
[tools/dsv41-hip/ADAPTER.md](tools/dsv41-hip/ADAPTER.md) 8.1). Images can also go through a small local vision model:
[docs/LOOK-AT-IMAGE.md](docs/LOOK-AT-IMAGE.md).

## What this fork adds

- An AMD HIP backend for the DeepSeek-V4.1 family. The branch this fork started from had no HIP code; TensorFold's main
  line has its own HIP backend, and the DeepSeek and two-box USB4 changes are being moved onto it as small pull requests
  ([#2065](https://github.com/ashhart/TensorFold/issues/2065), [#2066](https://github.com/ashhart/TensorFold/issues/2066));
  five are merged so far.
- Strix Halo kernels for the EXL3 weights, sparse attention, top-k and the routed experts.
- Tensor parallel across two boxes over plain USB4 networking, with prompt reading running while data moves between
  them, and the traffic split over both cables. RDMA too, over the USB4 cables or through network cards.
- Drafting that gives exactly the same text with drafts on or off, and switches itself off when six or more chats are
  running.
- Long context up to 1M tokens, and a fix for a crash between the two boxes on long prompts.
- Kept prompt states, in memory and on disk, so a returning conversation skips re-reading what it already sent.
- Both DeepSeek-V4.1-Flash releases (1017 and 1214) and image input.
- Output checks (logits hashes and decode receipts) and the benchmark tools, so you can verify your own build.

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
