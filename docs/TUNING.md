# Tuning the two boxes

What we changed on two Ryzen AI Max+ 395 boxes linked by two USB4 cables, and what each change measured. This page covers
the settings we have measured. [serve.conf](../tools/dsv41-hip/serve.conf) explains every setting beside its key.

## The link

- **Two cables, two jobs.** `thunderbolt0` carries the engine's control and per-token traffic, and `thunderbolt1` the
  bulk copies and the stripe. With bulk copies on the per-token cable, a reply's p95 step time rose to 41–165 ms, with
  one at 2.4 s.
- **MTU 1500, not the 65520 maximum.** On thunderbolt_net the big MTU lost packets under bulk load:

  | MTU | One-way bulk | Packets missed |
  |---:|---:|---:|
  | 65520 | 28.0 Gb/s | 4.7% |
  | 9000 | 30.9 Gb/s | 0.22% |
  | 1500 | 31.0 Gb/s | 0.04% |

  At MTU 1500 a striped 2,048-row prompt chunk went from 942 ms to 512 ms, and DwarfStar's prompt reading rose 13%
  (from 264 and 255 tok/s to 292 and 296 at 8,159 tokens). Set it on both boxes' network profiles so it survives a
  reboot.
- **A fast link can still lose packets.** With AMD's host-to-host setting on, a pair of Minisforum MS-S1 MAXes (Linux
  7.2.7, MTU 1500) lost 582–975 of every million packets with both cables busy both ways. `thunderbolt_net` uses rings of
  256 frames. With 1,024 these counts stayed at 0 in seven 6-second runs (one of them limited to 22 Gb/s), and a cable
  carried 22.7 Gb/s each way on average instead of 18.3. With the small ring at 16 Gb/s a cable nothing was
  lost either, so a slower link has no use for this. To see whether you lose packets, compare the counts before and
  after some traffic, on both boxes:

  ```bash
  grep . /sys/class/net/thunderbolt*/statistics/rx_{missed,length}_errors
  ```

  The size is fixed in the driver. [tbnet-ring](https://github.com/dturini12/tbnet-ring) has the one-line patch
  and scripts to build, install and undo it. It is optional and tested only on that pair, and you build it again after
  every kernel update. What it does to StrixFold's own speed isn't measured.
- **Split the traffic over both cables.** A second proxy thread and a 16 KiB stripe (`COLL_PROXY_STRIPE_KIB=16`) gave
  one chat +6.6% and four chats +8.9%, with identical output.
- **Both directions share the bandwidth.** Expect about 44.5 Gb/s in total, both directions together, not twice the
  one-way number.
- **One cable costs more than its bandwidth.** On a pair of Bosgame M5s, one cable (`TP_STRIPE` empty,
  `COLL_PROXY_STRIPE_KIB=0`) lost 6–7% decode and 14–16% prompt reading against two. Each cable gets its own proxy thread,
  and one thread moves about 1.6 GB/s.
- **Link speed barely matters.** Raising the M5 pair's links from 19 to 51 Gb/s (Gen 2 to Gen 3 plus AMD's host-to-host
  setting) gave +1–2% decode and +6% prompt reading. Decode is limited by latency on small exchanges, not bandwidth.
  Details: [BOSGAME-M5.md](BOSGAME-M5.md#the-usb4-links).
- **RDMA over USB4 hasn't beaten TCP.** On a pair of Minisforum MS-S1 MAXes, HIM0413 ran the whole pair over USB4 RDMA
  (`thunderbolt_ibverbs`, neuhaus/donnerkeule) in eight configurations
  ([#83](https://github.com/Shoestring-dev/StrixFold/issues/83)). TCP with the two-cable stripe stayed ahead on decode
  (code 63.8 against 57.3–58.1 tok/s); AMD's host-to-host setting brought RDMA's prompt reading level with TCP (1,420
  against 1,418 tok/s) but not its decode. RDMA over a network card is another matter: see
  [COMMUNITY-RESULTS.md](COMMUNITY-RESULTS.md).
- **A decode round sends 8 bytes a greedy row and at most 528 bytes a sampled row, not the head's logits.** By
  default (`HEAD_ARGMAX` empty or 1) each rank works from its own vocabulary half. A greedy row's half argmax is
  all-gathered as one (value, id) pair (8 bytes) and the ranks merge it with the same comparison `argmaxRows` makes
  over `[rank 0 half | rank 1 half]` (larger value, lower id on a tie, a NaN never larger, 0 when the row's first
  value is NaN). A sampled row with `top_k > 0` sends each half's top `top_k + 8` candidates (at most 64), a fixed
  528-byte row (a NaN flag, 64 (value, local id) pairs, padding); the host merges the two lists with the sampler's
  `before` order (larger value, lower global id) and feeds `sampleRow` exactly the candidates it would have taken from
  the full row. A round that mixes greedy and sampled streams sends the widest row's candidate count for every row;
  a greedy row uses its first candidate (the same token the 8-byte path gives). The head GEMM and every logit are
  unchanged: where the round used to all-gather R × 64,640 fp32 (258 KiB a rank at one row, 1.5 MiB at six, 4.1 MiB
  at sixteen), it now sends R × 8 bytes for greedy rows or R × 528 bytes for sampled rows.

  The full gather stays for: `temperature <= 0` rows with no sampled row in the round (the 8-byte argmax path),
  `top_k == 0` (the nucleus path, which `sampleRow` refuses), `top_k + 8 > 64` (the sampler's `TooManyCandidates`),
  grammar/constrained rows, probes (the layer harness), `LOGITS_SHA`/`ROUND_LOGITS_SHA`, and `TRACE_ROUNDS >= 2`.
  Today's sampler lets a NaN among a row's first `top_k + 8` values contaminate its candidate list; when rank 0's half
  holds such a NaN the round runs the full gather instead, so even that behavior is unchanged. `HEAD_ARGMAX=0` is the
  old full path. `HEAD_ARGMAX=check` runs both paths on every row and fails the round, with a log line naming the row
  and the differing token or candidate, if the halves' merge (greedy) or the candidate draw and set (sampled) differs
  from the full logits — the way to prove the paths exact on speed runs, since the SHA gates themselves force the full
  gather. It changes the handshake's plan text (`head_argmax=0|check`), so the two ranks must agree and sf-disk keeps
  the paths' caches apart. `tools/dsv41-hip/bench_sample.py` sends fixed-seed sampled requests (temperature 0.6,
  top_k 40) and can compare a server's replies byte for byte with a full-path or check-mode server while reporting
  tok/s.

## Faster decode rounds, same output

Settings that make a decode round shorter and leave its bits as they are. Each has its own key, off by default. The times
are from a pair of Minisforum MS-S1 MAXes with the 1214 pack.

- **`INDEX_TILE_SELECT=1` picks the index's tiles without a full sort.** At long contexts an index layer first picks the
  512 best of its 64-key tiles, then the 512 best keys inside them. With 2,048 or 4,096 tiles that first step sorts all of
  them; with 8,192 it already takes a top-k. The key makes decode rounds take the top-k at 2,048 and 4,096 too. Prompt reading
  keeps the sort.

  Which layers that is follows from the round's bucket: the deepest stream's length rounded up to a power of two, at most
  `CONTEXT`. A layer has one tile per 64 bucket positions divided by its compression ratio (1 in layer 20, 2 in layers 2,
  8 and 14). So a 128K bucket changes layer 20, 256K layers 2, 8, 14 and 20, and 512K layers 2, 8 and 14. These ranges are
  worked out from the code, not timed one by one. The count, rounded up, must be exactly 2,048 or 4,096: where `CONTEXT`
  cuts a bucket to another count, the layer runs as before.

  Measured on one box in a timing run that swept the caches before each launch: 57–59 µs less a selection at 4,096
  tiles, 18–20 µs at 2,048. The GPU test's own times (`tf-dsv41-hip-glue-test --only index_tiles`) are of warm replays,
  where it saves less. No tok/s was measured for it alone.

  `INDEX_TILE_SELECT=check` runs both ways in the rounds and layers the key changes, and a tile or an id that differs ends
  the pair. It is slower, so never use it in a speed run. As with every key here, `serve.conf` must be the same file on
  both boxes.

- **`EXPERTS_SPLIT_ROWS=L,D` splits the experts' launch again in wide rounds.** A decode round runs an expert layer's
  gate, up and down products in one persistent launch (`EXPERTS_FUSED`). With few rows that is faster than two launches;
  with many rows it isn't, in layers whose experts all have 3 bits or more. From L rows a round those layers go back to
  two launches. From D rows a pass the drafter's stages do too, in passes of fewer than 64 rows; wider ones take the
  prompt kernels either way. Each is 0 (never) to 63.

  Measured on one box, `12,0` takes 11.2 µs less a layer at 12 rows and 12.3 µs less at 16. Rounds that wide come mostly
  with several chats. No tok/s was measured for it alone. D has no measured value yet: leave it at 0. The key is
  refused with `EXPERTS_FUSED=0`, which splits at every width, and without `WORLD=2`.

## Decode kernels

- **`DENSE_FUSE=1` runs attention's two output projections in one launch** (off by default, both boxes, the same bits).
  The second projection's workgroups wait only for the columns they read, not for the whole first launch. It covers
  rounds and drafter passes of up to 16 rows, in layers of 4, 5 or 6 bits whose shapes fit; any other layer keeps two
  launches, and a line at start counts both kinds. On an MS-S1 MAX with the 1214 pack a layer took 1.3–5.8 µs less
  beside the weight prefetch, which projects to about +0.35% decode. The kit must have the kernel, so rebuild it first.
  `DENSE_FUSE=check` runs each round of up to 16 rows both ways in the layers that fit and stops the pair at the first
  differing bit. The drafter keeps two launches in that mode. It is slow, so never use it in a speed run.

- **Decode attention and MoE gathers fold into `hcPre2` by default.** With `COLL_FOLD_HCPRE2` empty or `1`, each
  device-proxy slot gather reads the peer partial directly from the RX slot inside `coll.collect_hc_mix_part`
  (`HC_INLINE=1` and drafter stages) or `coll.collect_hc_post` (`HC_INLINE=0`), skipping the standalone `coll.collect`
  launch and peer buffer round-trip while keeping rank-0 + rank-1 summation and `hcPre2` outputs bit-exact.
  `COLL_FOLD_HCPRE2=0` disables this fold (`coll_fold_hcpre2=0` in the handshake plan text, so both ranks must agree
  and setting `0` starts a new disk prompt cache); clock marks (`TF_DS_CLOCK_MARKS=1`) also turn the fold off.

## Decode rounds on an NVIDIA card

`CARD=1` moves the part of a decode round that isn't routed experts to one NVIDIA card in or beside node0: attention, the
index, the mixes, the router, the shared expert and the head. The routed experts stay on both iGPUs, and so do prompts and
the drafter. It is off by default. Tested with one card, an RTX 3080 10 GB on PCIe 4.0 x4.
[EGPU-CARD.md](EGPU-CARD.md) has the setup, step by step.

Before you turn it on:

- **Replies are worded differently.** The card rounds differently from the iGPUs, so a greedy reply isn't the one `CARD=0`
  gives. Prompt states on disk are kept apart for the two.
- **There is no fallback.** If the card or its driver fails, the pair ends, and it doesn't start without the card. Set
  `CARD=0`, and `CARD_PREFILL=0` if you had turned it on, on both boxes and restart: `CARD=0` alone is refused then.
- **A broken logit ends the pair.** One NaN or infinite logit in any row of a round does, even in the row of a draft that
  would be refused. With `CARD=0` a NaN among a sampled row's candidates only sends that round the slower way.
- **It doesn't free the iGPU round's memory.** The iGPUs' own round buffers, about 256 MiB a box, stay allocated.

What it needs:

- on node0, an NVIDIA card of compute capability 8.6 to 8.9 (RTX 30 and 40 series): the start refuses any other;
- both boxes on the same build and kit: your usual build command with `-Dcard-nvcc=/path/to/nvcc` added, for example
  `tools/dsv41-hip/zig_build.sh native-hip -Dhip-triton-kit=$HOME/tfp/tri/kit/gfx1151 -Dcard-nvcc=/path/to/nvcc`;
- on node0, NVIDIA's kernel modules, `libcuda.so.1` (`CARD_LIB`) and read and write access to `/dev/nvidia0`,
  `/dev/nvidiactl` and `/dev/nvidia-uvm`;
- the card's weight file (`CARD_WEIGHTS`), which `tf-dsv41-card-cache` makes from this bundle's two rank caches;
- an unlimited memlock limit for both ranks: each registers memory that both GPUs or the link's threads use;
- four free TCP ports from `CARD_PORT` on, and `REPLAY_FLOOR=1`, the default.

A container needs the three device files and the memlock limit passed in, which the scripts in `packaging/` don't do yet.

Four threads a box carry the rounds' data over both cables and spin while a round runs. `CARD_SEND_CPU`, `CARD_RECV_CPU` and
the two `...2` keys pin them, and the engine uses `CARD_ENGINE_CPUS` in place of `ENGINE_CPUS` so it stays off their cores.

`CARD=1` is refused with `EDIT`, `WINDOW_LOGITS`, and `check` in `HEAD_ARGMAX`, `INDEX_TILE_SELECT`,
`ROUND_INDEX_ROWS` or `DENSE_FUSE`: those read or change what only a round on the iGPUs has.

### Long prompts on the card

`CARD_PREFILL=1` also moves the first 20 of the 40 layers of a prompt's chunks to the card, again without the routed experts.
It needs `CARD=1` and is off by default. The other 20 layers, and every chunk that isn't 1,024 to 2,048 rows of plain text,
stay on the iGPUs.

- **Prompt states differ from the iGPUs' own**, so replies do too, and states on disk are kept apart from those with `0`.
- **It takes memory:** 173 MiB more of locked host memory on node0, 89 MiB on node1, and 521 MiB on the card
  (logged at start by the build this was tested with, with `CONTEXT` 1M, `POOL` 2M and `STREAMS=4`).
- **The Engram tables must be on a drive that keeps up.** A chunk needs up to 200 MB of rows a layer within
  `COLL_GPU_WAIT_S`, about 20 MB/s at 10 s. A slower read ends the pair.
- It takes `PREFILL_CHUNK_ROWS` empty or 2048, and is refused with `PREFILL_INDEX_ROWS=check`.

## TCP retransmits

The engine's small per-token messages need a short retransmit floor, so a lost packet doesn't stall a reply. With the
same short floor (the kernel's `TCP_RTO_MIN_US` socket option at 8000) on a socket carrying 42 MB prompt exchanges,
three of five 8K prompt reads stalled: the receiver ended 3–7 MB short and hit its deadline. The fix is a short floor for
the small messages (`COLL_RTO_MIN_US=8000`) and a 200 ms floor during bulk phases.

## When a pair exits with `Timeout`

Two deadlines end a pair with the same `Timeout`, so the error alone doesn't say which one fired:

- `COLL_PROGRESS_MS` (2 s): an exchange whose bytes stopped moving.
- `COLL_GPU_WAIT_S` (10 s): a GPU wait inside a collective, such as the device waiting for a free slot or for the
  peer's block.

The rank log says which. Every wait or exchange longer than `COLL_GPU_WARN_S` (2 s by default) logs one line as it
ends, with the rank, the site, the bytes and how it ended. With no such line before the exit, it was the progress
deadline.

One report ([#98](https://github.com/Shoestring-dev/StrixFold/issues/98)) traced a `Timeout` deep into a 125K-token
prompt to a badly seated cable: one cable ran about 5% behind the other, and both warnings named it. Reseating both
ends fixed it, and 20 trials of 199K-token prompts then passed. In the same test, MTU 9000 cost 4–6 times as many
missed frames as 1500 but didn't end a pair on its own. `first_light.sh` now warns at start-up when a USB4 interface's
MTU isn't 1500.

## Power

The boxes serve at the default balanced power setting. The CPU's performance setting is faster: DwarfStar went from
13.3 to 14.7 tok/s. It costs more power, so it is off by default here.

- **Cool a Bosgame M5 before you give it more power.** Its stock fan curve lets the GPU sit at 84–88 °C at 85 W. With
  the fans driven harder (the EC's duty override), the same load gave 4% more output at 64–70 °C. Its performance mode
  with the stock fans was 9% slower, at 95–100 °C; with the faster fans a GPU still held 95 °C for 30 s within 91 s.
  Details: [BOSGAME-M5.md](BOSGAME-M5.md#cooling).

## Several chats

With drafting on, identical prompts decode in lockstep, and leftover drafts break that. Turning drafting off from six
chats at once (`DRAFT_BYPASS_AT=6`) raised eight chats from 97.8 to 108 tok/s, with the output unchanged.

A long new prompt beside chats that are answering is read in slices (`FILL_SLICE_MS`, 1,000 by default), with a round
for the others between slices. Beside three answering chats, a 100K prompt left them waiting at most 2 s at a time,
against 71 s when read whole, and itself took 76 s instead of 72. A shorter slice gives the others more rounds, down to
one chunk a slice (where 500 and 1,000 already are); 2,000 reads a little faster and makes them wait up to 3 s. 0 reads
every prompt whole.

`FILL_ROUNDS` sets how many of those rounds run between two slices; 1, the default, is a round a slice. A round is tens
of milliseconds beside a slice's 1,000, so at 1 the others move a little during a read and at 8 they keep most of their
speed, at the cost of the read's first token coming later by about that many rounds a slice (the read itself ends up
slightly slower too, since the pair does more work beside it). The prompt still reads its next slice after at most that
many rounds, so a long read always ends.

A request that arrives while such a prompt is being read waits for the whole read, minutes for a very long one.
`FILL_CUT_IN=4096` lets a waiting request with at most that many tokens to read, without images, go first: between two
slices its prompt is read whole and it starts answering, then the long read goes on. The tokens to read are the prompt
past the longest state the prompt cache resumes for it, so an agent's next turn on a long kept history counts only its
new tail; a turn whose state went stale, or is lost when its pass is placed, waits for the long read instead. One
request cuts in per round between two slices (one per slice while `FILL_ROUNDS` is 1), so the long read never stops, and
it needs a free stream slot and room in the pool like any request. The others wait for the short prompt's read on top of
the slice, so keep the size small. With it set, a long prompt is read in slices even when nothing else is answering, so
that a request can cut in. It is off by default and needs `FILL_SLICE_MS` above 0.

## The drafter pass

Before most decode rounds the drafter runs one pass that drafts up to five tokens a chat. These settings make the pass
cheaper. Each is off by default, and the replies stay the same.

- **`DRAFT_CONF=1` computes the drafts' confidences in one kernel.** The confidence of a draft decides whether a round
  verifies it. By default it is an hipBLAS product, with copies and conversions of the rows before it. The kernel adds up
  the 5,376 products in the order the hipBLAS of ROCm 10.0 does. In the GPU test on two MS-S1 MAXes with that ROCm, one
  chat's five confidences took 32–34 µs against 215–223 µs for hipBLAS and its copies, and every byte was equal on both
  boxes for tokens inside the vocabulary. (A token outside it gets no confidence, so it isn't verified.) That saves under
  0.2 ms a drafter pass; we have no tok/s figure for it alone. Another ROCm's hipBLAS may add up in another order (10.1's
  was reported to), so after a ROCm change run once with `check`: it computes both on every pass and ends the pair at the
  first differing byte. The kernel is then still the same sum as on 10.0, only no longer hipBLAS's, and
  `run_gpu_tests.sh` passes with a note that says so. `check` is slow and not for serving. Without the kernel in the kit,
  1 keeps hipBLAS (a line in the log says so) and `check` is refused.
- **`DRAFT_HEAD_ROWS=1` runs the drafter's head only on the rows it reads.** The pass runs its output head, 248 MB of
  weights on each box, on five rows a chat, and reads as many of them as the longest draft asked for. The head reads its
  weights once for up to 16 rows, so with four chats the pass reads them twice for 20 rows and, when nobody asks for five
  drafts, once for the 16 or fewer it needs. We project 1.2–1.4 ms saved on each such pass, from the head's times by row
  count on two MS-S1 MAXes; we have not timed the switch on against off. With one chat it saves nothing.
  From 13 chats a pass keeps all its rows, because the head adds up 64 rows or more in another way, with other bits.
  `check` runs both heads on such a pass and ends the pair at the first difference. A pass that some chat asked for all
  five drafts trims nothing, so it compares nothing. `check` is slow and takes at most 8 `STREAMS`.

## Drafted rounds

The settings here change which tokens a round verifies, never what it writes: the model still draws every token itself, so
a reply's tokens and its finish reason stay the same. The speed moves, and so can the counts of drafts and rounds that a
reply reports. Only rank 0 acts on them, but the two boxes compare their `serve.conf` when they start, so change it on
both. The measurements are from two Minisforum MS-S1 MAXes with a DeepSeek-V4.1-Flash-1214 pack.

- `COPY_MATCH` sets when a round copies. When the newest tokens match earlier text in the context, the round verifies
  the tokens that followed there instead of the drafter's. By default 8 matching tokens are enough. A longer match opens
  fewer copies, and those land more often; `off` turns copying off and leaves every round to the drafter.
  `COPY_MATCH=16` gave +3.67% on 12 turns with much copied text, one chat at a time. For ordinary traffic that works out
  to +1.49%, derived from the same runs and not timed. Several chats at once were not measured.
- `COPY_TAIL=5` copies behind the drafter instead of in its place. When a round's five drafts go on with an earlier text
  (8 matching tokens or more, the five included), up to five tokens that followed there join the same round. One chat's
  rounds then have up to 6 + `COPY_TAIL` rows instead of 6, so 11 with `COPY_TAIL=5`. While it is above 0, no round
  copies in the way `COPY_MATCH` sets; at 0, `COPY_MATCH` works as set. A token joins only where its modelled chance of
  landing is 0.7 or more, from a table counted on our own coding sessions, so other work may gain less. With several
  chats those rows then compete with the other chats' drafts at a price no higher than the fifth draft's own chance, so
  a row below 0.7 can still be verified. Against `COPY_MATCH=16` it gave +3.40% on turns with much copied text, one chat
  at a time; for ordinary traffic that works out to +1.2% to +1.8%, derived and not timed. The first round of each new
  size after a start is slower, so warm the pair up before you time it. A reply's `speculative.proposer` counts the
  tails: `tail_found`, `tail_rounds`, `tail_rows` and `tail_kept`.

## Prompt reading and the drive

Prompt reading also reads each token's Engram rows from the tables on the drive, two 4 KiB page reads a row unless the
page cache has them, so a drive whose random reads slow down, or a box with little page cache left, makes it swing.
`ENGRAM_ROW_CACHE_MIB=512` keeps rows in memory dense (264 bytes a row against a page), so a text read again (a second
question on a long document, a turn whose kept state went) skips the drive: on a pair with DRAM-less drives a 25K
re-read took 14.0 s with it against 23.6 s without, the same logits either way. It costs that much host memory on each
rank and does little for a text read for the first time. Empty or 0: off.

`ENGRAM_READAHEAD=1` can shorten a read that misses the page cache. A row's weight and its scale lie on two pages, and a
reader thread waits for one and then for the other. With the key it first asks the kernel for the scale's page, then reads
the weight, so the two reads can overlap. The kernel may ignore the request; the bytes are the same either way.

On a pair of MS-S1 MAXes, a cold gather's median went from 2.27 to 2.01 ms on one box and from 1.144 to 1.125 ms on the
other. From those medians we project 0.2 to 0.4% faster decode; no tok/s was measured. Rows already in the page cache gain
nothing, and each costs one more system call. The key acts on prompt reading too, which was not timed, and does nothing for
reads under `ENGRAM_AIO=1`. Off by default.

## Pictures

Five settings for requests with images, all off by default; each leaves the output unchanged.

- `FILL_IMAGES=1` reads a prompt with pictures in `FILL_SLICE_MS` slices like a text prompt, so the chats that are
  answering keep getting rounds while it is read, and a short request (`FILL_CUT_IN`) may cut in on it. Off, such a
  prompt is read whole and the others wait for it. It needs `FILL_SLICE_MS` above 0.
- `TOWER_SLICE_MS=200` lets the vision tower run only between the answering chats' rounds, about that long each
  time, instead of beside them: a round then waits for at most one tower block, not a whole picture (3-4 s). A
  picture takes a little longer to encode while others answer; with nothing answering the tower runs free.
- `IMAGE_ROWS_CACHE_MIB=64` keeps the tower's output for recent pictures in rank 0's RAM (about 10.5 MiB a
  full-size picture), so a turn that repeats a picture does not run the tower for it again.
- `IMAGE_ROWS_BUDGET_MIB=1280` bounds the tower output that rank 0's encoder holds for requests: an encode that would
  pass it waits, holding no memory, until earlier requests' rows are freed (one request alone, or one a prompt pass
  waits for, always runs). It bounds host memory when several screenshot-heavy requests arrive at once.
  Builds before #146: set only one of this and `IMAGE_ROWS_CACHE_MIB`; with both, picture requests can stall.
- `IMAGE_MEMO=65536` makes the server remember each picture's preparation by its bytes, and prepare a picture's
  payload only when the tower encodes it, which saves time and host memory on long screenshot histories.
