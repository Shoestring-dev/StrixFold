# Tuning the two boxes

What we changed on two Ryzen AI Max+ 395 boxes linked by two USB4 cables, and what each change measured. The engine's
settings named here are in `tools/dsv41-hip/serve.conf`.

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

## TCP retransmits

The engine's small per-token messages need a short retransmit floor, so a lost packet doesn't stall a reply. With the
same short floor (`TCP_RTO_MIN_US=8000`) on a socket carrying 42 MB prompt exchanges, three of five 8K prompt reads
stalled: the receiver ended 3–7 MB short and hit its deadline. The fix is a short floor for the small messages
(`COLL_RTO_MIN_US=8000`) and a 200 ms floor during bulk phases.

## Storage

The Engram tables are read while a prompt is read, so where they live matters more than their size suggests.

- **Keep the Engram tables on the box's internal NVMe, not a USB4 enclosure.** A sibling two-box recipe measured one
  rank's Engram reads at 293.6 µs per 4 KiB from a USB4 enclosure and 76.7 µs from internal PCIe NVMe; moving that
  rank's tables to internal NVMe took its cold prefill from 1,025 to 2,281 tok/s (2.22×), replies unchanged.
  `ENGRAM_DIR` in `serve.conf` is the path to check on each box.
- The checkpoint and the prompt cache (`PROMPT_DISK_DIR`) also stream from disk, and the same rule applies, but the
  Engram sits on the prompt's critical path: it is read for every prompt, not once at load.
- Provenance: measured on two NVIDIA DGX Sparks, not on this pair. Treat it as the first thing to try when prompt
  reading sits below the published 1,543 tok/s, and compare the prompt-reading rows of
  [RESULTS](../tools/dsv41-hip/RESULTS.md) before and after.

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

`STREAMS`/`PARALLEL` set how many chats the pair runs at once. Measured back to back on `b41ac622`, eight chats
aggregate **100.8 tok/s** at 4 streams (four at a time, 34.6 each, the second four waiting) and **101.0** at 8 streams
(13.7 each): the same total, spread out. Four chats keep more of their speed at 4 streams (137.5 against 125.4), so the
live pair runs 4. `ROUND_ROWS=32` is possible once the kit carries the 32-row window variants and `COLL_SLOT_KIB=8704`
(the head gather fits): `tools/dsv41-hip/tri/kit_rows.py --base KIT --out KIT-rows32` builds them (it derives and
compiles `_rowmm_parts` for 17..32 rows and merges them; verified to reproduce the 234-variant kit from the stock 202),
then build with `-Dhip-triton-kit=KIT-rows32`. It helps only when rounds actually carry more than 16 rows: on greedy
7-token bursts four chats go 138.2 -> 145.1 tok/s and eight 138.7 -> 144.6 (+5%), one unchanged. On sampled multi-turn
agent traffic (three sessions, cached transcripts, temperature 0.6) it is flat to slightly worse: aggregate 48.1 -> 48.6
tok/s, per-token decode 26.6 -> 24.5, median TTFT 0.757 -> 0.750 s, with occasional 1.2 s TTFT outliers. The live pair
keeps 16 rows; raise it for greedy, draft-heavy batch workloads.

A long new prompt beside chats that are answering is read in slices (`FILL_SLICE_MS`, 1,000 by default), with a round
for the others between slices. Beside three answering chats, a 100K prompt left them waiting at most 2 s at a time,
against 71 s when read whole, and itself took 76 s instead of 72. A shorter slice gives the others more rounds, down to
one chunk a slice (where 500 and 1,000 already are); 2,000 reads a little faster and makes them wait up to 3 s. 0 reads
every prompt whole.

`FILL_ROUNDS` sets how many of those rounds run between two slices; 1, the default, is a round a slice. A round is tens
of milliseconds beside a slice's 1,000, so at 1 the others move a little during a read and at 8 they keep most of their
speed, at the cost of the read's first token coming later by about that many rounds a slice (the read itself ends up
slightly slower too, since the pair does more work beside it). The prompt still reads its next slice after at most that
many rounds, so a long read always ends. `tools/dsv41-hip/bench_fill.py` measures both sides against a running server:
three chats decoding while a 32K prompt reads, their tokens a second during the read and its time to first token, at
1, 2, 4 and 8. It needs `FILL_SLICE_MS` above 0.

`FILL_ROUNDS_AUTO=1` gives every decoding stream `FILL_ROUNDS_STREAM` rounds between two slices (default 2, 1..8), so
a read beside several chats does not starve them; 0 keeps the fixed `FILL_ROUNDS` cadence. With three chats, two rounds
a stream is six a slice and three is the 8-round cap.

Measured on the 4-stream/1M pair (three chats decoding, a 65K cold read): the others' decode during the read is
**2.4 / 7.7 / 10.2 / 13.0 / 12.9 tok/s** at one round / `FILL_ROUNDS=4` / auto x2 / auto x3 / 8, and the read takes
**41.8 / 48.4 / 54.5 / 57.8 / 56.9 s**. One chat beside the read goes 1.55 (x2) -> 2.16 (x3) tok/s and 41.4 -> 43.1 s.
A 2,000 ms slice instead (one round) reads in 40.0 s and leaves the others 1.2 tok/s. Pick by workload: auto off for
batch prefill, auto x3 (the live pair) for a busy agent pair, 8 when the answering chats matter more than the read.
`CUTIN_GROUP_MAX` above 3 changed nothing with four shorts queued (2.69 s either way), so 3 stays.

`FILL_ROWS` (a smaller chunk while another stream decodes, so a round runs after each chunk) trades much more read time
for the chats: 256/512/1024-row chunks gave **14.8 / 12.8 / 9.3 tok/s** during the read but **155 / 90 / 62 s** for it,
worse than auto at either end. It stays off; keep 2,048-row chunks and tune the rounds. The chunk size does not change
bits: a 4,073-token prompt's greedy 16 tokens were identical at 2,048 and 512 rows a chunk.

A request that arrives while such a prompt is being read waits for the whole read, minutes for a very long one.
`FILL_CUT_IN=4096` lets a waiting request with at most that many tokens to read, without images, go first: between two
slices its prompt is read whole and it starts answering, then the long read goes on. The tokens to read are the prompt
past the longest state the prompt cache resumes for it, so an agent's next turn on a long kept history counts only its
new tail; a turn whose state went stale, or is lost when its pass is placed, waits for the long read instead. One
request cuts in per round between two slices (one per slice while `FILL_ROUNDS` is 1; `CUTIN_GROUP_MAX` raises the
group a scan admits), so the long read never stops, and
it needs a free stream slot and room in the pool like any request. The others wait for the short prompt's read on top of
the slice, so keep the size small. Measured: with three chats and the read using all four slots, a short waits **23.8 s**
(no slot to cut in); with a slot free (`STREAMS=8`) it cuts in at **2.6-2.7 s**, and two prompts of at most eight tokens
that arrive together run as **one merged pass** (`fill_merged`) instead of two. With it set, a long prompt is read in
slices even when nothing else is answering, so a request can cut in. It is off by default and needs `FILL_SLICE_MS` above 0.

## Prompt reading and the drive

Prompt reading also reads each token's Engram rows from the tables on the drive, two 4 KiB page reads a row unless the
page cache has them, so a drive whose random reads slow down, or a box with little page cache left, makes it swing.
`ENGRAM_ROW_CACHE_MIB=512` keeps rows in memory dense (264 bytes a row against a page), so a text read again (a second
question on a long document, a turn whose kept state went) skips the drive: on a pair with DRAM-less drives a 25K
re-read took 14.0 s with it against 23.6 s without, the same logits either way. It costs that much host memory on each
rank and does little for a text read for the first time. Empty or 0: off.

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
- `IMAGE_MEMO=65536` makes the server remember each picture's preparation by its bytes, and prepare a picture's
  payload only when the tower encodes it, which saves time and host memory on long screenshot histories.
