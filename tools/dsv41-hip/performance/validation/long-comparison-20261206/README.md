# Long-context validation — 2026-12-06

All 24 independently recovered windows completed (48 host windows). Each exact
120000/250000/500000/1000000-token context has two first-after-start observations
per profile: original19e, branch7c DMA-off, branch7c DMA-on. Across all six
processes per context, input hashes, generated token IDs and full final-position
FP32 vocabulary hashes match. Every timed token is uncached; filesystem pages
were unpurged. No full-size warmup was discarded. Two observations are a screen
with observed ranges, not a precise small-gain qualification.

`resources-and-equality.json` retains all equality records, timed resource
summaries and full-window counter increments. Minimum sampled MemAvailable is
12.11994 GiB across both hosts; the 8 GiB floor was maintained. All 48 timed
prefill resource summaries have zero selected RDMA error deltas. Full restart
windows retain 96 positive responder CQ/flush counter events across 48 host
windows. None of their one-second sample intervals overlaps the estimated
prefill boundary; their nearest boundary is at most 2.370 seconds from first
streamed text. No other selected error/retry/retransmission/discard/drop/timeout/
ICRC/out-of-buffer/out-of-sequence counter increased; there were no selected
negative counter deltas. This does not claim zero TCP retransmissions.

The timing is consistent with the explicit QP-to-ERR shutdown path documented
in [the previous lifecycle analysis](../original-comparison-20261206/README.md).
One-second sampling and approximate cross-host wall-clock alignment cannot
prove an exact event timestamp or that every CQ error is benign. Overlapping
GPU, RDMA, storage and producer-event counters are not exclusive critical-path
phases and must not be added together.

Full-window OS-global swap deltas are 11346 pages in and 25297 out, including
startup/recovery; no exclusive inference attribution is made. VRAM/GTT are not
added as separate physical memory pools. No net resident-memory reduction
against original production is claimed.

`kernel-review.json` records successful visible journal reads on both machines,
since 2026-12-06 19:35 UTC through after final recovery, without permission
warnings and with zero matching GPU/aperture/OOM/mlx5 failure signatures.
`control-checks.json` records 56 unit tests, four standalone Engram utility tests,
mocked Bash lifecycle/configuration, shell syntax, Python compilation, source/
evidence-ledger verification and whitespace checks, all passing. Native source
remains identical to the previously qualified 7c artifact: no rebuild or new GPU
kernel test was needed for these benchmark/control/doc changes.

`snapshot-checks.json` verifies 1052 evidence hashes across seven original19e-to7c
snapshots. All five long-context snapshots reproduce their comparisons from
copied files. The final snapshot has 154 hashed files plus its manifest, all 24
raw requests/receipts, exact frozen inputs, full resource samples, vocabulary
records, plans, actual 40-minute authorization and rank-log digests. Earlier
snapshots are unchanged. `collect_validation.py` is the one-shot read-only
collector used for this validation; it refuses to overwrite its output.

`post-recovery-state.json` verifies no benchmark/sampler/watchdog process or
private 8181/29720 listener remains on either host. Original source-tree status
matches the initial inspection, including Andromeda's two existing untracked files.

Actual production recovery is 6f DMA-on, separate from frozen original 19e.
After committing and SCP synchronization, run `final_dma_gain_audit.py` from the
matching clean development source against the final captured baseline. Its
receipt is stored outside Git because it names the delivered HEAD:
`~/tfp/prefill-optimization/results/long-production-final-audit-20261206.json`.
Both original source trees and local files, original 225 native files/config,
model/Engram tables and caches are preserved. No native deployment, package,
network, kernel, clock, affinity or firmware change, cache purge or Vivian build
was performed. One-million windows used the user's explicit 40-minute exception
(35 work + 5 recovery); the default 20-minute limit remains unchanged.
