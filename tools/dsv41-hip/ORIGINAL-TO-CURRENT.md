# Original production to current jmejiaperez

Latest index-row pilot: [DMA-on measured results](DMA-INDEX-ROWS-RESULTS.md). Same-artifact off/on observed +1.375% at131K; stricter confidence remains inconclusive. Original references and historical tables below are unchanged.

> These measurements remain frozen for native 7c. The current branch also contains a subsequent source merge and the off-by-default [index-row experiment](DMA-INDEX-ROWS.md), which have no new inference performance qualification. The original production reference and the numbers below are unchanged.

The reference is the actual original production binary **19e0e7d**, whose 225
native file hashes and original configuration hash are frozen in Git. The
current tested native build is **7c845b7**. Later branch commits add tools,
documentation and evidence without changing its native source. Original
production files remain unchanged. The captured running service restored after
each trial is older DMA-on 6f; it is a recovery identity, not the measurement base.

The separate [120K–1M report](LONG-CONTEXT-COMPARISON.md) contains the requested
long-context throughput and TTFT measurements. Its first-after-start protocol
has no full-size warmup and must not be pooled with the comparison below.

## Confirmed matched 4K–65K comparison

Each mode/context has 12 measured requests from 4 independent restarted windows,
with one retained warmup per process/context and 3 repeats. All 15 throughput
comparisons have positive stage-adjusted intervals at the 12-pair checkpoint.
The [final snapshot](performance/snapshots/original19e-to7c-20261206-confirmed/comparison.json) contains 351 hashed evidence
files plus its manifest: all 240 raw requests (180 measured and 60 warmups),
exact inputs, vocabulary records, resource samples, restart receipts and the
dated confirmation plan. It reproduces the analysis from its copied files.
The [initial checkpoint](performance/snapshots/original19e-to7c-20261206-initial/comparison.json)
remains unchanged. Initial ABC/CBA used seed 20261205; the additional ABC/CBA
block used 20261205/20261206. Seeds are not equally represented.

| Uncached tokens | Original19e tokens/s | Branch DMA-off tokens/s | Branch DMA-on tokens/s |
|---:|---:|---:|---:|
|4,096|1,488.73|1,625.62|1,708.12|
|8,192|1,536.13|1,701.29|1,752.73|
|16,384|1,559.15|1,727.60|1,777.06|
|32,768|1,571.30|1,730.06|1,792.77|
|65,536|1,559.64|1,719.81|1,767.12|

| Uncached tokens | Original TTFT s | DMA-off TTFT s | DMA-on TTFT s | Saved with DMA-on s |
|---:|---:|---:|---:|---:|
|4,096|2.7524|2.5207|2.3990|0.3534|
|8,192|5.3346|4.8168|4.6755|0.6590|
|16,384|10.5108|9.4864|9.2223|1.2884|
|32,768|20.8586|18.9446|18.2818|2.5767|
|65,536|42.0272|38.1143|37.0940|4.9332|

| Tokens | Original→OFF paired gain and interval | Original→ON paired gain and interval | OFF→ON paired gain and interval |
|---:|---|---|---|
|4,096|+9.576% [+8.270,+10.897]%|+14.681% [+12.162,+17.256]%|+4.659% [+3.360,+5.974]%|
|8,192|+10.196% [+8.679,+11.733]%|+14.117% [+12.298,+15.966]%|+3.559% [+0.920,+6.266]%|
|16,384|+10.912% [+9.725,+12.112]%|+14.069% [+13.353,+14.790]%|+2.846% [+1.784,+3.920]%|
|32,768|+9.592% [+6.306,+12.979]%|+13.925% [+12.412,+15.458]%|+3.954% [+0.903,+7.097]%|
|65,536|+10.094% [+8.774,+11.431]%|+13.415% [+12.582,+14.253]%|+3.016% [+2.292,+3.745]%|

Rates and TTFT are pooled medians. Gains average paired log-rate differences
within each independent window; they need not equal ratios of pooled medians.
Intervals are 98.3333% at the 2/4/8-window checkpoints, controlling three looks
at 95% per comparison, not globally across all contexts/comparisons. Repeats
inside one process are not independent samples. The confirmation protocol and
all first-look observations are retained.

Both prompt-cache tiers are disabled; every timed token is uncached. Filesystem
caches are unpurged. These are frozen realtext-v1 code token arrays sent to the
completions endpoint, one active request, 64 output-token reservation. TTFT is
client time to first nonempty streamed text; engine prefill uses its separate
timer. Chat tokenization, concurrent load and naturally cold SSD pages require
separate workloads. Older numeric-prompt rates are not interchangeable with
this corpus; differences in measured base rates do not imply modified code.

## Retained changes and operating modes

The [eight-change ledger](performance/improvements.json) records actual source
commits, supporting fixes and hashed evidence: larger solo batches; shared-lane
latency guards; shared/right-sized scratch; consumed-gather reuse; ordered and
deduplicated original Engram reads; direct DMA-BUF worker/two-ticket overlap;
two producer regions; and a separate adaptive lower-CPU profile.

`dma-off` includes the common batching, Engram and memory changes but selects
legacy bulk transport/one producer region. `dma-on` selects direct DMA-BUF,
two tickets, oldest-first progress and two producer regions. The separate
one-region CPU profile saves about 25–32% process CPU/token versus its same-binary
busy-poll control; no throughput or wall-power gain is added to the table.
Scratch reuse saves allocations versus an unshared larger-batch design. It is
not a claim of net resident-memory reduction against original production with
its smaller batches; both hosts' sampled memory is retained in each snapshot.
The [previous-DMA-on incremental result](DMA-GAIN-RESULTS.md) (+0.737% at 32K,
+0.861% at 65K versus 6f) is separate, not the complete original-production gain.

Model precision, original tables, DSpark, vision, API metadata, 8-stream capacity
and configured 1,046,510-token context remain unchanged. This cumulative benchmark
covers 4K–65K; see the separate long-context report for measurements through
one million tokens. Dual DGX Spark parity is not established. The 2,000 uncached
tokens/s goal remains unmet.

Use [the repository controller and regression workflow](PERFORMANCE-REGRESSIONS.md)
for exact build selection, snapshot replay and future branch comparisons.
The external workspace helper remains the older 6f recovery tool. Preparing
configs or updating branch files does not activate a candidate in production.

## Validation and recovery

The 53 offline Python checks (49 control/analysis and 4 standalone Engram replay),
mocked lifecycle/configuration checks and shell syntax pass. Native source
still matches the previously built/tested 7c artifact (147 build steps,
810 native tests); no native rebuild was needed for these tools/documents.
Generated IDs and full final-position FP32 vocabulary hashes match original
production for every request at all 5 contexts. The final window restored the
captured 6f service successfully. Both new 7c mode configurations are prepared
separately on both hosts; no new mode was activated.

The [validation evidence](performance/validation/original-comparison-20261206/README.md)
records minimum sampled MemAvailable 12.382 GiB, no error-counter delta bracketing
prefill, and no matching GPU/OOM/mlx5 fault signatures in the reviewed kernels.
Full lifecycle CQ counters are nonzero around shutdown and are preserved with
their timing analysis. Small OS-global swap deltas are retained; no claim of
zero system swap or net original-production memory reduction is made.
