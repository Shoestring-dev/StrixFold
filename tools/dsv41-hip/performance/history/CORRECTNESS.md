## Current verified DMA-BUF delivery — 2026-12-06T09:14:39.227168+00:00

Matching clean `jmejiaperez` development checkouts on both machines: `94a86775ed39907d2a0927045ffc87ccb7fdfdc6` at `~/tfp/prefill-optimization/worktree`. Original checkouts and local files remain intact. The tested native/source bundle on both hosts is 7c845b7; production is restored to the captured 6f DMA-on configuration. New opt-in configuration files were prepared separately; no candidate was activated.

- 32,768 tokens: 1782.65→1798.16 uncached tokens/s; TTFT 18.3857→18.2271s. Mean window gain +0.737%, stage-adjusted interval [+0.514,+0.961]%; 12 pairs/4 independent ABBA windows.
- 65,536 tokens: 1763.86→1778.75 uncached tokens/s; TTFT 37.1623→36.8513s. Mean window gain +0.861%, stage-adjusted interval [+0.709,+1.013]%; 12 pairs/4 independent ABBA windows.

The separate CPU profile uses one producer region, a 25us pause and a 2048-row threshold. It reduces process CPU/token about 25–32% at 32K/65K versus its matching-binary busy-poll control, with short shared p95/decode/mixed/C8/vision guards passing. No throughput or wall-power gain is claimed; these savings cannot be added to the two-region speed result. Engine timing records have 0 cached tokens; filesystem caches were not purged. Final-position full FP32 vocabulary and generated IDs match. 147 build steps, 810 native tests and 23 offline control/analysis tests pass. ZIP/private cache restart and numerical screens through 262K pass; the latest near-million throughput is unqualified. The 2000t/s goal and DGX Spark parity remain unmet.

The extra 131K Engram helper screen was neutral/slightly slower (1696.32→1693.87t/s), despite 435,994 original rows completed remotely; keep it disabled. Markers, GU layout, four producer regions and alternative geometries did not establish better engine performance. Split-K remains unqualified without the missing independent oracle; numerical budgets remain unchanged.

Final recovery/source/native/object/config audit: `dma-gain-final-audit-20261206T091401Z.json`. Details and portable hashed evidence: [measured delivery](../worktree/tools/dsv41-hip/DMA-GAIN-RESULTS.md), [enabling and rollback](../worktree/tools/dsv41-hip/DMA-PREFILL-PROFILES.md), [source synchronization](../worktree/tools/dsv41-hip/CODE-SYNC.md). Earlier dated sections below are historical.

Kernel review: andromeda 0 matching fault/error lines, vivian 0 matching fault/error lines. Raw review is retained in results/dma-gain-final-kernel-review.json.


---

> Current continuation, 2026-12-06 00:00 UTC: EarlyRXpassed551executednative tests, bothGPU24patterncases/mode, exacttokens/fullFP32logits512–65K and19APIchecks. Helperheads4/8passedoriginalrawbytes/full-logits512–16K; public93KsixFP32hashes/tokenoutputs equal. Bankvariant10boundarycases/GPUexactwithguards. Failedperformancegates meanfullretentionC8/vision/longcontext was not claimed.14recoveryPython tests pass. See [DMA-ON-IMPLEMENTATION.md](DMA-ON-IMPLEMENTATION.md). Earlier dated sections below remain historical.

# Correctness and qualification

Production is unchanged. Experimental checks below qualify only the named builds and inputs; they are not proof for every long-context workload. Original quantization, Engram tables, DSpark, vision, reasoning/tools, API metadata, configured eight streams and usable context1046510 were retained.

## Completed

- Compiled diagnostics baseline2278109 and fixed4K25c6cdd:20/20 API/DSpark/stream/cancel/reasoning/tools tests passed in matched qualification. Initial18/20 failures were harness reasoning-budget exhaustion, repaired by explicitly disabling thinking in instruction/EOS tests while retaining dedicated thinking tests. Short raw lengths1–20 now actually run instead of an empty template range.
- Baseline/fixed4K: matching64-token continuations/recorded token digests (full ID arrays where captured) and identical SHA256 of the full **final-position FP32 vocabulary logits** agree at4K,8K,16K,32K,65K,131K,262K. This is not a comparison of every intermediate activation or every prompt-position logit. Long identities: results/long-logit-hashes.json. Full functional and concurrency receipts are results/extended-20261204T053057Z-*.json.
- Both baseline/fixed4K passed eight concurrent short responses, drafted/plain/solo equality, nine boundary prefixes2047/2048/2049/4095/4096/4097/8191/8192/8193 and the small vision test.
- Fixed4K had a measured decode fairness regression under65K prefill: max gap2.741s vs1.528s baseline. Adaptive7eb9823 restores2048-row batches while another stream is active, retaining4096 solo. Native/host gate142/142 steps,521/521 tests with real-HCA opt-in, no skips. Mixed max gap1.52874s, eight simultaneous8K prompts exact vs solos,4514-token image prompt spanning4K returnsRed, nine boundary tests agree with baseline.
- Gather-reuse eb06238: same521/521 gate; mixed/C8long/large vision/boundary post-checks pass. Same-half ga/gm reuse saves160MiB/rank. Full20-case API suite was run on baseline/fixed4K; do not claim it independently rerun for every descendant. Throughput gain from gather reuse not demonstrated.
- Ordered Engram12095d5:142/142 steps,540/540 host tests, including permuted/repeated/all-identical rows, invalid IDs/sizes, empty input and repeated worker handoffs. Exact generated tokens through262K, final vocabulary-logit identity was extracted and matches through262K.
- Standalone two-node GPU-produced/GPU-verified RDMA probe: six successful memory modes, every received word correct through20MiB both directions. hipMalloc ordinary ibv_reg_mr fails EFAULT; HSA DMA-BUF export plus ibv_reg_dmabuf_mr succeeds. Full-model/graph/persistent-kernel engine integration is not qualified.
- Five benchmark-client host regression tests pass. Zig fmt and no-spill gate remain required on new source. Earlier gates skipped eight opt-in HCA tests; newer521/540 counts explicitly include HCA. Deliberate HCA protocol-error tests can increment historical counters before runtime sampling; use runtime deltas.

## Outstanding

Final kernel journal check after all tests and final receipt refresh remain. Contexts524K/786K/1046446 completed; see below. Reviewed retained patch series is packaged. Cross-version cache reuse is unproven: new cache block/commit/kit identities use a separate root to prevent stale-namespace eviction of original caches. No original caches deleted.

Optional32-row experts are rejected for throughput; final logits/tokens match tested baselines. Failed branches and receipts remain available.

Pre-existing lean checker baseline:959 files/2328 problems; early selected source960/2328. This repository-wide gate is not clean; new-problem deltas must be reported separately. Known initial fixture/build failures and unsuccessful variants remain recorded, no tests disabled or spill gate relaxed. Latest read-only journal scan through05:28UTC found no GPU aperture/page fault/reset/OOM signatures; this must be refreshed after final tests.

2026-12-04 07:12UTC: Integrated7afc0f0 passed mixed/C8long/bothvision/nineboundary checks, full final vocabulary hashes agree with baseline through262K. Cache validation passed: warm extensions hit4096/8192 cached tokens; fresh-process disk resume hit12288 of16384 and processed4096 new tokens, exact64 generated IDs vs cache-disabled reference. Warm phase enabled RAM and disk together; no exposed tier-specific hit counter, so exclusive RAM-hit attribution is unproven. Root: $HOME/tfp/prefill-optimization/cache/cache-20261204T070723Z-chunk4096-ordered-adaptive, no original cache changes.

Optional32-row experiments compile/no-spill and exact final logits/tokens at4K–32K, but both4K and2K batching regress; excluded. Static171VGPR/26752LDS reduction did not establish higher measured occupancy. No claim of extra weight-read causality without counters.

Comment-only9374911 restores zero new lean problems: original959files/2328, candidate960/2328; inherited failures remain. Zig fmt passes all8 modified Zig files. Runtime source matches validated7afc algorithm; final immutable build completed142/142 steps,542 newly executed passing tests (other groups cached). Kernel journal inspection through07:08:49UTC read352/1803 lines without access errors and matched zeroGPUfault/reset/aperture/OOM signatures.

## Final retained9374911 qualification and near-limit proof

Final bundle deploy/prefill-final built142/142 steps with542 newly executed passing tests, no reported skips; other test groups were cached. Native114-kernel spill gate passed; the AOT kit retains25 pre-existing spill registers across its variants, so do not claim every Triton kernel is spill-free. All8 modified Zig files format clean; lean count2328 equals original inherited count (959→960 files, zero added problems).

Run extended-20261204T071802Z-prefill-final:20/20 API cases, no failure/skip; eight simultaneous short responses exact, eight simultaneous8K prefills exact against solos, small image and prior4514-token large image tests pass, all9 ZIP/extent boundary cases match baseline. Mixed decode maximum service gap1.5350s versus original1.5279s in the matched baseline, one run each. Original DSpark/tool/reasoning/API metadata/context/eight-stream capabilities retained. Numeric contexts524288 and786432 completed without detected corruption; exact original-baseline logits are established through262K, not claimed for every larger numeric size without a matching original run.

At1,046,446 tokens, complete-chat needle retrieval succeeded identically on original2278109 and retained9374911. Generated output-ID SHA256:6bde200c0f34c639a8be98d6c3b7dbc890ef5909337c112422a51b0fa7444eda. Full final-position FP32 vocabulary-logit SHA256:2fd3f9fbe1c4d0d6ccba4526e633fb58eaf861d178e655fc7699c87053c87810. Input SHA256:2ea4a40cf4fdd5a37c26fb7137079ef5649c95babe3d6d7cf8e553a17f208ca7. Exactly64 output positions reserved under usable1046510. This checks the full vocabulary at the final prompt position and greedy continuation, not every intermediate activation or prompt-position logit.

Optional compact row cache remains excluded: exact logits/tokens through524K and feature checks passed, but same-binary cache-on/off did not establish a speedup. Joint KC2/LDS-raw a6f5766 also gives exact final vocabulary hashes/continuation text/recorded token digests at4K–32K but regresses throughput and is excluded. All failed branches and raw receipts retained.

## Final recovery and public-corpus checks, 2026-12-04 09:23 UTC

All four public-style inputs11,592/46,810/93,335/186,773 match original versus retained in saved input hashes, complete generated ID arrays, and full final-position FP32 vocabulary-logit SHA256 (results/spark-method-logit-hashes.json). Consolidated checker passes30 saved comparisons (results/numerical-final-verification.json); early short baseline limitations remain explicit.

Final journals read568/3017 lines, no access errors or matching GPUfault/reset/aperture/OOM/MLX5failure signatures. Runtime474 request-host intervals show no new verbs-error rows. Host TCP retransmissions are separately recorded, not described as zero network loss. Minimum available8.617GiB includes rejected8K experiments; retained labeled runs stay above12.095GiB.

A post-controller check found rank1 exited while rank0 /health still reportedok. Initial final-state091756 receipt is marked failed/superseded. Detached original-production recovery passed an uncached semantic API probe, repeated rank/lock ownership, physical model residency, fullcontext/eightstreams, original config/link/Git and no8181 checks. Latest: results/final-state-20261204T092109Z.json. Future tool-run recovery must outlive the command tool; health alone is insufficient. No production source/config/startup changes were required.

Remaining limitations: full hidden-state/all-position comparisons, all possible long/multimodal/concurrent histories, cross-version disk cache reuse, and full-model DMA-BUF transport remain unqualified. Local replay-floorfalse behavior is preserved; its documented attention-history behavior differs from Sparktrue and needs independent correctness study before changing.


## Continued investigation,2026-12-04 afternoon

Standalone index probes onbranchperf/prefill-index-microbench compare full score/key/max arrays against the immutable native reference, including CPU finite-error bounds, nonfinite scale edges, masks, deterministic index bits, row/split invariance and guard regions. Loop/16-row/query-streaming variants were correct when no-spill qualified, but slower; none is retained. Scratch-using intermediate variants were rejected before launch. Compiler-only iterations used a2GiB cgroup cap,1CPU,nice19,idleIO, over11GiB available; observed~174MiB compiler peak.

First-layer-prefetch branch4e689da passed the142-step/523-new-test native+host gate and its pooled-file ordering/error regression. Runtime numeric and feature qualification is in progress, not yet accepted. Source defaultflagfalse preserves9374911. No experimental production activation.

## Continuation evidence, 2026-12-04 14:55 UTC

Exact index and model-resident Engram replay completed; see [INDEX-IO-MICROBENCHMARKS.md](INDEX-IO-MICROBENCHMARKS.md) and results/index-micro-summary.json. Index query streaming increased resident capacity but regressed measured kernel times; no new HIP index variant selected. A public93335 trace now quantifies storage-related idle; earlier statements that this trace remains future work are superseded. First-layer-only Engram same-binary tests showed no repeatable gain; keep defaultfalse, see [READ-AHEAD-EXPERIMENT.md](READ-AHEAD-EXPERIMENT.md). These experiments preserve numerical precision, original Engram and all production features.

Independent expert job partition4603a14 is undergoing native/host/runtime validation; it preserves64-row jobs while selecting32-row kernels only for existing jobs<=32. It is not the rejected forced32 policy. Read [EXPERT-HYBRID-EXPERIMENT.md](EXPERT-HYBRID-EXPERIMENT.md) and PROGRESS.md for current evidence/status. Original selected9374911 remains the review candidate; no promotion or2K claim.

## Final continuation status, 2026-12-04 15:25 UTC

25 continuation numeric final-vocabulary comparisons and all independent mixed/C8long/bothvision/nineboundary receipts pass. First-only and hybrid20/20 API checks pass. These rejected variants have no new million-token qualification and no deployment acceptance.

See [the completed review](INVESTIGATION-REVIEW.md) and `results/final-state-20261204T152543Z.json`. Earlier dated pending notes are historical.

## Next-plan evidence, 2026-12-04

Diagnostic native v2 (`fb00e20`, immutable `research-v2`) passed 142 build steps and 524 tests with the real HCA enabled. GPU manifest is byte-identical to retained `prefill-final`. Complete final-position FP32 vocabulary-logit hashes agree with original references at 32768 numeric tokens and 93335 public-style tokens. Current control passed 20/20 API checks with no skips, mixed-load exact output (max decode gap 1.52527 s), eight simultaneous 8K requests exact versus solos, both small/large vision probes, and all nine original ZIP-boundary references. No inference math or precision changed. This is not a new all-position activation or million-token test.

## Next-plan completion

Fifteen saved benchmark full final-vocabulary hashes agree at32K/93K/131K; all six control/reference full64-token arrays match exactly (`results/research-numerical-checks.json`). Final journals175227 and original-state175226 pass; fresh production175257 returnsParis with cached0. Counter quality exclusions are documented in KERNEL-COUNTERS-NEXT.md.


## 2026-12-04: opt-in bulk RDMA implementation

Final native v3 e823343 passed147/147build steps and531/531tests including real HCA.15/15 two-node peer-failure cases passed across legacy/staged/direct, including missing peer, bounded stall, site mismatch, asynchronous abort and close; new modes check first-error consistency. All three modes passed20/20API cases. Legacy and staged additionally passed mixed decode, C8 token equality, both vision cases and nine repeated/cross-reference boundary cases. Direct also passed every workload check and exact 131K/262K full-vocabulary hashes. Final v4 passed 147 steps/532 tests, 10 additional peer-failure cases, 23 full-vocabulary hashes, 12 timed request arrays and cross-mode persistent disk resume. See BULK-RDMA-RESULTS.md for version boundaries. Both-host kernel journals and final production audit passed.


## 2026-12-05 03:14 UTC: RDMA overlap continuation

Final runtime6f2c542 passed147steps/544tests,24GPU two-ticket cases per rank,11two-node peer faults including completed-A/background-failed-B sticky status,60finalAPI checks and all mixed/C8/vision/nine-boundary checks. Final32K/65K full vocabulary and generated tokens match known references. New private staged-prefix→fresh direct2 persistent restart matches cold outputs/logits. Configured~1M/eight streams preserved; no new two-ticket near-million numerical claim.

## 2026-12-06 DMA-BUF continuation

New tile-v2 correctness includes120GPU pattern cases/rank,6common faults and12actual partial-publication faults with event/coherent markers. Trace assertions prove only the first ready4MiB network chunk was posted when the first5MiB producer was ready. Engram8/16reader synthetic gates pass, including immediate own rows and identity/peer failures. Actual model426leases/27264rows have independent exact owner-byte verification and full-vocabulary/tokens/original4K golden equality. The readiness-probe checker failure is preserved and explicitly regraded. Whole-context/C8/vision/cache and confidence retention are tracked separately; no unrun result is claimed. See [current results](DMA-GAIN-RESULTS.md).


2026-12-06 06:11UTC — Selected2region24case core/long-mixed guard raw data passes. Original dma-tile-latency-20261206T055457Z stopped on reserved work budget beforeC8, then restored6f cleanly; no limit extended. Offline regrade uses156completed records and157ordered full-logit entries (one declared background start), verifies all exact tokens/fullFP32 and cache0, preserves original failed receipt. Core-qualified JSON:512p95ratio.989345,4K1.001597, shortbackgroundgapratios.818004/1.003504,solo decode51.5885→51.6648t/s (1.001480). Completed long-mixed maximum-gap ratio.787752 (one pair; guard observation, not a confidence-qualified latency improvement). MissingC8/vision now run in separate dma-gain-followup-20261206T060919Z-tiles2. Corrected followup tool keeps reserve intact. No default or production promotion.


2026-12-06 06:14UTC — Selected2region C8/vision followup dma-gain-followup-20261206T060919Z-tiles2 passed, complete clean6f recovery. Composite results/dma-tile2-shared-guard-qualification.json hashes the known-reserve core regrade and new functional receipt; short p95/solo decode/long-mixed/C8/vision all pass. No samples or failed receipts overwritten. Next cache/ZIP,131K/262K and fixed-startup production comparison remain. No production promotion.


2026-12-06 06:22UTC — Private ZIP/cache qualification dma-tile-cache-20261206T061450Z-tiles2 passed26requests:11uncached boundary/input lengths (1vs2regions), cached8K→12K→16K extension and fresh-process16K resume. Exact all generated tokens and fullFP32 vocabulary hashes; prefix cached counts0/4096/8192, restart12288 of16384. Original cache roots untouched, new private128MiB state+64MiB writer budget. Clean6f restoration. Next131K and262K are explicitly single-pair numerical/performance screens (no confidence claim). Fixed-startup final trial minimum65sec is based on observed~38sec65K requests pluscleanup; timeout105sec,15min work/5min recovery watchdog and8GiB guard remain unchanged. This prevents conservative per-step admission from wasting an otherwise sufficient final minute. No deadline extension.


2026-12-06 06:44UTC —262Kscreen dma-tile-cross-20261206T062840Z-tiles2 passed exacttokens/fullFP32 and clean6f recovery. Warmup1636.046t/s,160.255s; control1631.784t/s,160.676s; tiled1639.863t/s,159.885s (+.495%onepair, noCI). KV/diskpromptcache0, filesystem unpurged. This contrasts with strong131K lookupwarming and is not proof of a general large-context speedup. Numerical/transport correctness now exercised through262K with capacity/context unchanged. Conditional constant16MiB/ticket geometryscreen active: microGPU patterns passed2/8 and8/2, mirrored six-process model order4/4,2/8,8/2,8/2,2/8,4/4 with3measured+declaredwarmup each. No promotion or2Kclaim.


2026-12-06 07:00UTC — Adaptive offline build dma-adaptive-build-20261206T065339Z passed147/147steps,810/810tests. Immutable dma-adaptive-cadence-v1 source7c845b73210d63aa71094fb6385dc3afce703ac8 (native changes1293c00, later tools only),178nativefiles,1795sourcefiles, archiveSHA b155ef867a932620a860ab3ce46505b58d2d321e9ea17c65f4936755eccc40bb. Entire native/source copies verified on Vivian; no Vivian compile.6f recovery verified. Read-only ELF comparison maps objects by logical origin (content-hash filenames differ): all13HIP .text sections and all source inputs exactly equal tile-v2. Container hash/string/symbol tables differ; no deployed object rewritten. Proof results/dma-adaptive-vs-tiles2-elf-sections.json. New artifact's numeric GPU kernels therefore unchanged from tiled-v2; optional CPU cadence policy remains pending live gates. Active source clean7c845b7. Geometryscreen finished:4/4 median1785.133t/s;2/8 1780.618 (-.253%);8/2 1784.763 (-.0207%); all exacttokens/fullFP32. Keep4/4. Next newartifact partialGPU/faultgates, original6f default-control, adaptive24casecore+separatefunctionalguards, CPU/TPS crossover, fixedstatic32/65K, and evidence-motivated oldartifact8lease131Kscreen. No promotion or2Kclaim.


2026-12-06 07:22UTC — Adaptive large-chunk policy core dma-adaptive-poll-20261206T070839Z-poll25-min2048-tiles1 passed24cases per512/4096 size, sixsolo-decodepairs, exact fullFP32 logits/tokens and clean6f recovery. Requested0vs25 filtered bynativeMIN_ROWS2048:512p95ratio1.012142,4K1.000045; shortBGgapratios.948795/.960018; solo decode ratio.995243>=.98. This fixes the earlier static10/25 small-request guard failure without removing fences/activeCQ progress. It remains an efficiency candidate: separate mixed/C8/vision and longchunk CPU/TPS qualifications pending. Oneproducer region; do not add its possibleCPU savings to tiled2speed gains. Baseline default-control070145 exact4/32K/API19; unqualified onepairTPS-.315/-.130%, no new speedclaim.


2026-12-06 07:37UTC — Adaptive efficiency grid072628 completed exactFP32/tokens/API19 and clean6f recovery. TPS4K paired+.0237%CI[-.846,.901],32K+.0721%CI[-.0719,.2163]: no speedclaim, comfortably within2%regression guard. CPU reducer results/dma-adaptive-prefill-20261206T072628Z-poll25-cpu-effects.json:32KAndro-29.306%CI[-30.172,-28.430],Vivian-29.791%CI[-31.545,-27.992]; mediansCPU-sec/1000tokens.72616→.51432 and.66245→.46461.4KpairedCPU-32.90%/−26.84%, wider interior-sample intervals.0RDMA-errorrows. These are producer1, poll25filteredbelow2048, separate from producer2speed.65Kreverse2pairs confirmation next. Policycore070839andfunctional072019passes includesmixedgap1.007084,C8/vision. Historical same-process API cases inherited finalAcontrol; explicit candidate selection fixed in later tool-only7b84109/cad668f. Staticfinal0034a0c uses publicconstanttile2 and movesAPIchecksafteralltimingblocks to avoid cache/thermal timing bias. Currentrunning072628 loaded7c source remainsprovenancecorrect; no performance dataor nativecode changed.


2026-12-06 07:49UTC — Adaptive65K reverse073643 passed exactFP32/tokens and clean6f recovery. TPS1765.156→1766.034(+.0496%two-pair estimate,no speedclaim);TTFT37.1350→37.1169. CPU/1000tokensAndro.72905→.54776,paired−24.867%CI[-25.469,-24.260];Vivian.66654→.45501,−31.733%CI[-35.229,-28.049].0RDMAerrorrows. Composite results/dma-adaptive-efficiency-qualification.json passes source-matched busy-pollcontrolCPU reduction, throughput/shortp95/decode/mixed/C8/vision guards. Do not present it as a measured CPU comparison against old6f or combine with2tile speed; public speed/cpu configurations are separate. Draftscripts/prepare-dma-prefill.draft.sh preflightsBash+embeddedPython and now includes qualifiedCPUprofile, but has not generated/activatedconfigs. Its final release waits staticproduction comparison; configcreation0600, idempotent, nativehashverifiedboth, freshcacheROOT, env appendedafterWRAP, no modelstart. OriginalVivian hardwareclockfix2bb128e is verified ancestor of7c, as are the preserved customAPI/source base changes. Finalstatic32K ABBA currentlyblock2; functionalAPI runs in a separate candidateprocess aftertimings. Thenstatic65K and oldartifactlease8longscreen; no pending production-promotion approval, no GitHubpush.

2026-12-06 08:11UTC — Initial65K fixedABBA completed:1758.452→1774.997t/s,TTFT37.27721→36.92936;+.92096%CI[-3.442,+5.482]withonly2processpairclusters, exactFP32/tokens/clean6frecovery. Bothcleanjmejiaperez checkouts nowe5865fd throughSCPbundleSHA743717130442fe3e119f90535304fc31501c22e3fcb76a5d03bd8b13d23c7dce, originaltreesuntouched. Resource32/65K48host/requestrows:0RDMAerrors,GPU~95%,verbs~12.7–13Gbps/dir,minimumMemAvailable13.38GiBAndro/12.42Vivian; smallhostswapincrementsretained(33–134pagesacrosscells). LonghelpercontrollerinitialNameError missingPath import occurredBEFOREWindow/anyproductionaction; originalfailedstdoutretained. AddedPath import+modulepreflight, committed/relaunchedwithseparateretrylog. Confirmationwaitsrealcompletedhelperreceipt,stillpending,no prematurewindow.
