# Bulk RDMA overlap implementation

Operational instructions: [enable direct bulk RDMA, verify it, and roll back](RDMA-ENABLEMENT.md).

Implementation lives only in the isolated investigation worktree/branches. Production still uses its original deployment. Validation status and the active immutable bundle are recorded in the latest dated entry of PROGRESS.md; performance and error-only revisions must not be conflated.

## Interfaces and defaults

| Variable | Default | Optional settings / constraint |
|---|---|---|
|TF_COLL_BULK|legacy|rdma_dma, rdma_dmabuf|
|TF_COLL_BULK_CHUNK_MIB|4|CLI matrix2/4/8; implementation bounds/adapts to at most64 chunks|
|TF_COLL_BULK_WINDOW|4|1–8 outstanding data writes across the whole channel|
|TF_COLL_BULK_PROGRESS|inline|worker, direct DMA-BUF only|
|TF_COLL_BULK_INFLIGHT|1|2, direct worker only|
|TF_COLL_BULK_SIGNAL_EVERY|1|4 or8; every submission-batch tail and gather tail still signals|
|TF_COLL_BULK_CPU|7|Per-thread affinity, independent of the unchanged CPU 6 small-message proxy|
|TF_COLL_BULK_SCHED|round_robin|oldest_first, two-ticket worker only|
|TF_COLL_BULK_PRODUCER_POLL_US|0|Bounded worker-only producer query/pause interval; experiment25us|

Shared progress/protocol/geometry/inflight/signaling/scheduler/poll settings are compared during both-rank startup. Unsupported combinations fail initialization. Production's old launcher does not forward these new options: private experiments explicitly set both WRAP0 and WRAP1 with `/usr/bin/env`. Original production configuration is never edited.

## Source map

Paths below are relative to the investigation worktree. Function names identify the precise implementation even when later tools/report commits move line numbers.

| Source | Functions / responsibility |
|---|---|
|zig/src/families/dsv41/coll.zig|`Coll.Pending`, `gatherBegin`, `gatherEnd`, `canQueue`, `disjointGathers`: optional transport tickets; generic backends retain the single-pending path|
|zig/src/families/dsv41/model.zig|`Model.fillSplit`, nested `Zip.next`: submit the next half before finishing the prior ticket only when the transport approves ownership|
|zig/src/families/dsv41/rdma_proxy.zig|`gatherSubmit`, `gatherFinish`, `canQueue`, `status`, `poison`, `failBulk`, `open`: routing, first-error propagation, handshake|
|zig/src/families/dsv41/rdma_bulk.zig|`Bulk.open`, `workerLoop`, `submit`, `finish`, `begin`, `end`, `failure`, `quiesce`: GPU fences, command publication, DMA-BUF lifetime, worker lifecycle|
|zig/src/families/dsv41/rdma_bulk_settings.zig|`Settings.fromEnv`, `validate`: defaults, bounded options, supported combinations and four tests|
|zig/src/families/dsv41/rdma_bulk_worker.zig|`runQueue`: full-generation producer order, optional event-query pacing and one-owner two-ticket CQ progress|
|zig/src/families/dsv41/rdma_bulk_core.zig|`Core.begin`, `progress`, `poll`, `Ready`, `validate`: original one-gather protocol, optional ordered selective completion retirement|
|zig/src/families/dsv41/rdma_bulk_queue.zig|`Queue.start`, `progress`, `retire`, `release`, `Slot`: protocol 2, two receive owners, future READY validation, global window and posting ledger|
|zig/src/families/dsv41/rdma_nic.zig|`Write`, `postWrites`, `postControlAt`: up to8 chained WRs/doorbell; distinct READY send offsets|
|zig/tests/dsv41_hip/coll_check.zig|`bulkBench`, `ticketGpuCheck`, `ticketFault`, `launchTicketKernel`: raw iterations, GPU pattern verification, completed-A/background-failed-B regression|
|zig/kernels/hip/dsv41/smoke.hip|Test-only byte producer/consumer; excluded from the serving kit|

## Worker and ownership

The worker makes the same HIP device current before querying events, and owns the bulk QP/CQs. The main thread resolves registered spans/keys before publishing commands. It never exposes a concurrently mutated region table to the progress loop.

One-ticket mode reuses protocol 1. Begin records a system-scope producer release and publishes an immutable command with release ordering. The worker starts progress at begin; end waits for the command's completion. Idle waits use atomic/futex handoffs. Cancellation wakes sleepers; quiesce joins before stopping the QP and deregistering or freeing buffers.

Two-ticket mode uses protocol 2 and two distinct READY source buffers. Each ticket has its own full generation, GPU producer event, receive owner, chunk masks and completion state. Only the existing ZIP A/B buffers are used: no extra landing allocation or copy. Eligibility requires same stream and complete cross-disjointness of both sends and both full two-rank receive spans, with overflow checks. Partial/aliased/small-message cases retain finish-before-begin behavior. Timed Coll operations also retain the single-pending path.

A GPU system-release event must complete before local READY advertises a receive region. It covers prior GPU consumers before a NIC overwrite and the current outgoing producer before NIC reads. RDMA receive completions precede fresh GPU consumer launches. This fence is preserved, not inferred from UMA. Both GPU-generated/GPU-verified patterns and full-model logits exercise the actual stack.

The worker scans producer events in full generation order, dispatches both contexts on one QP, and enforces one global outstanding-write limit. Round robin is the original experimental policy. Oldest first chooses the lowest full-generation owner with remaining unposted chunks; younger chunks can fill the window once the older gather is fully posted, without waiting for its completions. Neither policy changes GPU arithmetic or kernel ordering.

## Completion and failure invariants

Each receive chunk retains WRITE WITH IMMEDIATE notification and distinct offsets. Immediate data contains 26 low generation bits and 6 chunk bits; full READY validation includes the 64-bit generation, epoch, phase/site, geometry, size and peer rank. Active owners and bounded future announcements prevent stale notifications from being interpreted as a reused region, including low-bit rollover.

Data sends have a monotonically ordered posting ledger shared across both contexts. A signaled CQ watermark retires only preceding unsignaled entries and that signaled entry; it never skips another expected signaled completion or references a released owner. Batch/gather tails always signal, including cadence 8/window 2, so a full window can always be retired. READY sends stay signaled; receive credits are replenished independently.

A worker error uses its own monotonic atomic code, independent of reusable command/completion state. `status()` observes it before subsequent calls, and abort/poison preserves the first cause. A completed earlier ticket cannot hide a later background error. The hardware regression leaves A unconsumed, confirms completed A through final transfer totals, deliberately mismatches B, requires `check()` to fail before either finish, then checks the same error from both finishes, a new begin, allGather and abort/check. Peer causes may differ, but each rank's first cause is stable.

## Producer pacing experiment

The default remains 0. Sleeping is permitted only when a producer is pending and no local READY/active gather exists. Once any receive region is offered, CQ submission/completion progress stays a tight loop. The query-cadence candidate also limits HIP event queries while another gather is active: skipping an event query never skips the CQ poll. Per-ticket query timestamps reset before command publication. No new stream, GPU kernel, buffer, precision, context, cache format, storage policy, IRQ, network or clock setting is introduced.

Counters report query count and requested pause count/interval, not an invented mutually exclusive CPU/GPU time breakdown. CPU/GPU clocks, actual process CPU and full request timings are measured independently. Clock/power correlation is a hypothesis, not proof of a thermal or package-power limit.

## Pinned runtime source ranges

Ranges refer to 6f2c542, the compiled final runtime; subsequent commits only add tools/reports.

|File|Function|Lines|
|---|---|---|
|`zig/src/families/dsv41/coll.zig`|`gatherBegin`|155–169|
|`zig/src/families/dsv41/coll.zig`|`canQueue`|171–175|
|`zig/src/families/dsv41/coll.zig`|`gatherEnd`|177–186|
|`zig/src/families/dsv41/coll.zig`|`disjointGathers`|485–494|
|`zig/src/families/dsv41/model.zig`|`fillSplit`|1132–1285|
|`zig/src/families/dsv41/model.zig`|`next`|1168–1179|
|`zig/src/families/dsv41/rdma_proxy.zig`|`gatherSubmit`|67–86|
|`zig/src/families/dsv41/rdma_proxy.zig`|`gatherFinish`|87–93|
|`zig/src/families/dsv41/rdma_proxy.zig`|`status`|133–148|
|`zig/src/families/dsv41/rdma_proxy.zig`|`poison`|150–160|
|`zig/src/families/dsv41/rdma_proxy.zig`|`failBulk`|162–167|
|`zig/src/families/dsv41/rdma_proxy.zig`|`open`|317–402|
|`zig/src/families/dsv41/rdma_bulk.zig`|`Hsa.open`|40–44|
|`zig/src/families/dsv41/rdma_bulk.zig`|`Bulk.open`|101–166|
|`zig/src/families/dsv41/rdma_bulk.zig`|`workerLoop`|175–205|
|`zig/src/families/dsv41/rdma_bulk.zig`|`failure`|211–215|
|`zig/src/families/dsv41/rdma_bulk.zig`|`submit`|239–267|
|`zig/src/families/dsv41/rdma_bulk.zig`|`finish`|268–290|
|`zig/src/families/dsv41/rdma_bulk.zig`|`begin`|360–396|
|`zig/src/families/dsv41/rdma_bulk.zig`|`end`|398–420|
|`zig/src/families/dsv41/rdma_bulk.zig`|`quiesce`|505–531|
|`zig/src/families/dsv41/rdma_bulk_queue.zig`|`start`|49–71|
|`zig/src/families/dsv41/rdma_bulk_queue.zig`|`release`|73–76|
|`zig/src/families/dsv41/rdma_bulk_queue.zig`|`retire`|102–117|
|`zig/src/families/dsv41/rdma_bulk_queue.zig`|`progress`|161–204|
|`zig/src/families/dsv41/rdma_bulk_settings.zig`|`fromEnv`|17–35|
|`zig/src/families/dsv41/rdma_bulk_settings.zig`|`validate`|36–45|
|`zig/src/families/dsv41/rdma_bulk_worker.zig`|`runQueue`|5–87|
|`zig/src/families/dsv41/rdma_nic.zig`|`postWrites`|248–258|
|`zig/src/families/dsv41/rdma_nic.zig`|`postControlAt`|263–269|
