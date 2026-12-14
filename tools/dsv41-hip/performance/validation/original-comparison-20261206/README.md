# Original-to-current validation, 2026-12-06

Raw counter increases are retained in `original-comparison-resource-overview-20261206.json`.
All 24 host windows have responder CQ/flush increments over startup, requests and shutdown.
The 72 sample intervals with changes are within 0.5 seconds of a response completion;
none brackets any recorded prefill, including warmups. Sampling is 1 second and
cross-host wall-clock alignment is approximate, so exact error timestamps and
causality are not established. Measured request interiors have zero deltas.
No RDMA retransmission/retry/discard/timeout/ICRC deltas were found in the
full-window counter selection. This is not a claim of zero TCP retransmissions.

`Nic.toErr/stopQp` (`zig/src/families/dsv41/rdma_nic.zig:201–214`) moves the QP to
ERR and destroys it; 256 receives remain posted during normal operation.
`Bulk.quiesce` (`rdma_bulk.zig:518–530`) uses that close path. This provides a
consistent shutdown explanation. NVIDIA's [MLNX_EN 24.01 notes, issue 1264359](https://docs.nvidia.com/nvidia-mlnx-en-documentation-v24-01-0-3-3-1.pdf)
describe unused receive WQEs raising `resp_cqe_error` in RDMA-CM perftest.
That specific documented behavior does not prove every application CQ error benign.
Both the original coarse overlap calculation and refined prefill/end-boundary
analysis are retained; the 1 second intervals can overlap a response tail.

Minimum sampled system MemAvailable is 12.382 GiB. Full-window OS-global deltas
are 1,956 swap-in and 8,213 swap-out pages across both hosts and all windows;
these include startup/recovery and are not attributed exclusively to inference.
Do not add VRAM and GTT counters as independent memory pools. Memory allocation
savings against an unshared larger-batch design are not a demonstrated reduction
versus original production's smaller batches.

The kernel review covers visible logs since 2026-12-06 09:14 UTC: both reads
succeeded without permission warnings and no matching GPU/aperture/OOM/mlx5
failure signatures. The control check receipt records 49 unit checks,
4 standalone Engram tests, mocked lifecycle/configuration, shell syntax,
source/evidence verification and whitespace checks, all successful.

Configuration preparation only verified/copied new separate 7c mode files.
Original config SHA256 remains 12cd2ca91827dc2a039bd9675365f48be95a16506285785cda13d04c3132c315.
DMA-off SHA256: 221fab2d372148d63e79b000b5da49c7959fc7c4512f745f971661a89f48db1e.
DMA-on SHA256: e20be5599c25089bb5fea5cb727b5a729d09f7722e9b1767060b002598bbe6d0.
The final delivered-source/native/config/recovery audit runs after Git/SCP
synchronization; its receipt includes the actual delivered Git HEAD and remains
outside Git at `~/tfp/prefill-optimization/results/original-comparison-final-audit-20261206.json`.
No activation, source reset, original deployment/config write, cache purge,
model/table write, package/network/kernel change or Vivian build was performed.
