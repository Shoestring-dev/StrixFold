# Cold-prefill measurement

Use `prefill_bench.py --prepare --inputs DIR --sizes 4096,8192,16384` to create
deterministic, exact-length token arrays through the server's tokenizer. Set `--url`
to the isolated test server. Then use the same arrays for every candidate:

```sh
python3 tools/dsv41-hip/prefill_bench.py --url http://127.0.0.1:8181 \
  --inputs inputs --sizes 4096,8192,16384 --reps 3 --label baseline --output baseline.jsonl
```

Preparation takes the first N IDs of a rendered record-ingestion prompt. This is a
raw completion workload, and does not preserve the final chat-template suffix.
It measures sequential ingestion; qualify representative chat and vision separately.

Run with both prompt-cache tiers disabled in an isolated configuration when reusing
identical arrays for cold samples. This does not qualify cache-enabled performance.
Never delete production caches. A cold suite stops if any sample reuses prompt tokens.

The client records both uncached tokens / engine prefill seconds and uncached tokens /
client TTFT. Engine duration comes from the existing metrics counter delta, attributed
only when exactly one request completes, and checked against the response's own timer.
Other traffic invalidates the sample. Gauge retirement after SSE is allowed to finish.
The result also records usage, token hash, decode time, and response runtime metadata.
Record the configuration, binary/kit identity, hardware samples and storage-cache state
alongside the JSONL. OS page-cache warmth is distinct from prompt-cache reuse.

## RDMA transport visibility

`COLL_STATS=1` in a serving configuration enables `TF_COLL_STATS=1` on RDMA ranks.
At clean close, each rank logs host-submitted calls, payload bytes and largest payload
by phase and path (`rdma` or `tcp_fallback`). Default is off. These are attempted host
submissions after successful enqueue, not completed transfers or graph replay counts.
The diagnostic does not add device synchronization, change slot sizes or wire ordering.

Slot capacity excludes a 64-byte trailer and payload alignment. With 5120 hidden
columns and fp32 partials, 1024 rows carry 20 MiB per attention/MoE gather. A 4352 KiB
slot therefore sends those calls through the existing TCP fallback. Larger slots use
more registered pinned memory; measure throughput before adopting them. Removing a
fallback is not evidence of a throughput gain when ZIP already hides communication.

`--profile 2` currently disables ZIP and runs sequential halves. Use timestamp-only
kernel/copy traces to investigate the active ZIP pipeline, and compare trace overhead
against untraced runs. Treat waits inside kernels separately from useful computation.

Host checks for this client: `python3 -m unittest discover -s tools/dsv41-hip -p test_prefill_bench.py`.

## HIP/RDMA allocation probe

`rdma_memory_probe.hip` is a standalone two-node correctness/capability probe for
the Strix Halo pair. Build with the installed ROCm and rdma-core development files:

```sh
hipcc --offload-arch=gfx1151 -O2 -std=c++17 \
  tools/dsv41-hip/rdma_memory_probe.hip -libverbs -lhsa-runtime64 -o rdma-memory-probe
```

Run it only with both models unloaded and the production GPU locks held. Copy the
binary to both hosts and launch rank 0 on Vivian and rank 1 on Andromeda, under
independent bounded timeouts, with arguments `RANK RDMA_DEVICE CONTROL_PORT`.
The isolated test uses master IP 10.44.0.1, GID index 3, MTU negotiated from the
ports, and a separate control port such as 29840. It changes no device settings.

It compares ordinary host staging, coherent mapped HIP slabs with GPU copies,
direct GPU access to those slabs, registered aligned host memory, managed memory,
plain device-pointer registration, and HSA DMA-BUF export of device allocations.
Each successful mode transfers 64 B through 20 MiB in both directions using RC
WRITE WITH IMMEDIATE. A GPU generates each varying pattern and checks every
received word. A control barrier protects RX reuse after peer GPU consumption.

JSON lines record capability queries, registration success/errors, allocation
and registration time, RDMA and end-to-end latency/bandwidth, CPU time, and
synchronization/stage/consume wall times. Those last timers overlap and include
pattern generation or verification; they are not isolated copy engine durations.
The post-consumption TCP reuse barrier is excluded from end-to-end time, while
process CPU time includes it. Mode order is fixed; repeat runs before making a
robust performance claim. These are microbenchmark results, not inference gains.

Passing new-kernel GPU reads after host-observed NIC completion does not qualify
persistent-kernel cache visibility, graphs, migration under pressure, or every
model allocation. An engine direct path still needs allocation-boundary export,
rkey exchange/cache, ownership, acquire/release visibility and deregistration
before free. Plain `ibv_reg_mr(hipMalloc)` and explicit DMA-BUF registration are
different capabilities; never infer one from the other or from shared DRAM.
