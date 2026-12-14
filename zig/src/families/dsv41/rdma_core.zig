//! rdma_proxy's loop on the slab, GPU-free: ready, one write with immediate, peer completion, trailer check, done,
//! opportunistic send-CQ draining with TX-slot reuse gating, and batched off-critical-path RX replenishment.
const std = @import("std");
const nic = @import("rdma_nic.zig");
const wire = @import("tcp_wire.zig");
const tcp_proxy = @import("tcp_proxy.zig");

const Trace = @import("prefill_trace.zig").Trace;
const c = std.c;
const vabi = nic.vabi;
pub const Shared = tcp_proxy.Shared;

/// Default number of receive completions accumulated before flushing a batched `postRecvs()` doorbell.
pub const default_recv_batch: usize = 32;

/// run returns a failure code (0 clean stop, 1 PeerLost, 2 Timeout, 3 Mismatch, 5 verbs) after raising the abort word.
pub const Core = struct {
    shared: *Shared,
    tx: []u8, // nslot * slot_bytes
    rx: []u8,
    nslot: u32,
    slot_bytes: u64,
    nic: *nic.Nic,
    peer_rx: u64,
    peer_rkey: u32,
    epoch: [16]u8,
    stop: *std.atomic.Value(u32),
    exchanged: *std.atomic.Value(u64),
    /// no completion for this long after a write was posted: Timeout
    progress_ns: u64 = 2 * std.time.ns_per_s,
    /// a connected socket to the peer to peek at while waiting (-1: none): its end of stream is PeerLost at once
    peer_fd: c.fd_t = -1,
    /// for the log lines: this rank, and an exchange longer than this is logged (0: never)
    rank: u32 = 0,
    warn_ns: u64 = 0,
    /// diagnostics: completions seen
    sends: u64 = 0,
    recvs: u64 = 0,
    /// highest contiguously reaped send sequence number
    reaped_send: u64 = 0,
    /// receive completions awaiting a batched postRecvs() doorbell
    pending_recvs: usize = 0,
    /// flush threshold for batched RX replenishment (clamped to 1..nic.recv_batch_max)
    recv_batch: usize = default_recv_batch,
    trace: ?*Trace = null,

    const SentMeta = struct { site: u32 = 0, bytes: u64 = 0, t0: u64 = 0 };
    const DrainOutcome = union(enum) { ok: usize, stopped, fail: u32 };
    const WaitOutcome = union(enum) { ok, stopped, fail: u32 };

    fn loadReapedSend(k: *const Core) u64 {
        return @atomicLoad(u64, &k.reaped_send, .monotonic);
    }

    fn loadPendingRecvs(k: *const Core) usize {
        return @atomicLoad(usize, &k.pending_recvs, .monotonic);
    }

    pub fn run(k: *Core) u32 {
        std.debug.assert(k.nslot >= 1 and k.nslot <= tcp_proxy.max_slots);
        const batch_target = @max(@as(usize, 1), @min(k.recv_batch, nic.recv_batch_max));
        var q: u64 = 1;
        var idle_since: u64 = 0;
        var posted_send: u64 = 0;
        var reaped_slots: [tcp_proxy.max_slots]u64 = @splat(0);
        var sent_meta: [tcp_proxy.max_slots]SentMeta = @splat(.{});
        // one completion per poll: the peer's write of q + 1 may already be in, and that one belongs to the next turn
        var wc: [1]vabi.Wc = undefined;
        while (k.stop.load(.acquire) == 0) {
            const slot: usize = @intCast(q % k.nslot);
            const r = @atomicLoad(u64, &k.shared.slot[slot].ready, .acquire);
            if (r != q) {
                if (r > q) { // a generation ahead of the one expected: stale or duplicated
                    std.log.warn("collectives: rank {d} proxy expected gather {d} in slot {d} and found gather {d}", .{ k.rank, q, slot, r });
                    return k.fail(3);
                }
                if (k.loadReapedSend() < posted_send) {
                    switch (k.drainSendCq(posted_send, &reaped_slots, &sent_meta, q, 0, 0, null)) {
                        .ok => {},
                        .stopped => break,
                        .fail => |code| return code,
                    }
                }
                if (@atomicLoad(u32, &k.shared.abort, .acquire) != 0) {
                    tcp_proxy.deviceGaveUp(k.shared, k.rank, q, k.nslot, "waiting for its GPU to stage gather");
                    return k.fail(2);
                }
                tcp_proxy.idleWait(&idle_since);
                continue;
            }
            idle_since = 0;
            const bytes: u64 = k.shared.slot[slot].bytes;
            const site: u32 = @truncate(k.shared.slot[slot].site);
            if (nic.wireLen(bytes) > k.slot_bytes) {
                std.log.warn("collectives: rank {d} proxy: gather {d} says {d} bytes, more than a slot carries ({d})", .{ k.rank, q, bytes, nic.capacity(k.slot_bytes) });
                return k.fail(3);
            }
            if (k.trace) |tr| tr.record(.rdma_ready_seen, tr.global(q), site, bytes, 0);
            const t0 = wire.monotonicNs();
            // Defensive belt-and-suspenders guard: the pre-done gate on iteration q - 1 already establishes
            // reaped_send >= q - nslot for GPU callers, so this single predictable check protects TX[slot] even if
            // a caller stages early.
            if (q > k.nslot and k.loadReapedSend() < q - k.nslot) {
                switch (k.waitReapedSend(q - k.nslot, posted_send, &reaped_slots, &sent_meta, q, site, bytes, t0)) {
                    .ok => {},
                    .stopped => break,
                    .fail => |code| return code,
                }
            }
            const base: usize = slot * @as(usize, @intCast(k.slot_bytes));
            const at: usize = @intCast(nic.trailerAt(bytes));
            const trailer: *nic.Trailer = @ptrCast(@alignCast(k.tx[base + at ..].ptr));
            trailer.* = .{ .magic = nic.trailer_magic, .epoch = k.epoch, .q = q, .bytes = bytes, .site = site, .rank = k.rank };
            const len: usize = @intCast(nic.wireLen(bytes));
            sent_meta[slot] = .{ .site = site, .bytes = bytes, .t0 = t0 };
            k.nic.postWrite(k.tx[base..][0..len], k.peer_rx + base, k.peer_rkey, q) catch {
                if (k.stop.load(.acquire) != 0) break;
                k.logExchange(q, site, bytes, t0, "ibv_post_send failed");
                return k.fail(5);
            };
            posted_send = q;
            if (k.trace) |tr| tr.record(.rdma_posted, tr.global(q), site, bytes, 0);
            switch (k.completions(q, site, bytes, len, t0, &wc, posted_send, &reaped_slots, &sent_meta)) {
                .ok => {},
                .stopped => break,
                .fail => |code| return code,
            }
            const got: *const nic.Trailer = @ptrCast(@alignCast(k.rx[base + at ..].ptr));
            if (got.magic != nic.trailer_magic or !std.mem.eql(u8, &got.epoch, &k.epoch) or got.q != q or got.bytes != bytes or got.site != site or got.rank != 1 - k.rank) {
                std.log.warn("collectives: rank {d} proxy trailer mismatch at gather {d}: this rank's site {d}/{d} bytes {d}, the peer's (rank {d}) gather {d} site {d}/{d} bytes {d}{s}", .{
                    k.rank, q, site >> 16, site & 0xffff, bytes, got.rank, got.q, got.site >> 16, got.site & 0xffff, got.bytes,
                    if (got.magic != nic.trailer_magic or !std.mem.eql(u8, &got.epoch, &k.epoch)) "; magic or epoch differs" else "",
                });
                return k.fail(3);
            }
            // Publishing done[slot] = q unlocks GPU coll.collect(q) and allows coll.stage(q + 1) to write
            // TX[(q + 1) % nslot] immediately (coll.stage checks only consumed[(q + 1) % nslot]). Gate done on
            // reaped_send >= q + 1 - nslot so TX[(q + 1) % nslot] is never overwritten while still in flight.
            if (q >= k.nslot and k.loadReapedSend() < q + 1 - k.nslot) {
                switch (k.waitReapedSend(q + 1 - k.nslot, posted_send, &reaped_slots, &sent_meta, q, site, bytes, t0)) {
                    .ok => {},
                    .stopped => break,
                    .fail => |code| return code,
                }
            }
            if (k.warn_ns > 0 and wire.monotonicNs() -| t0 > k.warn_ns) k.logExchange(q, site, bytes, t0, "done (this rank's coll.collect waited for it)");
            if (k.trace) |tr| tr.record(.rdma_done, tr.global(q), site, bytes, 0);
            @atomicStore(u64, &k.shared.slot[slot].done, q, .release);
            _ = k.exchanged.fetchAdd(1, .monotonic);
            // Off the critical path (GPU is already awake): replenish RX ring in batches and opportunistically drain cq_send.
            const pending = k.loadPendingRecvs();
            if (pending >= batch_target) {
                k.nic.postRecvs(pending) catch {
                    if (k.stop.load(.acquire) != 0) break;
                    k.logExchange(q, site, bytes, t0, "ibv_post_recv failed");
                    return k.fail(5);
                };
                @atomicStore(usize, &k.pending_recvs, 0, .release);
            }
            if (k.loadReapedSend() < posted_send) {
                switch (k.drainSendCq(posted_send, &reaped_slots, &sent_meta, q, site, bytes, t0)) {
                    .ok => {},
                    .stopped => break,
                    .fail => |code| return code,
                }
            }
            q += 1;
        }
        k.drainSendOnStop(posted_send, &reaped_slots, &sent_meta);
        return 0;
    }

    /// Opportunistically drain all ready send completions, advancing `reaped_send` contiguously.
    fn drainSendCq(
        k: *Core,
        posted_send: u64,
        reaped_slots: *[tcp_proxy.max_slots]u64,
        sent_meta: *const [tcp_proxy.max_slots]SentMeta,
        cur_q: u64,
        cur_site: u32,
        cur_bytes: u64,
        t0: ?u64,
    ) DrainOutcome {
        if (k.loadReapedSend() >= posted_send) return .{ .ok = 0 };
        var swc: [tcp_proxy.max_slots]vabi.Wc = undefined;
        const n = k.nic.poll(k.nic.cq_send, &swc);
        if (n < 0) {
            if (k.stop.load(.acquire) != 0) return .stopped;
            return .{ .fail = k.fail(5) };
        }
        if (n == 0) return .{ .ok = 0 };
        const count: usize = @intCast(n);
        for (swc[0..count]) |w| {
            if (w.status != vabi.wc_success) {
                if (k.stop.load(.acquire) != 0) return .stopped;
                if (w.wr_id > 0 and w.wr_id <= posted_send) {
                    const sm = sent_meta[@intCast(w.wr_id % k.nslot)];
                    k.logExchange(w.wr_id, sm.site, sm.bytes, sm.t0, k.nic.statusText(w.status));
                } else {
                    k.logExchange(cur_q, cur_site, cur_bytes, t0 orelse wire.monotonicNs(), k.nic.statusText(w.status));
                }
                return .{ .fail = k.fail(nic.statusCode(w.status)) };
            }
            @atomicStore(u64, &k.sends, @atomicLoad(u64, &k.sends, .monotonic) + 1, .release);
            k.recordReapedSend(w.wr_id, posted_send, reaped_slots, sent_meta);
        }
        return .{ .ok = count };
    }

    /// Final non-blocking drain of already-completed sends on clean stop (ignores flush errors from shutdown `toErr`).
    fn drainSendOnStop(
        k: *Core,
        posted_send: u64,
        reaped_slots: *[tcp_proxy.max_slots]u64,
        sent_meta: *const [tcp_proxy.max_slots]SentMeta,
    ) void {
        if (k.loadReapedSend() >= posted_send) return;
        var swc: [tcp_proxy.max_slots]vabi.Wc = undefined;
        const n = k.nic.poll(k.nic.cq_send, &swc);
        if (n <= 0) return;
        for (swc[0..@intCast(n)]) |w| {
            if (w.status != vabi.wc_success) break;
            @atomicStore(u64, &k.sends, @atomicLoad(u64, &k.sends, .monotonic) + 1, .release);
            k.recordReapedSend(w.wr_id, posted_send, reaped_slots, sent_meta);
        }
    }

    fn recordReapedSend(
        k: *Core,
        wr_id: u64,
        posted_send: u64,
        reaped_slots: *[tcp_proxy.max_slots]u64,
        sent_meta: *const [tcp_proxy.max_slots]SentMeta,
    ) void {
        var reaped = k.loadReapedSend();
        if (wr_id <= reaped or wr_id > posted_send) return;
        const s: usize = @intCast(wr_id % k.nslot);
        reaped_slots[s] = wr_id;
        while (reaped < posted_send and reaped_slots[@intCast((reaped + 1) % k.nslot)] == reaped + 1) {
            reaped += 1;
        }
        @atomicStore(u64, &k.reaped_send, reaped, .release);
        if (k.trace) |tr| {
            const sm = sent_meta[s];
            tr.record(.rdma_send_done, tr.global(wr_id), sm.site, sm.bytes, 0);
        }
    }

    /// Wait until `reaped_send >= target` so a TX slot is never overwritten while still in flight on the HCA.
    fn waitReapedSend(
        k: *Core,
        target: u64,
        posted_send: u64,
        reaped_slots: *[tcp_proxy.max_slots]u64,
        sent_meta: *const [tcp_proxy.max_slots]SentMeta,
        q: u64,
        site: u32,
        bytes: u64,
        t0: u64,
    ) WaitOutcome {
        var last = wire.monotonicNs();
        var spins: u32 = 0;
        while (k.loadReapedSend() < target) {
            switch (k.drainSendCq(posted_send, reaped_slots, sent_meta, q, site, bytes, t0)) {
                .ok => |drained| if (drained > 0) {
                    last = wire.monotonicNs();
                },
                .stopped => return .stopped,
                .fail => |code| return .{ .fail = code },
            }
            if (k.loadReapedSend() >= target) break;
            if (k.stop.load(.acquire) != 0) return .stopped;
            if (@atomicLoad(u32, &k.shared.abort, .acquire) != 0) {
                tcp_proxy.deviceGaveUp(k.shared, k.rank, q, k.nslot, "waiting for send completions before TX reuse of gather");
                return .{ .fail = k.fail(2) };
            }
            spins +%= 1;
            if (spins % 256 == 0) {
                const now = wire.monotonicNs();
                if (now -| last > k.progress_ns) {
                    k.logExchange(q, site, bytes, t0, "no send completion within the progress deadline (Timeout)");
                    return .{ .fail = k.fail(2) };
                }
                if (k.peer_fd >= 0 and spins % 4096 == 0 and peerGone(k.peer_fd)) {
                    k.logExchange(q, site, bytes, t0, "the peer closed its control socket (PeerLost)");
                    return .{ .fail = k.fail(1) };
                }
            }
            std.atomic.spinLoopHint();
        }
        return .ok;
    }

    /// Wait for the peer's write of gather `q` (`have_recv`), draining `cq_send` opportunistically on every poll iteration.
    fn completions(
        k: *Core,
        q: u64,
        site: u32,
        bytes: u64,
        len: usize,
        t0: u64,
        wc: *[1]vabi.Wc,
        posted_send: u64,
        reaped_slots: *[tcp_proxy.max_slots]u64,
        sent_meta: *const [tcp_proxy.max_slots]SentMeta,
    ) WaitOutcome {
        var last = t0;
        var spins: u32 = 0;
        while (true) {
            const n = k.nic.poll(k.nic.cq_recv, wc);
            if (n < 0) {
                if (k.stop.load(.acquire) != 0) return .stopped;
                return .{ .fail = k.fail(5) };
            }
            for (wc[0..@intCast(n)]) |w| {
                if (w.status != vabi.wc_success) {
                    if (k.stop.load(.acquire) != 0) return .stopped;
                    k.logExchange(q, site, bytes, t0, k.nic.statusText(w.status));
                    return .{ .fail = k.fail(nic.statusCode(w.status)) };
                }
                @atomicStore(u64, &k.recvs, @atomicLoad(u64, &k.recvs, .monotonic) + 1, .release);
                @atomicStore(usize, &k.pending_recvs, k.loadPendingRecvs() + 1, .release);
                if (w.opcode != nic.wc_recv_rdma_with_imm or (w.wc_flags & vabi.wc_with_imm) == 0 or w.imm_data != nic.immediate(q) or w.byte_len != len) {
                    std.log.warn("collectives: rank {d} proxy: the peer's write for gather {d} ({s} layer {d}, {d} bytes) carries imm {d} and {d} bytes (expected {d} and {d})", .{
                        k.rank, q, tcp_proxy.phaseName(site), site & 0xffff, bytes, std.mem.bigToNative(u32, w.imm_data), w.byte_len, @as(u32, @truncate(q)), len,
                    });
                    return .{ .fail = k.fail(3) };
                }
                if (k.trace) |tr| tr.record(.rdma_recv_done, tr.global(q), site, bytes, 0);
                return .ok;
            }
            if (k.loadReapedSend() < posted_send) {
                switch (k.drainSendCq(posted_send, reaped_slots, sent_meta, q, site, bytes, t0)) {
                    .ok => |drained| if (drained > 0) {
                        last = wire.monotonicNs();
                    },
                    .stopped => return .stopped,
                    .fail => |code| return .{ .fail = code },
                }
            }
            if (k.stop.load(.acquire) != 0) return .stopped;
            if (@atomicLoad(u32, &k.shared.abort, .acquire) != 0) {
                tcp_proxy.deviceGaveUp(k.shared, k.rank, q, k.nslot, "waiting for the completions of gather");
                return .{ .fail = k.fail(2) };
            }
            spins +%= 1;
            if (spins % 256 == 0) {
                const now = wire.monotonicNs();
                if (now -| last > k.progress_ns) {
                    k.logExchange(q, site, bytes, t0, if (k.loadReapedSend() >= q) "no write from the peer within the progress deadline (Timeout)" else "no send completion within the progress deadline (Timeout)");
                    return .{ .fail = k.fail(2) };
                }
                if (k.peer_fd >= 0 and spins % 4096 == 0 and peerGone(k.peer_fd)) {
                    k.logExchange(q, site, bytes, t0, "the peer closed its control socket (PeerLost)");
                    return .{ .fail = k.fail(1) };
                }
            }
            std.atomic.spinLoopHint();
        }
    }

    fn fail(k: *Core, code: u32) u32 {
        tcp_proxy.raiseAbort(k.shared);
        return code;
    }

    fn logExchange(k: *const Core, q: u64, site: u32, bytes: u64, t0: u64, outcome: []const u8) void {
        std.log.warn("collectives: rank {d} rdma proxy exchange of gather {d} ({s} layer {d}, {d} bytes) after {d} ms: {s}", .{
            k.rank, q, tcp_proxy.phaseName(site), site & 0xffff, bytes, (wire.monotonicNs() -| t0) / std.time.ns_per_ms, outcome,
        });
    }
};

/// True when the peer's end of `fd` is closed (a read would return end of stream); data or nothing to read: alive.
fn peerGone(fd: c.fd_t) bool {
    var b: [1]u8 = undefined;
    const r = c.recv(fd, &b, 1, c.MSG.PEEK | c.MSG.DONTWAIT);
    if (r > 0) return false;
    if (r == 0) return true;
    return switch (c.errno(r)) {
        .AGAIN, .INTR => false,
        else => true,
    };
}
