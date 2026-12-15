//! GPU-free bulk protocol. READY protects a whole receive region; chunks have distinct offsets.
//! One gather per channel, multiple signaled RDMA WRs in flight, independent send/receive progress.
const std = @import("std");
const nic = @import("rdma_nic.zig");
const wire = @import("tcp_wire.zig");
const abi = nic.vabi;
pub const max_chunks = 64;
pub const receive_depth = 256;
pub const control_bytes = 128;
pub const peer_check_ns = 100 * std.time.ns_per_us;
const control_id: u64 = 1 << 63;
const magic: u64 = 0x314b4c5542465453;
pub const Error = error{ Mismatch, Timeout, PeerLost, Aborted, VerbsFailed } || nic.Error;

pub const Ready = extern struct {
    magic: u64 = magic,
    epoch: [16]u8,
    seq: u64,
    bytes: u64,
    chunk: u64,
    address: u64,
    site: u32,
    rank: u32,
    rkey: u32,
    chunks: u32,
    reserved: [56]u8 = @splat(0),
};

pub fn chunksFor(bytes: usize, preferred: usize) struct { chunk: usize, n: usize } {
    std.debug.assert(preferred > 0);
    const chunk = @max(preferred, std.mem.alignForward(usize, bytes / max_chunks + @intFromBool(bytes % max_chunks != 0), 4096));
    return .{ .chunk = chunk, .n = bytes / chunk + @intFromBool(bytes % chunk != 0) };
}

pub fn immediate(seq: u64, part: usize) u32 {
    return std.mem.nativeToBig(u32, (@as(u32, @truncate(seq)) << 6) | @as(u32, @intCast(part)));
}

pub fn validate(local: Ready, peer: Ready) Error!void {
    if (peer.magic != magic or !std.mem.eql(u8, &local.epoch, &peer.epoch) or peer.seq != local.seq or
        peer.bytes != local.bytes or peer.chunk != local.chunk or peer.site != local.site or
        peer.rank != 1 - local.rank or peer.chunks != local.chunks or
        (peer.bytes != 0 and peer.address == 0)) return error.Mismatch;
}

pub const Core = struct {
    nic: *nic.Nic,
    control_tx: []u8,
    control_rx: []u8,
    epoch: [16]u8,
    rank: u32,
    window: usize = 4,
    signal_every: usize = 1,
    signaled: u64 = 0,
    peer_fd: std.c.fd_t = -1,
    progress_ns: u64 = 10 * std.time.ns_per_s,
    arrival_ns: u64 = 40 * std.time.ns_per_s,
    stop: std.atomic.Value(bool) = .init(false),
    local: Ready = undefined,
    peer: ?Ready = null,
    future: ?Ready = null,
    next: usize = 0,
    sent: u64 = 0,
    received: u64 = 0,
    send_count: usize = 0,
    receive_count: usize = 0,
    outstanding: usize = 0,
    control_done: bool = false,
    started: u64 = 0,
    last_progress: u64 = 0,
    doorbells: u64 = 0,
    peer_checks: u64 = 0,
    next_peer_check: u64 = 0,

    pub fn begin(k: *Core, seq: u64, site: u32, bytes: usize, chunk: usize, address: u64, rkey: u32) Error!void {
        if (seq == 0 or k.window < 1 or k.window > 8 or (k.signal_every != 1 and k.signal_every != 4 and k.signal_every != 8) or chunk == 0 or
            bytes / chunk + @intFromBool(bytes % chunk != 0) > max_chunks or
            k.control_tx.len < control_bytes or k.control_rx.len < receive_depth * control_bytes) return error.BadSetting;
        if (k.stop.load(.acquire)) return error.Aborted;
        k.local = .{ .epoch = k.epoch, .seq = seq, .site = site, .bytes = bytes, .chunk = chunk, .address = address, .rkey = rkey, .rank = k.rank, .chunks = @intCast(bytes / chunk + @intFromBool(bytes % chunk != 0)) };
        k.peer = null;
        if (k.future) |peer| {
            try validate(k.local, peer);
            k.peer = peer;
            k.future = null;
        }
        k.next = 0;
        k.sent = 0;
        k.signaled = 0;
        k.received = 0;
        k.send_count = 0;
        k.receive_count = 0;
        k.outstanding = 0;
        k.control_done = false;
        k.started = wire.monotonicNs();
        k.last_progress = k.started;
        k.next_peer_check = k.started;
        @memcpy(k.control_tx[0..control_bytes], std.mem.asBytes(&k.local));
        try k.nic.postControl(control_bytes, control_id);
    }

    pub fn done(k: *const Core) bool {
        return k.peer != null and k.control_done and k.send_count == k.local.chunks and k.receive_count == k.local.chunks;
    }

    /// Poll before posting, so neither a late local GPU nor a full send window starves incoming notifications.
    pub fn progress(k: *Core, ready_chunks: usize, tx: u64, lkey: u32) Error!void {
        if (k.stop.load(.acquire)) return error.Aborted;
        try k.poll();
        if (k.peer) |peer| {
            var writes: [8]nic.Nic.Write = undefined;
            const n = @min(@min(ready_chunks, k.local.chunks) -| k.next, k.window - k.outstanding);
            for (writes[0..n], 0..) |*w, i| {
                const part = k.next + i;
                const off = part * k.local.chunk;
                const len = @min(k.local.chunk, k.local.bytes - off);
                // Always signal the batch tail, even when window < signal_every, and gather tail.
                const signal = (part + 1) % k.signal_every == 0 or i + 1 == n or part + 1 == k.local.chunks;
                if (signal) k.signaled |= @as(u64, 1) << @as(u6, @intCast(part));
                w.* = .{ .signaled = signal, .address = tx + off, .len = @intCast(len), .lkey = lkey, .remote = peer.address + off, .rkey = peer.rkey, .id = part + 1, .imm = immediate(k.local.seq, part) };
            }
            if (n > 0) {
                try k.nic.postWrites(writes[0..n]);
                k.next += n;
                k.outstanding += n;
                k.doorbells += 1;
                k.last_progress = wire.monotonicNs();
            }
        }
        const now = wire.monotonicNs();
        if (k.peer == null) {
            if (now -| k.started > k.arrival_ns) return error.Timeout;
        } else if (k.outstanding > 0 or k.next == k.local.chunks) {
            if (!k.done() and now -| k.last_progress > k.progress_ns) return error.Timeout;
        }
        try k.checkPeer(now);
    }

    /// CQ progress stays in userspace; the existing TCP socket is only a bounded-rate health check.
    /// Atomic cancellation is still checked every iteration and CQ errors still fail immediately.
    pub fn checkPeer(k: *Core, now: u64) Error!void {
        if (k.peer_fd < 0 or now < k.next_peer_check) return;
        k.next_peer_check = now +| peer_check_ns;
        k.peer_checks += 1;
        if (peerGone(k.peer_fd)) return error.PeerLost;
    }

    fn poll(k: *Core) Error!void {
        var wc: [16]abi.Wc = undefined;
        var n = k.nic.poll(k.nic.cq_send, &wc);
        if (n < 0) return error.VerbsFailed;
        for (wc[0..@intCast(n)]) |w| {
            if (w.status != abi.wc_success) return error.VerbsFailed;
            if (w.wr_id == control_id) {
                if (k.control_done) return error.Mismatch;
                k.control_done = true;
            } else {
                const watermark: usize = @intCast(w.wr_id);
                if (watermark <= k.send_count or watermark > k.next or watermark - k.send_count > k.outstanding) return error.Mismatch;
                if (k.signaled & (@as(u64, 1) << @as(u6, @intCast(watermark - 1))) == 0) return error.Mismatch;
                const previous = k.send_count;
                for (previous..watermark) |part| {
                    const bit = @as(u64, 1) << @as(u6, @intCast(part));
                    if (k.sent & bit != 0 or (part + 1 != watermark and k.signaled & bit != 0)) return error.Mismatch;
                    k.sent |= bit;
                }
                k.send_count = watermark;
                k.outstanding -= watermark - previous;
            }
            k.last_progress = wire.monotonicNs();
        }
        n = k.nic.poll(k.nic.cq_recv, &wc);
        if (n < 0) return error.VerbsFailed;
        for (wc[0..@intCast(n)]) |w| {
            if (w.status != abi.wc_success or w.wr_id >= receive_depth) return error.VerbsFailed;
            if (w.opcode == 128) { // IBV_WC_RECV (SEND metadata)
                if (w.byte_len != control_bytes) return error.Mismatch;
                var peer: Ready = undefined;
                const off: usize = @intCast(w.wr_id * control_bytes);
                @memcpy(std.mem.asBytes(&peer), k.control_rx[off..][0..control_bytes]);
                if (peer.seq == k.local.seq) {
                    if (k.peer != null) return error.Mismatch;
                    try validate(k.local, peer);
                    k.peer = peer;
                } else if (peer.seq == k.local.seq + 1 and k.future == null and k.receive_count == k.local.chunks and
                    peer.magic == magic and peer.rank == 1 - k.rank and std.mem.eql(u8, &peer.epoch, &k.epoch))
                {
                    k.future = peer; // the faster rank may already be ready for its next gather
                } else return error.Mismatch;
            } else if (w.opcode == nic.wc_recv_rdma_with_imm and w.wc_flags & abi.wc_with_imm != 0) {
                if (k.peer == null) return error.Mismatch;
                const raw = std.mem.bigToNative(u32, w.imm_data);
                const part = raw & 63;
                if (part >= k.local.chunks or w.imm_data != immediate(k.local.seq, part)) return error.Mismatch;
                const off = @as(u64, part) * k.local.chunk;
                if (w.byte_len != @min(k.local.chunk, k.local.bytes - off)) return error.Mismatch;
                const bit = @as(u64, 1) << @as(u6, @intCast(part));
                if (k.received & bit != 0) return error.Mismatch;
                k.received |= bit;
                k.receive_count += 1;
            } else return error.Mismatch;
            try k.nic.postRecvId(w.wr_id);
            k.last_progress = wire.monotonicNs();
        }
    }
};

pub fn peerGone(fd: std.c.fd_t) bool {
    var b: [1]u8 = undefined;
    const n = std.c.recv(fd, &b, 1, std.c.MSG.PEEK | std.c.MSG.DONTWAIT);
    if (n > 0) return false;
    if (n == 0) return true;
    return std.c.errno(n) != .AGAIN and std.c.errno(n) != .INTR;
}

comptime {
    std.debug.assert(@sizeOf(Ready) == control_bytes);
}

test "bulk chunking is bounded and immediate preserves chunk across sequence rollover" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 0), chunksFor(0, 4 << 20).n);
    for ([_]usize{ 1, 4095, 4096, 4097, 4 << 20, (4 << 20) + 1, 80 << 20, 1 << 30 }) |n| {
        const ch = chunksFor(n, 4 << 20);
        try t.expect(ch.n >= 1 and ch.n <= max_chunks and ch.chunk * ch.n >= n);
    }
    try t.expectEqual(immediate(1, 63), immediate(1 + (1 << 26), 63));
    try t.expect(immediate(1, 0) != immediate(1, 1));
}

test "bulk READY rejects wrong epoch rank site size or generation" {
    const t = std.testing;
    const a: Ready = .{ .epoch = @splat(3), .seq = 9, .bytes = 4097, .chunk = 4096, .address = 4096, .site = 4, .rank = 0, .rkey = 0, .chunks = 2 };
    var b = a;
    b.rank = 1;
    try validate(a, b);
    b.seq += 1;
    try t.expectError(error.Mismatch, validate(a, b));
    b = a;
    b.rank = 1;
    b.bytes += 1;
    try t.expectError(error.Mismatch, validate(a, b));
    b = a;
    b.rank = 1;
    b.site += 1;
    try t.expectError(error.Mismatch, validate(a, b));
    b = a;
    b.rank = 1;
    b.epoch[0] += 1;
    try t.expectError(error.Mismatch, validate(a, b));
}

test "bulk control health checks are bounded-rate and see a closed peer at the next interval" {
    var pair: [2]std.c.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &pair));
    defer _ = std.c.close(pair[0]);
    var k: Core = .{ .nic = undefined, .control_tx = &.{}, .control_rx = &.{}, .epoch = @splat(0), .rank = 0, .peer_fd = pair[0] };
    try k.checkPeer(1000);
    try std.testing.expectEqual(@as(u64, 1), k.peer_checks);
    _ = std.c.close(pair[1]);
    try k.checkPeer(1000 + peer_check_ns - 1);
    try std.testing.expectEqual(@as(u64, 1), k.peer_checks);
    try std.testing.expectError(error.PeerLost, k.checkPeer(1000 + peer_check_ns));
    try std.testing.expectEqual(@as(u64, 2), k.peer_checks);
    k.peer_fd = -1;
    try k.checkPeer(std.math.maxInt(u64));
    try std.testing.expectEqual(@as(u64, 2), k.peer_checks);
}
