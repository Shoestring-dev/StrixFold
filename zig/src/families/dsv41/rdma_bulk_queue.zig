//! Protocol 2: two independently owned gathers, one QP/CQ owner and one global write window.
const std = @import("std");
const nic = @import("rdma_nic.zig");
const p = @import("rdma_bulk_core.zig");
const clock = @import("tcp_wire.zig").monotonicNs;
const abi = nic.vabi;
const prompt_index_phase: u32 = @backingInt(@import("coll.zig").Phase.prompt_index);
const control_bit: u64 = 1 << 63;
const version: [56]u8 = .{2} ++ @as([55]u8, @splat(0));

pub const max_slots: usize = 3;
pub const Schedule = enum { round_robin, oldest_first };

pub const Slot = struct {
    active: bool = false,
    local: p.Ready = undefined,
    peer: ?p.Ready = null,
    tx: u64 = 0,
    lkey: u32 = 0,
    next: usize = 0,
    ready_chunks: usize = 0,
    sent: u64 = 0,
    received: u64 = 0,
    send_count: usize = 0,
    receive_count: usize = 0,
    control_done: bool = false,
    started: u64 = 0,
    last_progress: u64 = 0,

    pub fn done(s: *const Slot) bool {
        return s.active and s.peer != null and s.control_done and s.send_count == s.local.chunks and s.receive_count == s.local.chunks;
    }
};

const Entry = struct { serial: u64 = 0, slot: usize = 0, part: usize = 0, signaled: bool = false };

pub const Queue = struct {
    health: *p.Core,
    slots: [max_slots]Slot = @splat(.{}),
    future: [max_slots]?p.Ready = @splat(null),
    capacity: usize = 2,
    last_seq: u64 = 0,
    serial: u64 = 0,
    retired: u64 = 0,
    outstanding: usize = 0,
    ledger: [64]Entry = @splat(.{}),
    cursor: usize = 0,
    schedule: Schedule = .round_robin,
    signal_every: usize = 1,
    doorbells: u64 = 0,
    completions: u64 = 0,

    pub fn start(q: *Queue, index: usize, seq: u64, site: u32, bytes: usize, chunk: usize, rx: u64, rkey: u32, tx: u64, lkey: u32) !void {
        const cap: usize = @min(q.capacity, max_slots);
        if (cap == 0 or index >= cap or q.slots[index].active or seq == 0 or seq != q.last_seq + 1 or chunk == 0 or
            q.health.control_tx.len < cap * p.control_bytes or q.health.window == 0 or q.health.window > 8 or
            (q.signal_every != 1 and q.signal_every != 4 and q.signal_every != 8)) return error.BadSetting;
        if (q.health.stop.load(.acquire)) return error.Aborted;
        const chunks = bytes / chunk + @intFromBool(bytes % chunk != 0);
        if (chunks > p.max_chunks) return error.BadSetting;
        const now = clock();
        const s = &q.slots[index];
        s.* = .{ .active = true, .local = .{ .epoch = q.health.epoch, .rank = q.health.rank, .seq = seq, .site = site, .bytes = bytes, .chunk = chunk, .chunks = @intCast(chunks), .address = rx, .rkey = rkey, .reserved = version }, .tx = tx, .lkey = lkey, .ready_chunks = chunks, .started = now, .last_progress = now };
        for (&q.future) |*f| if (f.*) |peer| {
            if (peer.seq == seq) {
                try p.validate(s.local, peer);
                s.peer = peer;
                f.* = null;
                break;
            }
        };
        q.last_seq = seq;
        const offset = index * p.control_bytes;
        @memcpy(q.health.control_tx[offset..][0..p.control_bytes], std.mem.asBytes(&s.local));
        try q.health.nic.postControlAt(offset, p.control_bytes, control_bit | index);
    }

    pub fn release(q: *Queue, index: usize) !void {
        const cap: usize = @min(q.capacity, max_slots);
        if (index >= cap or !q.slots[index].done()) return error.Mismatch;
        q.slots[index].active = false;
    }

    fn acceptReady(q: *Queue, peer: p.Ready) !void {
        if (!std.mem.eql(u8, &peer.reserved, &version) or peer.chunk == 0 or
            peer.chunks > p.max_chunks or peer.chunks != peer.bytes / peer.chunk + @intFromBool(peer.bytes % peer.chunk != 0)) return error.Mismatch;
        // Validate epoch/magic/rank even when the local producer has not made its region available yet.
        var expected = peer;
        expected.epoch = q.health.epoch;
        expected.rank = q.health.rank;
        try p.validate(expected, peer);
        for (&q.slots) |*s| if (s.active and s.local.seq == peer.seq) {
            if (s.peer != null) return error.Mismatch;
            try p.validate(s.local, peer);
            s.peer = peer;
            s.last_progress = clock();
            return;
        };
        const cap: usize = @min(q.capacity, max_slots);
        if (peer.seq <= q.last_seq or peer.seq - q.last_seq > cap) return error.Mismatch;
        for (q.future) |f| if (f) |x| if (x.seq == peer.seq) return error.Mismatch;
        for (&q.future) |*f| if (f.* == null) {
            f.* = peer; // no payload may arrive until our own READY for this full generation
            return;
        };
        return error.Mismatch;
    }

    fn retire(q: *Queue, serial: u64) !void {
        if (serial <= q.retired or serial > q.serial or !q.ledger[serial % q.ledger.len].signaled) return error.Mismatch;
        while (q.retired < serial) {
            const next = q.retired + 1;
            const entry = q.ledger[next % q.ledger.len];
            if (entry.serial != next or (entry.signaled and next != serial) or q.outstanding == 0) return error.Mismatch;
            const s = &q.slots[entry.slot];
            const bit = @as(u64, 1) << @as(u6, @intCast(entry.part));
            if (!s.active or s.sent & bit != 0) return error.Mismatch;
            s.sent |= bit;
            s.send_count += 1;
            s.last_progress = clock();
            q.outstanding -= 1;
            q.retired = next;
        }
    }

    fn poll(q: *Queue) !void {
        const n = q.health.nic;
        var wc: [16]abi.Wc = undefined;
        var count = n.poll(n.cq_send, &wc);
        if (count < 0) return error.VerbsFailed;
        for (wc[0..@intCast(count)]) |w| {
            if (w.status != abi.wc_success) return error.VerbsFailed;
            q.completions += 1;
            if (w.wr_id & control_bit != 0) {
                const index = w.wr_id & ~control_bit;
                const cap: usize = @min(q.capacity, max_slots);
                if (index >= cap or !q.slots[index].active or q.slots[index].control_done) return error.Mismatch;
                q.slots[index].control_done = true;
            } else try q.retire(w.wr_id);
        }
        count = n.poll(n.cq_recv, &wc);
        if (count < 0) return error.VerbsFailed;
        for (wc[0..@intCast(count)]) |w| {
            if (w.status != abi.wc_success or w.wr_id >= p.receive_depth) return error.VerbsFailed;
            if (w.opcode == 128) {
                if (w.byte_len != p.control_bytes) return error.Mismatch;
                var peer: p.Ready = undefined;
                const off: usize = @intCast(w.wr_id * p.control_bytes);
                @memcpy(std.mem.asBytes(&peer), q.health.control_rx[off..][0..p.control_bytes]);
                try q.acceptReady(peer);
            } else if (w.opcode == nic.wc_recv_rdma_with_imm and w.wc_flags & abi.wc_with_imm != 0) {
                const part = std.mem.bigToNative(u32, w.imm_data) & 63;
                var found = false;
                for (&q.slots) |*s| if (s.active and w.imm_data == p.immediate(s.local.seq, part)) {
                    if (found or s.peer == null or part >= s.local.chunks) return error.Mismatch;
                    const bit = @as(u64, 1) << @as(u6, @intCast(part));
                    if (s.received & bit != 0 or w.byte_len != @min(s.local.chunk, s.local.bytes - part * s.local.chunk)) return error.Mismatch;
                    s.received |= bit;
                    s.receive_count += 1;
                    s.last_progress = clock();
                    found = true;
                };
                if (!found) return error.Mismatch;
            } else return error.Mismatch;
            try n.postRecvId(w.wr_id);
        }
    }

    fn pickSlot(q: *const Queue) ?usize {
        const cap: usize = @min(q.capacity, max_slots);
        var selected: ?usize = null;
        for (0..cap) |offset| {
            const index = (q.cursor + offset) % cap;
            const s = &q.slots[index];
            if (!s.active or s.peer == null or s.next == s.ready_chunks) continue;
            if (selected == null) {
                selected = index;
            } else if (q.schedule == .oldest_first) {
                // Latency-sensitive 4 MiB prompt_index blocks sparseAttn, so it runs ahead of older hidden gathers.
                const cur_idx = (s.local.site >> 16) == prompt_index_phase;
                const sel_idx = (q.slots[selected.?].local.site >> 16) == prompt_index_phase;
                if ((cur_idx and !sel_idx) or (cur_idx == sel_idx and s.local.seq < q.slots[selected.?].local.seq)) selected = index;
            }
        }
        return selected;
    }

    pub fn progress(q: *Queue) !void {
        if (q.health.stop.load(.acquire)) return error.Aborted;
        try q.poll();
        var available: usize = 0;
        for (q.slots) |s| if (s.active and s.peer != null) {
            available += s.ready_chunks - s.next;
        };
        const count = @min(available, q.health.window - q.outstanding);
        var writes: [8]nic.Nic.Write = undefined;
        for (writes[0..count], 0..) |*w, i| {
            const index = q.pickSlot() orelse return error.Mismatch;
            q.cursor = (index + 1) % @min(q.capacity, max_slots);
            const s = &q.slots[index];
            const peer = s.peer.?;
            const part = s.next;
            const off = part * s.local.chunk;
            q.serial += 1;
            // Signal each batch/gather tail so window < signal_every can retire; track ownership per posting.
            const signal = q.serial % q.signal_every == 0 or i + 1 == count or part + 1 == s.local.chunks;
            q.ledger[q.serial % q.ledger.len] = .{ .serial = q.serial, .slot = index, .part = part, .signaled = signal };
            w.* = .{ .address = s.tx + off, .len = @intCast(@min(s.local.chunk, s.local.bytes - off)), .lkey = s.lkey, .remote = peer.address + off, .rkey = peer.rkey, .id = q.serial, .imm = p.immediate(s.local.seq, part), .signaled = signal };
            s.next += 1;
            s.last_progress = clock();
        }
        if (count > 0) {
            try q.health.nic.postWrites(writes[0..count]);
            q.outstanding += count;
            q.doorbells += 1;
        }
        const now = clock();
        for (q.slots) |s| if (s.active and !s.done()) {
            if (s.peer == null) {
                if (now -| s.started > q.health.arrival_ns) return error.Timeout;
            } else if (now -| s.last_progress > q.health.progress_ns) return error.Timeout;
        };
        try q.health.checkPeer(now);
    }
};

test "queue rejects duplicate stale out-of-window and wrong-version READY" {
    var health: p.Core = .{ .nic = undefined, .control_tx = &.{}, .control_rx = &.{}, .epoch = @splat(3), .rank = 0 };
    var q: Queue = .{ .health = &health, .last_seq = 9 };
    q.slots[0] = .{ .active = true, .local = .{ .epoch = health.epoch, .seq = 9, .bytes = 4097, .chunk = 4096, .address = 4096, .site = 41, .rank = 0, .rkey = 1, .chunks = 2, .reserved = version } };
    var peer = q.slots[0].local;
    peer.rank = 1;
    try q.acceptReady(peer);
    try std.testing.expectError(error.Mismatch, q.acceptReady(peer));
    peer.seq = 8;
    try std.testing.expectError(error.Mismatch, q.acceptReady(peer));
    peer.seq = 12;
    try std.testing.expectError(error.Mismatch, q.acceptReady(peer));
    peer.seq = 10;
    peer.reserved[0] = 1;
    try std.testing.expectError(error.Mismatch, q.acceptReady(peer));
    peer.reserved = version;
    peer.epoch[0] ^= 1;
    try std.testing.expectError(error.Mismatch, q.acceptReady(peer));
    peer.epoch = health.epoch;
    try q.acceptReady(peer);
    try std.testing.expectError(error.Mismatch, q.acceptReady(peer));
    peer.seq = 11;
    try q.acceptReady(peer);
    try std.testing.expect(q.future[0] != null and q.future[1] != null);
}

test "queue watermark retires only preceding unsignaled writes and preserves per-ticket ownership" {
    var q: Queue = .{ .health = undefined, .serial = 3, .outstanding = 3 };
    q.slots[0].active = true;
    q.slots[1].active = true;
    q.ledger[1] = .{ .serial = 1, .slot = 0, .part = 0 };
    q.ledger[2] = .{ .serial = 2, .slot = 1, .part = 0 };
    q.ledger[3] = .{ .serial = 3, .slot = 0, .part = 1, .signaled = true };
    try q.retire(3);
    try std.testing.expectEqual(@as(u64, 3), q.retired);
    try std.testing.expectEqual(@as(usize, 0), q.outstanding);
    try std.testing.expectEqual(@as(u64, 3), q.slots[0].sent);
    try std.testing.expectEqual(@as(u64, 1), q.slots[1].sent);
    try std.testing.expectError(error.Mismatch, q.retire(3));
    q.slots[0].active = false;
    q.serial = 4;
    q.outstanding = 1;
    q.ledger[4] = .{ .serial = 4, .slot = 0, .part = 2, .signaled = true };
    try std.testing.expectError(error.Mismatch, q.retire(4));
    q.retired = 0;
    q.serial = 2;
    q.outstanding = 2;
    q.slots[0].active = true;
    q.slots[0].sent = 0;
    q.ledger[1].signaled = true;
    q.ledger[2].signaled = true;
    try std.testing.expectError(error.Mismatch, q.retire(2));
    try std.testing.expectEqual(@as(u64, 0), q.retired);
}

test "oldest_first prioritizes prompt_index ahead of older hidden gather" {
    const hidden_site: u32 = (@as(u32, @backingInt(@import("coll.zig").Phase.prompt_attn)) << 16) | 7;
    const index_site: u32 = (prompt_index_phase << 16) | 8;
    var q: Queue = .{ .health = undefined, .schedule = .oldest_first };
    q.slots[0] = .{ .active = true, .local = .{ .epoch = @splat(0), .seq = 10, .bytes = 8192, .chunk = 4096, .address = 4096, .site = hidden_site, .rank = 0, .rkey = 1, .chunks = 2, .reserved = version }, .peer = .{ .epoch = @splat(0), .seq = 10, .bytes = 8192, .chunk = 4096, .address = 4096, .site = hidden_site, .rank = 1, .rkey = 2, .chunks = 2, .reserved = version }, .ready_chunks = 2 };
    q.slots[1] = .{ .active = true, .local = .{ .epoch = @splat(0), .seq = 11, .bytes = 4096, .chunk = 4096, .address = 8192, .site = index_site, .rank = 0, .rkey = 1, .chunks = 1, .reserved = version }, .peer = .{ .epoch = @splat(0), .seq = 11, .bytes = 4096, .chunk = 4096, .address = 8192, .site = index_site, .rank = 1, .rkey = 2, .chunks = 1, .reserved = version }, .ready_chunks = 1 };
    try std.testing.expectEqual(@as(?usize, 1), q.pickSlot());
    q.slots[1].local.site = hidden_site;
    try std.testing.expectEqual(@as(?usize, 0), q.pickSlot());
}

test "queue supports three inflight slots with future READY window and priority scheduling" {
    var health: p.Core = .{ .nic = undefined, .control_tx = &.{}, .control_rx = &.{}, .epoch = @splat(5), .rank = 0 };
    var q: Queue = .{ .health = &health, .capacity = 3, .last_seq = 20, .schedule = .oldest_first };
    const hidden_site: u32 = (@as(u32, @backingInt(@import("coll.zig").Phase.prompt_attn)) << 16) | 1;
    const engram_site: u32 = (@as(u32, @backingInt(@import("coll.zig").Phase.prompt_engram)) << 16) | 1;
    const index_site: u32 = (prompt_index_phase << 16) | 1;
    var peer: p.Ready = .{ .epoch = health.epoch, .seq = 21, .bytes = 4096, .chunk = 4096, .address = 4096, .site = hidden_site, .rank = 1, .rkey = 2, .chunks = 1, .reserved = version };
    try q.acceptReady(peer);
    peer.seq = 22;
    try q.acceptReady(peer);
    peer.seq = 23;
    try q.acceptReady(peer);
    peer.seq = 24;
    try std.testing.expectError(error.Mismatch, q.acceptReady(peer));
    try std.testing.expect(q.future[0] != null and q.future[1] != null and q.future[2] != null);

    q.slots[0] = .{ .active = true, .local = .{ .epoch = @splat(0), .seq = 30, .bytes = 8192, .chunk = 4096, .address = 4096, .site = hidden_site, .rank = 0, .rkey = 1, .chunks = 2, .reserved = version }, .peer = .{ .epoch = @splat(0), .seq = 30, .bytes = 8192, .chunk = 4096, .address = 4096, .site = hidden_site, .rank = 1, .rkey = 2, .chunks = 2, .reserved = version }, .ready_chunks = 2 };
    q.slots[1] = .{ .active = true, .local = .{ .epoch = @splat(0), .seq = 31, .bytes = 4096, .chunk = 4096, .address = 8192, .site = engram_site, .rank = 0, .rkey = 1, .chunks = 1, .reserved = version }, .peer = .{ .epoch = @splat(0), .seq = 31, .bytes = 4096, .chunk = 4096, .address = 8192, .site = engram_site, .rank = 1, .rkey = 2, .chunks = 1, .reserved = version }, .ready_chunks = 1 };
    q.slots[2] = .{ .active = true, .local = .{ .epoch = @splat(0), .seq = 32, .bytes = 4096, .chunk = 4096, .address = 12288, .site = index_site, .rank = 0, .rkey = 1, .chunks = 1, .reserved = version }, .peer = .{ .epoch = @splat(0), .seq = 32, .bytes = 4096, .chunk = 4096, .address = 12288, .site = index_site, .rank = 1, .rkey = 2, .chunks = 1, .reserved = version }, .ready_chunks = 1 };
    try std.testing.expectEqual(@as(?usize, 2), q.pickSlot());
    q.slots[2].local.site = hidden_site;
    try std.testing.expectEqual(@as(?usize, 0), q.pickSlot());
}
