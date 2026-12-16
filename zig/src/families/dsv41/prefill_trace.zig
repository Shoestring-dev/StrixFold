//! Optional bounded host observations; GPU completion times come from separate GPU traces.
const std = @import("std");
const c = std.c;
pub const capacity = 65536;
pub const Kind = enum(u32) {
    gather_begin = 1,
    rdma_stage_queued,
    rdma_ready_seen,
    rdma_posted,
    rdma_send_done,
    rdma_recv_done,
    rdma_done,
    tcp_fallback,
    gpu_wait_begin,
    gpu_ready_seen,
    tcp_exchange_begin,
    tcp_exchange_done,
    upload_queued,
    consume_queued,
    tcp_peer_seen,
    bulk_stage_queued,
    bulk_direct,
    bulk_ready_posted,
    bulk_peer_ready,
    bulk_write_posted,
    bulk_send_done,
    bulk_recv_done,
    bulk_done,
    bulk_end_enter,
    bulk_tile_ready,
};
pub const Record = extern struct {
    ns: u64,
    seq: u64,
    bytes: u64,
    value: u64 = 0,
    site: u32,
    part: u32 = 0,
    rank: u32,
    kind: Kind,
};
const Slot = struct { event: Record = undefined, ready: std.atomic.Value(bool) = .init(false) };
pub const Trace = struct {
    gpa: std.mem.Allocator,
    rank: u32,
    slots: []Slot,
    map: []std.atomic.Value(u64),
    next: std.atomic.Value(usize) = .init(0),
    consumed: std.atomic.Value(usize) = .init(0),
    dropped: std.atomic.Value(usize) = .init(0),
    sequence: u64 = 0,
    written: usize = 0,
    fd: c.fd_t = -1,
    io_failed: bool = false,

    pub fn init(gpa: std.mem.Allocator, rank: u32) !?*Trace {
        const on = c.getenv("TF_DS_PREFILL_TRACE") orelse return null;
        if (std.mem.eql(u8, std.mem.span(on), "0")) return null;
        if (!std.mem.eql(u8, std.mem.span(on), "1")) return error.BadSetting;
        const path = c.getenv("TF_DS_PREFILL_TRACE_FILE") orelse return error.BadSetting;
        const fd = c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true, .CLOEXEC = true }, @as(c.mode_t, 0o600));
        if (fd < 0) return error.TraceOpenFailed;
        errdefer _ = c.close(fd);
        const t = try gpa.create(Trace);
        errdefer gpa.destroy(t);
        const slots = try gpa.alloc(Slot, capacity);
        errdefer gpa.free(slots);
        for (slots) |*s| s.* = .{};
        const map = try gpa.alloc(std.atomic.Value(u64), capacity);
        for (map) |*m| m.* = .init(0);
        t.* = .{ .gpa = gpa, .rank = rank, .slots = slots, .map = map, .fd = fd };
        t.writeAll("TFPT0001");
        return t;
    }

    pub fn record(t: *Trace, kind: Kind, seq: u64, site: u32, bytes: u64, part: u32) void {
        var ts: c.timespec = undefined;
        _ = c.clock_gettime(.MONOTONIC, &ts);
        const ns = @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
        t.recordAt(.{ .ns = ns, .seq = seq, .bytes = bytes, .site = site, .part = part, .rank = t.rank, .kind = kind });
    }

    pub fn recordAt(t: *Trace, event: Record) void {
        var at = t.next.load(.monotonic);
        while (true) {
            if (at -| t.consumed.load(.acquire) >= t.slots.len) {
                _ = t.dropped.fetchAdd(1, .monotonic);
                return;
            }
            if (t.next.cmpxchgWeak(at, at + 1, .monotonic, .monotonic)) |new| {
                at = new;
            } else break;
        }
        const slot = &t.slots[at % t.slots.len];
        slot.event = event;
        slot.ready.store(true, .release);
    }

    pub fn bind(t: *Trace, q: u64, seq: u64) void {
        if (q == 0 or q > t.map.len) {
            _ = t.dropped.fetchAdd(1, .monotonic);
            return;
        }
        t.map[@intCast(q - 1)].store(seq, .release);
    }

    pub fn global(t: *Trace, q: u64) u64 {
        return if (q == 0 or q > t.map.len) 0 else t.map[@intCast(q - 1)].load(.acquire);
    }

    /// Scheduler-thread safe point; proxy writers only publish in memory.
    pub fn checkpoint(t: *Trace) void {
        if (t.next.load(.acquire) - t.consumed.load(.acquire) >= t.slots.len / 4) t.flush();
    }

    fn writeAll(t: *Trace, data: []const u8) void {
        if (t.io_failed or t.fd < 0) return;
        var off: usize = 0;
        while (off < data.len) {
            const n = c.write(t.fd, data[off..].ptr, data.len - off);
            if (n < 0 and c.errno(n) == .INTR) continue;
            if (n <= 0) {
                t.io_failed = true;
                return;
            }
            off += @intCast(n);
        }
    }

    pub fn flush(t: *Trace) void {
        var batch: [256]Record = undefined;
        const end = t.next.load(.acquire);
        while (t.written < end) {
            var n: usize = 0;
            while (n < batch.len and t.written + n < end) : (n += 1) {
                const slot = &t.slots[(t.written + n) % t.slots.len];
                if (!slot.ready.load(.acquire)) break;
                batch[n] = slot.event;
                slot.ready.store(false, .release);
            }
            if (n == 0) break;
            t.writeAll(std.mem.sliceAsBytes(batch[0..n]));
            t.written += n;
            t.consumed.store(t.written, .release);
        }
        std.log.info("prefill_trace_status rank={d} written={d} dropped={d} failed={d}", .{ t.rank, t.written, t.dropped.load(.acquire), @intFromBool(t.io_failed) });
    }

    pub fn deinit(t: *Trace) void {
        t.flush();
        if (t.fd >= 0) _ = c.close(t.fd);
        const gpa = t.gpa;
        gpa.free(t.slots);
        gpa.free(t.map);
        gpa.destroy(t);
    }
};

comptime {
    std.debug.assert(@sizeOf(Record) == 48);
}

test "bounded publication and RDMA sequence mapping preserve records from multiple writers" {
    const gpa = std.testing.allocator;
    const slots = try gpa.alloc(Slot, 128);
    defer gpa.free(slots);
    for (slots) |*s| s.* = .{};
    var map: [4]std.atomic.Value(u64) = @splat(.init(0));
    var t: Trace = .{ .gpa = gpa, .rank = 0, .slots = slots, .map = &map };
    t.bind(1, 7);
    t.bind(4, 10);
    try std.testing.expectEqual(@as(u64, 7), t.global(1));
    try std.testing.expectEqual(@as(u64, 10), t.global(4));
    try std.testing.expectEqual(@as(u64, 0), t.global(5));
    const Writer = struct {
        fn run(trace: *Trace, id: u64) void {
            for (0..32) |i| trace.recordAt(.{ .ns = i, .seq = id, .bytes = 64, .site = 1, .rank = 0, .kind = .rdma_done });
        }
    };
    const a = try std.Thread.spawn(.{}, Writer.run, .{ &t, 1 });
    const b = try std.Thread.spawn(.{}, Writer.run, .{ &t, 2 });
    a.join();
    b.join();
    var counts: [3]usize = @splat(0);
    for (t.slots[0..64]) |*s| {
        try std.testing.expect(s.ready.load(.acquire));
        counts[@intCast(s.event.seq)] += 1;
    }
    try std.testing.expectEqual(@as(usize, 32), counts[1]);
    try std.testing.expectEqual(@as(usize, 32), counts[2]);
    for (0..70) |_| Writer.run(&t, 1);
    try std.testing.expectEqual(@as(usize, 64 + 70 * 32 - 128), t.dropped.load(.acquire));
}

test "disabled trace does not allocate or open a file" {
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    _ = env.setenv("TF_DS_PREFILL_TRACE", "0", 1);
    defer _ = env.unsetenv("TF_DS_PREFILL_TRACE");
    try std.testing.expect((try Trace.init(std.testing.allocator, 0)) == null);
}

test "drained trace slots can wrap without changing output order" {
    const gpa = std.testing.allocator;
    const slots = try gpa.alloc(Slot, 4);
    defer gpa.free(slots);
    for (slots) |*s| s.* = .{};
    var map: [1]std.atomic.Value(u64) = @splat(.init(0));
    var t: Trace = .{ .gpa = gpa, .rank = 0, .slots = slots, .map = &map };
    for (0..20) |batch| {
        for (0..4) |i| t.recordAt(.{ .ns = batch * 4 + i, .seq = batch * 4 + i + 1, .bytes = 64, .site = 1, .rank = 0, .kind = .rdma_done });
        for (0..4) |i| try std.testing.expectEqual(@as(u64, batch * 4 + i + 1), t.slots[i].event.seq);
        t.flush();
        try std.testing.expectEqual(@as(usize, (batch + 1) * 4), t.written);
        try std.testing.expectEqual(@as(usize, 0), t.dropped.load(.acquire));
        for (t.slots) |*s| try std.testing.expect(!s.ready.load(.acquire));
    }
}
