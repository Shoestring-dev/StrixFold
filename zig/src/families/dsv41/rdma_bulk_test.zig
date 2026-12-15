//! Actual-HCA loopback exercises READY, partial chunks, receive credits and skewed receiver reuse.
const std = @import("std");
const nic = @import("rdma_nic.zig");
const bulk = @import("rdma_bulk_core.zig");
const t = std.testing;

const Rank = struct {
    n: nic.Nic,
    ctx: []u8,
    crx: []u8,
    tx: []u8,
    rx: []u8,
    tm: *nic.vabi.Mr,
    rm: *nic.vabi.Mr,
    core: bulk.Core = undefined,
    rank: u32,
    fail: ?anyerror = null,
    rounds: usize = 80,
    slow: bool = false,
    wrong: bool = false,
    first_seq: u64 = (1 << 26) - 3,

    fn make(v: *nic.Verbs, device: []const u8, gid: u8, rank: u32) !*Rank {
        const r = try t.allocator.create(Rank);
        errdefer t.allocator.destroy(r);
        const ctx = try std.heap.page_allocator.alloc(u8, 2 * bulk.control_bytes);
        errdefer std.heap.page_allocator.free(ctx);
        const crx = try std.heap.page_allocator.alloc(u8, bulk.receive_depth * bulk.control_bytes);
        errdefer std.heap.page_allocator.free(crx);
        const tx = try std.heap.page_allocator.alloc(u8, 64 * 4096);
        errdefer std.heap.page_allocator.free(tx);
        const rx = try std.heap.page_allocator.alloc(u8, tx.len);
        errdefer std.heap.page_allocator.free(rx);
        var n = try nic.Nic.openBulk(v, device, gid, ctx, crx, bulk.control_bytes);
        errdefer n.close();
        const tm = n.api.ibv_reg_mr(n.pd, tx.ptr, tx.len, nic.vabi.access_local_write) orelse return error.VerbsFailed;
        errdefer _ = n.api.ibv_dereg_mr(tm);
        const rm = n.api.ibv_reg_mr(n.pd, rx.ptr, rx.len, nic.vabi.access_local_write | nic.vabi.access_remote_write) orelse return error.VerbsFailed;
        r.* = .{ .n = n, .ctx = ctx, .crx = crx, .tx = tx, .rx = rx, .tm = tm, .rm = rm, .rank = rank };
        return r;
    }
    fn close(r: *Rank) void {
        r.n.stopQp();
        _ = r.n.api.ibv_dereg_mr(r.tm);
        _ = r.n.api.ibv_dereg_mr(r.rm);
        r.n.close();
        for ([_][]u8{ r.ctx, r.crx, r.tx, r.rx }) |p| std.heap.page_allocator.free(p);
        t.allocator.destroy(r);
    }
    fn pattern(index: usize, seq: u64, rank: u32) u8 {
        return @truncate(index *% 37 +% seq *% 17 +% rank);
    }
    fn run(r: *Rank) void {
        r.inner() catch |e| {
            r.fail = e;
        };
    }
    fn inner(r: *Rank) !void {
        for (0..r.rounds) |i| {
            const seq = r.first_seq + i;
            const lens = [_]usize{ 0, 1, 63, 64, 65, 4095, 4096, 4097, 7 * 4096 + 3, 64 * 4096 - 1 };
            const len = lens[i % lens.len];
            for (r.tx[0..len], 0..) |*p, j| p.* = pattern(j, seq, r.rank);
            try r.core.begin(seq, if (r.wrong) 42 else 41, len, 4096, @intFromPtr(r.rx.ptr), r.rm.rkey);
            const deadline = std.time.ns_per_s * 5;
            const start = now();
            while (!r.core.done()) {
                try r.core.progress((len + 4095) / 4096, @intFromPtr(r.tx.ptr), r.tm.lkey);
                if (now() - start > deadline) return error.Timeout;
            }
            if (r.slow and i % 9 == 0) {
                var delay: std.c.timespec = .{ .sec = 0, .nsec = 5 * std.time.ns_per_ms };
                _ = std.c.nanosleep(&delay, null);
            }
            // The peer may announce READY for the next gather, but cannot write before this rank's next READY.
            for (r.rx[0..len], 0..) |value, j| if (value != pattern(j, seq, 1 - r.rank)) return error.Corrupt;
        }
    }
};
fn now() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

fn exercise(wrong: bool, signal: usize, window: usize) !void {
    const device = std.c.getenv("TF_RDMA_TEST_DEVICE") orelse return error.SkipZigTest;
    const gid = try nic.parseGidIndex(if (std.c.getenv("TF_RDMA_GID_INDEX")) |s| std.mem.span(s) else null);
    var v = try nic.Verbs.open(null);
    defer v.close();
    const a = try Rank.make(&v, std.mem.span(device), gid, 0);
    defer a.close();
    const b = try Rank.make(&v, std.mem.span(device), gid, 1);
    defer b.close();
    try a.n.connect(b.n.info(bulk.receive_depth, bulk.control_bytes));
    try b.n.connect(a.n.info(bulk.receive_depth, bulk.control_bytes));
    for ([_]*Rank{ a, b }) |r| r.core = .{ .nic = &r.n, .control_tx = r.ctx, .control_rx = r.crx, .epoch = @splat(7), .rank = r.rank, .window = window, .signal_every = signal, .arrival_ns = std.time.ns_per_s, .progress_ns = std.time.ns_per_s };
    b.slow = true;
    b.wrong = wrong;
    if (wrong) {
        a.rounds = 1;
        b.rounds = 1;
    }
    const other = try std.Thread.spawn(.{}, Rank.run, .{b});
    a.run();
    other.join();
    if (wrong) {
        try t.expect(a.fail != null and b.fail != null);
        try t.expectEqual(error.Mismatch, a.fail.?);
        try t.expectEqual(error.Mismatch, b.fail.?);
    } else {
        if (a.fail) |e| return e;
        if (b.fail) |e| return e;
    }
}

test "bulk real HCA chunks partial words credits sequence rollover and delayed consumption" {
    for ([_]usize{ 1, 4, 8 }) |signal| for ([_]usize{ 2, 4, 8 }) |window| try exercise(false, signal, window);
}
test "bulk real HCA wrong collective site is refused before payload" {
    try exercise(true, 1, 8);
}

const Fault = enum { arrival_timeout, abort, bad_sequence, bad_length, duplicate };
fn faultExercise(fault: Fault) !void {
    const device = std.c.getenv("TF_RDMA_TEST_DEVICE") orelse return error.SkipZigTest;
    const gid = try nic.parseGidIndex(if (std.c.getenv("TF_RDMA_GID_INDEX")) |s| std.mem.span(s) else null);
    var v = try nic.Verbs.open(null);
    defer v.close();
    const a = try Rank.make(&v, std.mem.span(device), gid, 0);
    defer a.close();
    const b = try Rank.make(&v, std.mem.span(device), gid, 1);
    defer b.close();
    try a.n.connect(b.n.info(bulk.receive_depth, bulk.control_bytes));
    try b.n.connect(a.n.info(bulk.receive_depth, bulk.control_bytes));
    for ([_]*Rank{ a, b }) |r| r.core = .{ .nic = &r.n, .control_tx = r.ctx, .control_rx = r.crx, .epoch = @splat(7), .rank = r.rank, .arrival_ns = std.time.ns_per_ms, .progress_ns = std.time.ns_per_s };
    try a.core.begin(3, 41, 64, 4096, @intFromPtr(a.rx.ptr), a.rm.rkey);
    if (fault == .abort) {
        a.core.stop.store(true, .release);
        try t.expectError(error.Aborted, a.core.progress(0, @intFromPtr(a.tx.ptr), a.tm.lkey));
        return;
    }
    if (fault == .arrival_timeout) {
        const start = now();
        while (true) {
            a.core.progress(0, @intFromPtr(a.tx.ptr), a.tm.lkey) catch |e| {
                try t.expectEqual(error.Timeout, e);
                break;
            };
            try t.expect(now() - start < std.time.ns_per_s);
        }
        return;
    }
    a.core.arrival_ns = std.time.ns_per_s;
    b.core.arrival_ns = std.time.ns_per_s;
    try b.core.begin(3, 41, 64, 4096, @intFromPtr(b.rx.ptr), b.rm.rkey);
    const start = now();
    while (a.core.peer == null or b.core.peer == null) {
        try a.core.progress(0, @intFromPtr(a.tx.ptr), a.tm.lkey);
        try b.core.progress(0, @intFromPtr(b.tx.ptr), b.tm.lkey);
        try t.expect(now() - start < std.time.ns_per_s);
    }
    // Deliberately malformed notifications only target this fixture's registered buffer.
    const imm = bulk.immediate(if (fault == .bad_sequence) 4 else 3, 0);
    const len: usize = if (fault == .bad_length) 32 else 64;
    try b.n.postWriteKeys(@intFromPtr(b.tx.ptr), len, b.tm.lkey, @intFromPtr(a.rx.ptr), a.rm.rkey, 99, imm);
    if (fault == .duplicate) try b.n.postWriteKeys(@intFromPtr(b.tx.ptr), len, b.tm.lkey, @intFromPtr(a.rx.ptr), a.rm.rkey, 100, imm);
    while (true) {
        a.core.progress(0, @intFromPtr(a.tx.ptr), a.tm.lkey) catch |e| {
            try t.expectEqual(error.Mismatch, e);
            break;
        };
        try t.expect(now() - start < std.time.ns_per_s);
    }
}

test "bulk real HCA missing READY has bounded timeout and abort is immediate" {
    try faultExercise(.arrival_timeout);
    try faultExercise(.abort);
}
test "bulk real HCA rejects stale sequence truncated write and duplicate notification" {
    try faultExercise(.bad_sequence);
    try faultExercise(.bad_length);
    try faultExercise(.duplicate);
}

const queued = @import("rdma_bulk_queue.zig");
const QueueRunner = struct {
    rank: *Rank,
    signal: usize,
    schedule: queued.Schedule = .round_robin,
    wrong: bool = false,
    failure: ?anyerror = null,
    fn run(r: *QueueRunner) void {
        r.inner() catch |e| {
            r.failure = e;
        };
    }
    fn inner(r: *QueueRunner) !void {
        const a = r.rank;
        var q: queued.Queue = .{ .health = &a.core, .last_seq = a.first_seq - 1, .signal_every = r.signal, .schedule = r.schedule };
        const stride = a.tx.len / 2;
        const lengths = [_]usize{ 0, 1, 4095, 4096, 4097, 131071 };
        for (0..if (r.wrong) @as(usize, 1) else 48) |round| {
            var lens: [2]usize = undefined;
            for (0..2) |i| {
                const seq = a.first_seq + round * 2 + i;
                lens[i] = lengths[(round + i) % lengths.len];
                for (a.tx[i * stride ..][0..lens[i]], 0..) |*v, j| v.* = Rank.pattern(j, seq, a.rank);
                // Separate READY source slots must remain valid through their SEND completions.
                try q.start(i, seq, if (r.wrong) 99 else @intCast(41 + i), lens[i], 4096, @intFromPtr(a.rx.ptr) + i * stride, a.rm.rkey, @intFromPtr(a.tx.ptr) + i * stride, a.tm.lkey);
            }
            const start = now();
            while (!q.slots[0].done() or !q.slots[1].done()) {
                try q.progress();
                try t.expect(q.outstanding <= a.core.window);
                if (now() - start > 5 * std.time.ns_per_s) return error.Timeout;
            }
            for (0..2) |i| {
                const seq = a.first_seq + round * 2 + i;
                for (a.rx[i * stride ..][0..lens[i]], 0..) |value, j| if (value != Rank.pattern(j, seq, 1 - a.rank)) return error.Corrupt;
                try q.release(i);
                try t.expectError(error.Mismatch, q.release(i));
            }
            if (a.slow and round % 5 == 0) {
                var delay: std.c.timespec = .{ .sec = 0, .nsec = std.time.ns_per_ms };
                _ = std.c.nanosleep(&delay, null); // peer announces future READY; cannot overwrite a region before ours
            }
        }
        try t.expectEqual(q.serial, q.retired);
        try t.expectEqual(@as(usize, 0), q.outstanding);
    }
};

fn queueExercise(signal: usize, window: usize, wrong: bool, schedule: queued.Schedule) !void {
    const device = std.c.getenv("TF_RDMA_TEST_DEVICE") orelse return error.SkipZigTest;
    const gid = try nic.parseGidIndex(if (std.c.getenv("TF_RDMA_GID_INDEX")) |s| std.mem.span(s) else null);
    var v = try nic.Verbs.open(null);
    defer v.close();
    const a = try Rank.make(&v, std.mem.span(device), gid, 0);
    defer a.close();
    const b = try Rank.make(&v, std.mem.span(device), gid, 1);
    defer b.close();
    try a.n.connect(b.n.info(bulk.receive_depth, bulk.control_bytes));
    try b.n.connect(a.n.info(bulk.receive_depth, bulk.control_bytes));
    for ([_]*Rank{ a, b }) |r| r.core = .{ .nic = &r.n, .control_tx = r.ctx, .control_rx = r.crx, .epoch = @splat(7), .rank = r.rank, .window = window, .arrival_ns = std.time.ns_per_s, .progress_ns = std.time.ns_per_s };
    b.slow = true;
    var ar: QueueRunner = .{ .rank = a, .signal = signal, .schedule = schedule };
    var br: QueueRunner = .{ .rank = b, .signal = signal, .wrong = wrong, .schedule = schedule };
    const thread = try std.Thread.spawn(.{}, QueueRunner.run, .{&br});
    ar.run();
    thread.join();
    if (wrong) {
        try t.expectEqual(error.Mismatch, ar.failure.?);
        try t.expectEqual(error.Mismatch, br.failure.?);
    } else {
        if (ar.failure) |e| return e;
        if (br.failure) |e| return e;
    }
}

test "two bulk tickets real HCA partial chunks global window signaling skew and immediate rollover" {
    for ([_]usize{ 1, 4, 8 }) |signal| for ([_]usize{ 2, 4, 8 }) |window| for ([_]queued.Schedule{ .round_robin, .oldest_first }) |schedule| try queueExercise(signal, window, false, schedule);
}
test "two bulk tickets real HCA refuses wrong site before data" {
    try queueExercise(8, 2, true, .oldest_first);
}
