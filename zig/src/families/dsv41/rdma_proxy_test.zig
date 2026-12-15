//! rdma_proxy's tests: the trailer arithmetic, settings, and the slab protocol over two QPs on one HCA (loopback).
const std = @import("std");
const coll = @import("coll.zig");
const wire = @import("tcp_wire.zig");
const nic = @import("rdma_nic.zig");
const Core = @import("rdma_core.zig").Core;
const Shared = @import("tcp_proxy.zig").Shared;

const c = std.c;
const testing = std.testing;
const Verbs = nic.Verbs;
const Nic = nic.Nic;

test "trailer placement and the slot capacity" {
    try testing.expectEqual(@as(u64, 0), nic.trailerAt(0));
    try testing.expectEqual(@as(u64, 64), nic.trailerAt(1));
    try testing.expectEqual(@as(u64, 20480), nic.trailerAt(20480));
    try testing.expectEqual(@as(u64, 20544), nic.wireLen(20480));
    try testing.expectEqual(@as(u64, 4_456_448 - 64), nic.capacity(4_456_448));
    try testing.expect(nic.wireLen(16 * 64640 * 4) <= 4_456_448); // the 16-row head gather fits the default slot
    try testing.expect(nic.wireLen(nic.capacity(4_456_448)) == 4_456_448);
}

test "the GID index defaults to 3 and refuses malformed settings" {
    try testing.expectEqual(@as(u8, 3), try nic.parseGidIndex(null));
    try testing.expectEqual(@as(u8, 5), try nic.parseGidIndex("5"));
    for ([_][]const u8{ "", "-1", "+3", " 3", "0x3", "256" }) |bad| try testing.expectError(error.BadSetting, nic.parseGidIndex(bad));
}

test "TF_RDMA_DEVICES: one name for both ranks, or one per rank" {
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    defer _ = env.unsetenv("TF_RDMA_DEVICES");
    var v: Verbs = undefined;
    var buf: [64]u8 = undefined;
    _ = env.setenv("TF_RDMA_DEVICES", "mlx5_0,mlx5_1", 1);
    try testing.expectEqualStrings("mlx5_0", try nic.deviceName(&v, &buf, 0));
    try testing.expectEqualStrings("mlx5_1", try nic.deviceName(&v, &buf, 1));
    _ = env.setenv("TF_RDMA_DEVICES", "mlx5_2", 1);
    try testing.expectEqualStrings("mlx5_2", try nic.deviceName(&v, &buf, 1));
}

test "the Info a peer reads is a plain extern struct" {
    try testing.expectEqual(@as(usize, 64), @sizeOf(nic.Info));
    try testing.expectEqual(@as(usize, 40), @offsetOf(nic.Info, "rx_base"));
}

test "an idle rdma proxy sleeps instead of spinning: its CPU time stays far under the wall clock (no device)" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    // nothing is staged, so the loop never reaches the NIC: it only waits for ready
    var shared = std.mem.zeroes(Shared);
    var tx: [4 * 4096]u8 = undefined;
    var rx: [4 * 4096]u8 = undefined;
    var stop: std.atomic.Value(u32) = .init(0);
    var exchanged: std.atomic.Value(u64) = .init(0);
    var core: Core = .{ .shared = &shared, .tx = &tx, .rx = &rx, .nslot = 4, .slot_bytes = 4096, .nic = undefined, .peer_rx = 0, .peer_rkey = 0, .epoch = @splat(0), .stop = &stop, .exchanged = &exchanged };
    const Run = struct {
        fn run(k: *Core, code: *u32) void {
            code.* = k.run();
        }
    };
    var code: u32 = 9;
    const th = try std.Thread.spawn(.{}, Run.run, .{ &core, &code });
    const before = std.posix.getrusage(0); // RUSAGE_SELF
    var ts: c.timespec = .{ .sec = 0, .nsec = 300 * std.time.ns_per_ms };
    _ = c.nanosleep(&ts, null);
    const after = std.posix.getrusage(0);
    stop.store(1, .release);
    th.join();
    const of = struct {
        fn t(v: std.posix.timeval) u64 {
            return @as(u64, @intCast(v.sec)) * std.time.ns_per_s + @as(u64, @intCast(v.usec)) * std.time.ns_per_us;
        }
    }.t;
    const cpu = (of(after.utime) + of(after.stime)) - (of(before.utime) + of(before.stime));
    try testing.expectEqual(@as(u32, 0), code);
    // a spinning or yielding thread burns about the whole 300 ms; a sleeping one far less
    try testing.expect(cpu < 100 * std.time.ns_per_ms);
}

/// A host thread doing what coll.stage and coll.collect do on a GPU, with ways to misbehave.
const FakeGpu = struct {
    shared: *Shared,
    tx: []u8,
    rx: []u8,
    nslot: u32,
    slot_bytes: u64,
    rank: u32,
    gathers: usize,
    bad: usize = 0,
    /// stage only, never collect (the peer's slots then fill up and its stage must wait)
    hold_collect_from: usize = std.math.maxInt(usize),
    /// a slow collector: this long between done and consumed
    collect_delay_ns: u64 = 0,
    /// at this gather, a different site (or bytes) from the peer's
    wrong_site_at: usize = 0,
    wrong_bytes_at: usize = 0,
    fixed_bytes: ?usize = null,
    timed_out: bool = false,
    /// ready -> done per gather (ns), for the timing test
    rtt: ?[]u64 = null,

    fn pattern(q: u64, rank: u32, i: usize) u8 {
        return @truncate((q *% 131) ^ (@as(u64, rank) << 7) ^ i);
    }

    fn bytesOf(f: *const FakeGpu, q: u64) usize {
        return f.fixed_bytes orelse 1000 + (q % 7) * 4096;
    }

    fn run(f: *FakeGpu) void {
        for (1..f.gathers + 1) |qi| {
            const q: u64 = qi;
            const slot: usize = @intCast(q % f.nslot);
            const bytes: usize = f.bytesOf(q) + @as(usize, if (qi == f.wrong_bytes_at) 64 else 0);
            const t0 = wire.monotonicNs();
            while (q > f.nslot and @atomicLoad(u64, &f.shared.slot[slot].consumed, .acquire) + f.nslot < q) {
                if (@atomicLoad(u32, &f.shared.abort, .acquire) != 0 or wire.monotonicNs() - t0 > 2 * std.time.ns_per_s) {
                    f.timed_out = true;
                    return;
                }
                std.atomic.spinLoopHint();
            }
            const tx = f.tx[slot * f.slot_bytes ..][0..bytes];
            for (tx, 0..) |*b, i| b.* = pattern(q, f.rank, i);
            f.shared.slot[slot].bytes = bytes;
            f.shared.slot[slot].site = if (qi == f.wrong_site_at) 9 else 7;
            const t1 = wire.monotonicNs();
            @atomicStore(u64, &f.shared.slot[slot].ready, q, .release);
            if (qi >= f.hold_collect_from) continue;
            while (@atomicLoad(u64, &f.shared.slot[slot].done, .acquire) != q) {
                if (@atomicLoad(u32, &f.shared.abort, .acquire) != 0) return;
                std.atomic.spinLoopHint();
            }
            if (f.rtt) |r| r[qi - 1] = wire.monotonicNs() - t1;
            if (f.collect_delay_ns > 0) {
                const t2 = wire.monotonicNs();
                while (wire.monotonicNs() - t2 < f.collect_delay_ns) std.atomic.spinLoopHint();
            }
            const rx = f.rx[slot * f.slot_bytes ..][0..bytes];
            for (rx, 0..) |b, i| f.bad += @intFromBool(b != pattern(q, 1 - f.rank, i));
            @atomicStore(u64, &f.shared.slot[slot].consumed, q, .release);
        }
    }
};

const TestRank = struct {
    shared: Shared = std.mem.zeroes(Shared),
    tx: []u8,
    rx: []u8,
    nic: Nic,
    core: Core = undefined,
    stop: std.atomic.Value(u32) = .init(0),
    exchanged: std.atomic.Value(u64) = .init(0),
    code: u32 = 0,
    alive: bool = true,

    fn runCore(r: *TestRank) void {
        r.code = r.core.run();
    }

    fn kill(r: *TestRank) void {
        if (r.alive) r.nic.close();
        r.alive = false;
    }
};

const Pair = struct {
    v: Verbs,
    rk: [2]*TestRank,
    nslot: u32,
    slot_bytes: u64,

    fn close(p: *Pair) void {
        for (p.rk) |r| {
            r.kill();
            std.heap.page_allocator.free(r.tx);
            std.heap.page_allocator.free(r.rx);
            testing.allocator.destroy(r);
        }
        p.v.close();
    }

    fn gpus(p: *Pair, gathers: usize) [2]FakeGpu {
        var g: [2]FakeGpu = undefined;
        for (&g, p.rk, 0..) |*f, r, i| f.* = .{ .shared = &r.shared, .tx = r.tx, .rx = r.rx, .nslot = p.nslot, .slot_bytes = p.slot_bytes, .rank = @intCast(i), .gathers = gathers };
        return g;
    }
};

/// Two ranks' slabs (page memory) and QPs on TF_RDMA_TEST_DEVICE, connected to each other; null without a device.
fn testPair(nslot: u32, slot_bytes: u64, progress_ns: u64) !?Pair {
    const dev = c.getenv("TF_RDMA_TEST_DEVICE") orelse return null;
    const gid_index = try nic.parseGidIndex(if (c.getenv("TF_RDMA_GID_INDEX")) |v| std.mem.span(v) else null);
    var p: Pair = .{ .v = try Verbs.open(null), .rk = undefined, .nslot = nslot, .slot_bytes = slot_bytes };
    errdefer p.v.close();
    const epoch: [16]u8 = @splat(3);
    for (&p.rk) |*slot| {
        const r = try testing.allocator.create(TestRank);
        const n: usize = @intCast(nslot * slot_bytes);
        r.* = .{ .tx = try std.heap.page_allocator.alloc(u8, n), .rx = try std.heap.page_allocator.alloc(u8, n), .nic = undefined };
        @memset(r.rx, 0);
        r.nic = try Nic.open(&p.v, std.mem.span(dev), gid_index, r.tx, r.rx);
        slot.* = r;
    }
    for (p.rk, 0..) |r, i| {
        const peer = p.rk[1 - i];
        try r.nic.connect(peer.nic.info(nslot, slot_bytes));
        r.core = .{ .shared = &r.shared, .tx = r.tx, .rx = r.rx, .nslot = nslot, .slot_bytes = slot_bytes, .nic = &r.nic, .peer_rx = peer.nic.rx_base, .peer_rkey = peer.nic.mr_rx.rkey, .epoch = epoch, .stop = &r.stop, .exchanged = &r.exchanged, .progress_ns = progress_ns, .rank = @intCast(i) };
    }
    return p;
}

fn runBoth(p: *Pair, g: *[2]FakeGpu) !void {
    const c0 = try std.Thread.spawn(.{}, TestRank.runCore, .{p.rk[0]});
    const c1 = try std.Thread.spawn(.{}, TestRank.runCore, .{p.rk[1]});
    const g1 = try std.Thread.spawn(.{}, FakeGpu.run, .{&g[1]});
    g[0].run();
    g1.join();
    for (p.rk) |r| r.stop.store(1, .release);
    for (p.rk) |r| r.nic.toErr(); // a core waiting for a completion that never comes leaves at once
    c0.join();
    c1.join();
}

test "rdma loopback: the slab protocol moves every gather through reused slots, byte-verified, and stops cleanly" {
    var p = (try testPair(4, 32768, 2 * std.time.ns_per_s)) orelse return error.SkipZigTest;
    defer p.close();
    var g = p.gpus(2000);
    try runBoth(&p, &g);
    try testing.expectEqual(@as(usize, 0), g[0].bad + g[1].bad);
    for (p.rk) |r| {
        try testing.expectEqual(@as(u32, 0), r.code);
        try testing.expectEqual(@as(u64, 2000), r.exchanged.load(.acquire));
        // TX reuse: a slot was re-staged only after its send completion (one per gather, all seen)
        try testing.expectEqual(@as(u64, 2000), r.core.sends);
        try testing.expectEqual(@as(u64, 2000), r.core.recvs);
    }
}

test "rdma loopback: RX reuse with NSLOT=2, a slow collector on one rank and a fast peer: nothing is overwritten" {
    var p = (try testPair(2, 32768, 2 * std.time.ns_per_s)) orelse return error.SkipZigTest;
    defer p.close();
    var g = p.gpus(400);
    g[1].collect_delay_ns = 300 * std.time.ns_per_us;
    try runBoth(&p, &g);
    try testing.expectEqual(@as(usize, 0), g[0].bad + g[1].bad);
    for (p.rk) |r| {
        try testing.expectEqual(@as(u32, 0), r.code);
        try testing.expectEqual(@as(u64, 400), r.exchanged.load(.acquire));
    }
}

test "rdma loopback: a slot is not reused before it was consumed: a stalled collect stops the stage, not the data" {
    var p = (try testPair(4, 32768, 2 * std.time.ns_per_s)) orelse return error.SkipZigTest;
    defer p.close();
    var g = p.gpus(50);
    g[1].hold_collect_from = 10; // rank 1 stops collecting at gather 10: its stage must stall at gather 14
    const c0 = try std.Thread.spawn(.{}, TestRank.runCore, .{p.rk[0]});
    const c1 = try std.Thread.spawn(.{}, TestRank.runCore, .{p.rk[1]});
    const g0 = try std.Thread.spawn(.{}, FakeGpu.run, .{&g[0]});
    g[1].run();
    try testing.expect(g[1].timed_out); // waited for a slot that was never released
    for (p.rk) |r| r.stop.store(1, .release);
    @atomicStore(u32, &p.rk[0].shared.abort, 1, .release);
    for (p.rk) |r| r.nic.toErr();
    g0.join();
    c0.join();
    c1.join();
    try testing.expectEqual(@as(usize, 0), g[0].bad + g[1].bad); // nothing overwritten while still owned
    try testing.expect(p.rk[1].exchanged.load(.acquire) <= 13);
}

test "rdma loopback: a different site or size from the peer fails both ranks with Mismatch" {
    for ([_]u8{ 0, 1 }) |which| {
        var p = (try testPair(4, 32768, 2 * std.time.ns_per_s)) orelse return error.SkipZigTest;
        defer p.close();
        var g = p.gpus(30);
        if (which == 0) g[0].wrong_site_at = 12 else g[0].wrong_bytes_at = 12;
        try runBoth(&p, &g);
        try testing.expectEqual(@as(u32, 3), p.rk[0].code);
        try testing.expectEqual(@as(u32, 3), p.rk[1].code);
        try testing.expect(p.rk[0].exchanged.load(.acquire) == 11 and p.rk[1].exchanged.load(.acquire) == 11);
        try testing.expect(@atomicLoad(u32, &p.rk[0].shared.abort, .acquire) != 0);
    }
}

test "rdma loopback: a peer that stops staging fails the proxy at the progress deadline (Timeout), after its own send completed" {
    var p = (try testPair(4, 32768, 500 * std.time.ns_per_ms)) orelse return error.SkipZigTest;
    defer p.close();
    // rank 0 stages gather 1; rank 1 never does
    p.rk[0].shared.slot[1].bytes = 4096;
    p.rk[0].shared.slot[1].site = (@as(u32, @intFromEnum(coll.Phase.prompt_engram)) << 16) | 3;
    @atomicStore(u64, &p.rk[0].shared.slot[1].ready, 1, .release);
    const t0 = wire.monotonicNs();
    const code = p.rk[0].core.run();
    const waited = wire.monotonicNs() - t0;
    try testing.expectEqual(@as(u32, 2), code);
    try testing.expectEqual(@as(u64, 1), p.rk[0].core.sends);
    try testing.expect(waited >= 500 * std.time.ns_per_ms and waited < 5 * std.time.ns_per_s);
    try testing.expectEqual(@as(u32, 1), @atomicLoad(u32, &p.rk[0].shared.abort, .acquire));
}

test "rdma loopback: a dead peer (its QP gone) fails the write with RETRY_EXC: PeerLost from the NIC" {
    var p = (try testPair(4, 32768, 8 * std.time.ns_per_s)) orelse return error.SkipZigTest;
    defer p.close();
    p.rk[1].kill();
    p.rk[0].shared.slot[1].bytes = 20480;
    p.rk[0].shared.slot[1].site = (@as(u32, @intFromEnum(coll.Phase.round_attn)) << 16) | 3;
    @atomicStore(u64, &p.rk[0].shared.slot[1].ready, 1, .release);
    const t0 = wire.monotonicNs();
    const code = p.rk[0].core.run();
    const waited = wire.monotonicNs() - t0;
    std.debug.print("rdma loopback: dead peer surfaced after {d} ms (qp timeout {d})\n", .{ waited / std.time.ns_per_ms, try nic.qpTimeout() });
    try testing.expectEqual(@as(u32, 1), code);
    try testing.expect(waited < 6 * std.time.ns_per_s);
}

test "rdma loopback: a stalled peer whose control socket closes is PeerLost within milliseconds" {
    var p = (try testPair(4, 32768, 4 * std.time.ns_per_s)) orelse return error.SkipZigTest;
    defer p.close();
    var sv: [2]c.fd_t = undefined;
    if (c.socketpair(c.AF.UNIX, c.SOCK.STREAM, 0, &sv) != 0) return error.SocketFailed;
    defer _ = c.close(sv[0]);
    p.rk[0].core.peer_fd = sv[0];
    p.rk[0].shared.slot[1].bytes = 4096;
    p.rk[0].shared.slot[1].site = 7;
    @atomicStore(u64, &p.rk[0].shared.slot[1].ready, 1, .release);
    const Closer = struct {
        fn run(fd: c.fd_t) void {
            var d: c.timespec = .{ .sec = 0, .nsec = 100 * std.time.ns_per_ms };
            _ = c.nanosleep(&d, null);
            _ = c.close(fd);
        }
    };
    const th = try std.Thread.spawn(.{}, Closer.run, .{sv[1]});
    const t0 = wire.monotonicNs();
    const code = p.rk[0].core.run();
    const waited = wire.monotonicNs() - t0;
    th.join();
    try testing.expectEqual(@as(u32, 1), code);
    try testing.expect(waited >= 100 * std.time.ns_per_ms and waited < 2 * std.time.ns_per_s);
}

test "rdma loopback: 20 KiB round trips, ready to done (hairpin through one HCA: slower than two boxes)" {
    var p = (try testPair(8, 32768, 2 * std.time.ns_per_s)) orelse return error.SkipZigTest;
    defer p.close();
    const n = 3000;
    var g = p.gpus(n);
    const rtt = try testing.allocator.alloc(u64, n);
    defer testing.allocator.free(rtt);
    for (&g) |*f| f.fixed_bytes = 20480;
    g[0].rtt = rtt;
    try runBoth(&p, &g);
    try testing.expectEqual(@as(usize, 0), g[0].bad + g[1].bad);
    const warm = 500;
    const v = rtt[warm..];
    std.mem.sort(u64, v, {}, std.sort.asc(u64));
    var sum: u64 = 0;
    for (v) |x| sum += x;
    std.debug.print("rdma loopback 20480 B: n={d} p50={d:.1} p99={d:.1} min={d:.1} max={d:.1} mean={d:.1} us (ready -> done on rank 0)\n", .{
        v.len, @as(f64, @floatFromInt(v[v.len / 2])) / 1e3, @as(f64, @floatFromInt(v[v.len * 99 / 100])) / 1e3, @as(f64, @floatFromInt(v[0])) / 1e3, @as(f64, @floatFromInt(v[v.len - 1])) / 1e3, @as(f64, @floatFromInt(sum / v.len)) / 1e3,
    });
}

const vabi = nic.vabi;

const WcRing = struct {
    buf: [64]vabi.Wc = undefined,
    head: std.atomic.Value(usize) = .init(0),
    tail: std.atomic.Value(usize) = .init(0),

    fn push(r: *WcRing, w: vabi.Wc) void {
        const t = r.tail.load(.monotonic);
        std.debug.assert(t - r.head.load(.acquire) < r.buf.len);
        r.buf[t % r.buf.len] = w;
        r.tail.store(t + 1, .release);
    }

    fn popMany(r: *WcRing, out: [*]vabi.Wc, max_n: usize) usize {
        var h = r.head.load(.monotonic);
        const t = r.tail.load(.acquire);
        var n: usize = 0;
        while (h < t and n < max_n) : ({
            h += 1;
            n += 1;
        }) {
            out[n] = r.buf[h % r.buf.len];
        }
        if (n > 0) r.head.store(h, .release);
        return n;
    }
};

/// In-memory verbs mock (no HCA required) for deterministic Core and Nic data-path unit tests.
const MockHca = struct {
    dev: vabi.Device = std.mem.zeroes(vabi.Device),
    ctx: vabi.Context = undefined,
    pd: vabi.Pd = undefined,
    cq_send: vabi.Cq = undefined,
    cq_recv: vabi.Cq = undefined,
    qp: vabi.Qp = undefined,
    mr_tx: vabi.Mr = undefined,
    mr_rx: vabi.Mr = undefined,
    send_q: WcRing = .{},
    recv_q: WcRing = .{},
    send_calls: std.atomic.Value(usize) = .init(0),
    last_send_id: std.atomic.Value(u64) = .init(0),
    last_send_flags: std.atomic.Value(u32) = .init(0),
    last_send_opcode: std.atomic.Value(i32) = .init(0),
    last_send_len: std.atomic.Value(u32) = .init(0),
    recv_calls: std.atomic.Value(usize) = .init(0),
    recv_wrs: std.atomic.Value(usize) = .init(0),
    last_recv_batch: std.atomic.Value(usize) = .init(0),
    last_recv_id: std.atomic.Value(u64) = .init(0),
    last_recv_addr: std.atomic.Value(u64) = .init(0),
    last_recv_len: std.atomic.Value(u32) = .init(0),
    recv_bad_chain: std.atomic.Value(usize) = .init(0),
    check_slot_rx: bool = true,
    observe_shared: ?*Shared = null,
    observe_slot: usize = 0,
    done_at_first_recv_post: std.atomic.Value(u64) = .init(0),

    fn init(m: *MockHca, tx: []u8, rx: []u8) void {
        m.dev = std.mem.zeroes(vabi.Device);
        m.ctx = .{
            .device = &m.dev,
            .ops = .{
                ._before_poll = @splat(null),
                .poll_cq = pollCq,
                ._before_post = @splat(null),
                .post_send = postSend,
                .post_recv = postRecv,
                ._after = @splat(null),
            },
            .cmd_fd = -1,
            .async_fd = -1,
            .num_comp_vectors = 0,
            .mutex = std.mem.zeroes(std.c.pthread_mutex_t),
            .abi_compat = null,
        };
        m.pd = .{ .context = &m.ctx, .handle = 1 };
        m.cq_send = .{
            .context = &m.ctx,
            .channel = null,
            .cq_context = @ptrCast(&m.send_q),
            .handle = 1,
            .cqe = 512,
            .mutex = std.mem.zeroes(std.c.pthread_mutex_t),
            .cond = std.mem.zeroes(std.c.pthread_cond_t),
            .comp_events_completed = 0,
            .async_events_completed = 0,
        };
        m.cq_recv = .{
            .context = &m.ctx,
            .channel = null,
            .cq_context = @ptrCast(&m.recv_q),
            .handle = 2,
            .cqe = 512,
            .mutex = std.mem.zeroes(std.c.pthread_mutex_t),
            .cond = std.mem.zeroes(std.c.pthread_cond_t),
            .comp_events_completed = 0,
            .async_events_completed = 0,
        };
        m.qp = .{
            .context = &m.ctx,
            .qp_context = @ptrCast(m),
            .pd = &m.pd,
            .send_cq = &m.cq_send,
            .recv_cq = &m.cq_recv,
            .srq = null,
            .handle = 1,
            .qp_num = 1,
            .state = vabi.qps_rts,
            .qp_type = vabi.qpt_rc,
            .mutex = std.mem.zeroes(std.c.pthread_mutex_t),
            .cond = std.mem.zeroes(std.c.pthread_cond_t),
            .events_completed = 0,
        };
        m.mr_tx = .{ .context = &m.ctx, .pd = &m.pd, .addr = tx.ptr, .length = tx.len, .handle = 1, .lkey = 0x1111, .rkey = 0x2222 };
        m.mr_rx = .{ .context = &m.ctx, .pd = &m.pd, .addr = rx.ptr, .length = rx.len, .handle = 2, .lkey = 0x3333, .rkey = 0x4444 };
    }

    fn makeNic(m: *MockHca, max_inline_data: u32) Nic {
        var api: @FieldType(Nic, "api") = undefined;
        api.ibv_wc_status_str = fakeStatusStr;
        return .{
            .api = api,
            .ctx = &m.ctx,
            .pd = &m.pd,
            .cq_send = &m.cq_send,
            .cq_recv = &m.cq_recv,
            .mr_tx = &m.mr_tx,
            .mr_rx = &m.mr_rx,
            .qp = &m.qp,
            .gid = @splat(0),
            .gid_index = 3,
            .active_mtu = 5,
            .psn = 1,
            .rx_base = @intFromPtr(m.mr_rx.addr.?),
            .rx_len = m.mr_rx.length,
            .recv_stride = 0,
            .max_inline_data = max_inline_data,
        };
    }

    fn fakeStatusStr(_: c_int) callconv(.c) [*:0]const u8 {
        return "mock_wc_error";
    }

    fn pollCq(cq: *vabi.Cq, n: c_int, wc: [*]vabi.Wc) callconv(.c) c_int {
        const ring: *WcRing = @ptrCast(@alignCast(cq.cq_context.?));
        return @intCast(ring.popMany(wc, @intCast(n)));
    }

    fn postSend(qp: *vabi.Qp, wr: *vabi.SendWr, _: *?*vabi.SendWr) callconv(.c) c_int {
        const m: *MockHca = @ptrCast(@alignCast(qp.qp_context.?));
        var cur: ?*vabi.SendWr = wr;
        while (cur) |w| : (cur = w.next) {
            m.last_send_id.store(w.wr_id, .monotonic);
            m.last_send_flags.store(@intCast(w.send_flags), .monotonic);
            m.last_send_opcode.store(@intCast(w.opcode), .monotonic);
            m.last_send_len.store(if (w.num_sge > 0) w.sg_list[0].length else 0, .monotonic);
        }
        _ = m.send_calls.fetchAdd(1, .release);
        return 0;
    }

    fn postRecv(qp: *vabi.Qp, wr: *vabi.RecvWr, _: *?*vabi.RecvWr) callconv(.c) c_int {
        const m: *MockHca = @ptrCast(@alignCast(qp.qp_context.?));
        if (m.observe_shared) |s| {
            if (m.recv_calls.load(.monotonic) == 0) {
                m.done_at_first_recv_post.store(@atomicLoad(u64, &s.slot[m.observe_slot].done, .acquire), .release);
            }
        }
        var cur: ?*vabi.RecvWr = wr;
        var count: usize = 0;
        const rx_base = @intFromPtr(m.mr_rx.addr.?);
        while (cur) |w| : (cur = w.next) {
            count += 1;
            if (count > nic.recv_depth) {
                _ = m.recv_bad_chain.fetchAdd(1, .monotonic);
                break;
            }
            if (w.num_sge != 1 or w.sg_list == null) {
                _ = m.recv_bad_chain.fetchAdd(1, .monotonic);
                continue;
            }
            const sge = w.sg_list.?[0];
            m.last_recv_id.store(w.wr_id, .monotonic);
            m.last_recv_addr.store(sge.addr, .monotonic);
            m.last_recv_len.store(sge.length, .monotonic);
            if (sge.lkey != m.mr_rx.lkey) _ = m.recv_bad_chain.fetchAdd(1, .monotonic);
            if (m.check_slot_rx and (w.wr_id != 0 or sge.addr != rx_base or sge.length != 64)) {
                _ = m.recv_bad_chain.fetchAdd(1, .monotonic);
            }
        }
        m.last_recv_batch.store(count, .monotonic);
        _ = m.recv_wrs.fetchAdd(count, .monotonic);
        _ = m.recv_calls.fetchAdd(1, .release);
        return 0;
    }

    fn pushSendOk(m: *MockHca, q: u64) void {
        var w = std.mem.zeroes(vabi.Wc);
        w.wr_id = q;
        w.status = vabi.wc_success;
        m.send_q.push(w);
    }

    fn pushSendErr(m: *MockHca, q: u64, status: c_int) void {
        var w = std.mem.zeroes(vabi.Wc);
        w.wr_id = q;
        w.status = status;
        m.send_q.push(w);
    }

    fn pushRecvOk(m: *MockHca, q: u64, wire_len: usize) void {
        var w = std.mem.zeroes(vabi.Wc);
        w.wr_id = 0;
        w.status = vabi.wc_success;
        w.opcode = nic.wc_recv_rdma_with_imm;
        w.wc_flags = vabi.wc_with_imm;
        w.imm_data = nic.immediate(q);
        w.byte_len = @intCast(wire_len);
        m.recv_q.push(w);
    }
};

fn waitForU64(ptr: *const u64, expected: u64) !void {
    const t0 = wire.monotonicNs();
    while (@atomicLoad(u64, ptr, .acquire) != expected) {
        if (wire.monotonicNs() - t0 > 2 * std.time.ns_per_s) return error.TestTimeout;
        std.atomic.spinLoopHint();
    }
}

fn waitForUsize(atom: *const std.atomic.Value(usize), expected: usize) !void {
    const t0 = wire.monotonicNs();
    while (atom.load(.acquire) < expected) {
        if (wire.monotonicNs() - t0 > 2 * std.time.ns_per_s) return error.TestTimeout;
        std.atomic.spinLoopHint();
    }
}

fn stageAndDeliverRecv(shared: *Shared, rx: []u8, mock: *MockHca, nslot: u32, slot_bytes: u64, epoch: [16]u8, q: u64, bytes: u64, site: u32) !void {
    const slot: usize = @intCast(q % nslot);
    const base: usize = slot * @as(usize, @intCast(slot_bytes));
    const at: usize = @intCast(nic.trailerAt(bytes));
    const rx_trailer: *nic.Trailer = @ptrCast(@alignCast(rx[base + at ..].ptr));
    rx_trailer.* = .{ .magic = nic.trailer_magic, .epoch = epoch, .q = q, .bytes = bytes, .site = site, .rank = 1 };
    shared.slot[slot].bytes = bytes;
    shared.slot[slot].site = site;
    @atomicStore(u64, &shared.slot[slot].ready, q, .release);
    try waitForUsize(&mock.send_calls, @intCast(q));
    mock.pushRecvOk(q, @intCast(nic.wireLen(bytes)));
}

test "rdma core: publishes done[s] before send ACK while gating done on reaped_send >= q + 1 - nslot for TX reuse" {
    const nslot: u32 = 4;
    const slot_bytes: u64 = 4096;
    const epoch: [16]u8 = @splat(9);
    const bytes: u64 = 128;
    const site: u32 = 7;

    var shared = std.mem.zeroes(Shared);
    var tx: [nslot * slot_bytes]u8 align(64) = @splat(0);
    var rx: [nslot * slot_bytes]u8 align(64) = @splat(0);
    var mock: MockHca = .{};
    mock.init(&tx, &rx);
    var mock_nic = mock.makeNic(256);
    var stop: std.atomic.Value(u32) = .init(0);
    var exchanged: std.atomic.Value(u64) = .init(0);
    var core: Core = .{
        .shared = &shared,
        .tx = &tx,
        .rx = &rx,
        .nslot = nslot,
        .slot_bytes = slot_bytes,
        .nic = &mock_nic,
        .peer_rx = 0x1000_0000,
        .peer_rkey = 0x5555,
        .epoch = epoch,
        .stop = &stop,
        .exchanged = &exchanged,
        .rank = 0,
    };
    const Runner = struct {
        fn run(k: *Core, code: *u32) void {
            code.* = k.run();
        }
    };
    var code: u32 = 99;
    const th = try std.Thread.spawn(.{}, Runner.run, .{ &core, &code });
    errdefer {
        stop.store(1, .release);
        th.join();
    }

    // Gathers 1..3 publish done[s] immediately on recv without waiting for any send ACK.
    for (1..4) |qi| {
        const q: u64 = qi;
        try stageAndDeliverRecv(&shared, &rx, &mock, nslot, slot_bytes, epoch, q, bytes, site);
        try waitForU64(&shared.slot[@intCast(q % nslot)].done, q);
        try testing.expectEqual(@as(u64, 0), @atomicLoad(u64, &core.reaped_send, .acquire));
        try testing.expectEqual(@as(u64, 0), @atomicLoad(u64, &core.sends, .acquire));
    }

    // Gather 4 (q == nslot): publishing done[0] would unlock GPU stage(5) into TX[1] (still in flight for send 1).
    // Verify done[0] stays gated until send 1 is reaped (even though recv 4 has arrived).
    try stageAndDeliverRecv(&shared, &rx, &mock, nslot, slot_bytes, epoch, 4, bytes, site);
    var wait_ts: c.timespec = .{ .sec = 0, .nsec = 5 * std.time.ns_per_ms };
    _ = c.nanosleep(&wait_ts, null);
    try testing.expectEqual(@as(u64, 0), @atomicLoad(u64, &shared.slot[0].done, .acquire));
    try testing.expectEqual(@as(u64, 0), @atomicLoad(u64, &core.reaped_send, .acquire));

    // Release ONLY send 1 (sends 2, 3, 4 remain un-ACKed): done[0] = 4 must publish immediately.
    mock.pushSendOk(1);
    try waitForU64(&shared.slot[0].done, 4);
    try testing.expectEqual(@as(u64, 1), @atomicLoad(u64, &core.reaped_send, .acquire));
    try testing.expectEqual(@as(u64, 1), @atomicLoad(u64, &core.sends, .acquire));

    // Gather 5 reuses TX[1] (safe because reaped_send == 1 >= 5 - 4). Hold send 2; deliver send 3 out of order first.
    try stageAndDeliverRecv(&shared, &rx, &mock, nslot, slot_bytes, epoch, 5, bytes, site);
    mock.pushSendOk(3);
    _ = c.nanosleep(&wait_ts, null);
    // reaped_send must remain 1 (contiguous) and done[1] must stay at 1 (protecting TX[2] for gather 6).
    try testing.expectEqual(@as(u64, 1), @atomicLoad(u64, &core.reaped_send, .acquire));
    try testing.expectEqual(@as(u64, 1), @atomicLoad(u64, &shared.slot[1].done, .acquire));

    // Delivering send 2 advances reaped_send contiguously to 3 and unlocks done[1] = 5 (sends 4 & 5 still in flight).
    mock.pushSendOk(2);
    try waitForU64(&shared.slot[1].done, 5);
    try testing.expectEqual(@as(u64, 3), @atomicLoad(u64, &core.reaped_send, .acquire));

    // Release remaining sends and stop cleanly.
    mock.pushSendOk(4);
    mock.pushSendOk(5);
    try waitForU64(&core.reaped_send, 5);
    stop.store(1, .release);
    th.join();
    try testing.expectEqual(@as(u32, 0), code);
    try testing.expectEqual(@as(u64, 5), exchanged.load(.acquire));
    try testing.expectEqual(@as(u64, 5), core.sends);
    try testing.expectEqual(@as(u64, 5), core.recvs);
    try testing.expectEqual(@as(u64, 5), core.reaped_send);
}

test "rdma core: send-CQ error still surfaces PeerLost via statusCode and raises abort" {
    const nslot: u32 = 4;
    const slot_bytes: u64 = 4096;
    var shared = std.mem.zeroes(Shared);
    var tx: [nslot * slot_bytes]u8 align(64) = @splat(0);
    var rx: [nslot * slot_bytes]u8 align(64) = @splat(0);
    var mock: MockHca = .{};
    mock.init(&tx, &rx);
    var mock_nic = mock.makeNic(256);
    var stop: std.atomic.Value(u32) = .init(0);
    var exchanged: std.atomic.Value(u64) = .init(0);
    var core: Core = .{
        .shared = &shared,
        .tx = &tx,
        .rx = &rx,
        .nslot = nslot,
        .slot_bytes = slot_bytes,
        .nic = &mock_nic,
        .peer_rx = 0x1000_0000,
        .peer_rkey = 0x5555,
        .epoch = @splat(5),
        .stop = &stop,
        .exchanged = &exchanged,
        .rank = 0,
    };
    shared.slot[1].bytes = 128;
    shared.slot[1].site = 7;
    @atomicStore(u64, &shared.slot[1].ready, 1, .release);
    // Queue IBV_WC_RETRY_EXC_ERR (12) on cq_send; recv never arrives.
    mock.pushSendErr(1, 12);
    const code = core.run();
    try testing.expectEqual(@as(u32, 1), code);
    try testing.expectEqual(@as(u32, 1), @atomicLoad(u32, &shared.abort, .acquire));
}

test "rdma nic and core: postRecvs chains up to 32 RecvWrs per doorbell and Core replenishes after done" {
    const nslot: u32 = 4;
    const slot_bytes: u64 = 4096;
    var tx: [nslot * slot_bytes]u8 align(64) = @splat(0);
    var rx: [nslot * slot_bytes]u8 align(64) = @splat(0);
    var mock: MockHca = .{};
    mock.init(&tx, &rx);
    var mock_nic = mock.makeNic(256);

    // Direct postRecvs chaining & boundary checks.
    try mock_nic.postRecvs(0);
    try testing.expectEqual(@as(usize, 0), mock.recv_calls.load(.acquire));

    try mock_nic.postRecvs(16);
    try testing.expectEqual(@as(usize, 1), mock.recv_calls.load(.acquire));
    try testing.expectEqual(@as(usize, 16), mock.recv_wrs.load(.acquire));
    try testing.expectEqual(@as(usize, 16), mock.last_recv_batch.load(.acquire));

    try mock_nic.postRecvs(32);
    try testing.expectEqual(@as(usize, 2), mock.recv_calls.load(.acquire));
    try testing.expectEqual(@as(usize, 48), mock.recv_wrs.load(.acquire));
    try testing.expectEqual(@as(usize, 32), mock.last_recv_batch.load(.acquire));

    // > 32 splits into 32 + 8 (two doorbells).
    try mock_nic.postRecvs(40);
    try testing.expectEqual(@as(usize, 4), mock.recv_calls.load(.acquire));
    try testing.expectEqual(@as(usize, 88), mock.recv_wrs.load(.acquire));
    try testing.expectEqual(@as(usize, 8), mock.last_recv_batch.load(.acquire));
    try testing.expectEqual(@as(usize, 0), mock.recv_bad_chain.load(.acquire));

    try testing.expectError(error.BadSetting, mock_nic.postRecvs(nic.recv_depth + 1));

    // Bulk mode (recv_stride != 0) refuses slot postRecvs while postRecvId remains intact.
    mock_nic.recv_stride = 128;
    mock.check_slot_rx = false;
    try testing.expectError(error.BadSetting, mock_nic.postRecvs(16));
    try mock_nic.postRecvId(5);
    try testing.expectEqual(@as(u64, 5), mock.last_recv_id.load(.acquire));
    try testing.expectEqual(@intFromPtr(&rx) + 5 * 128, mock.last_recv_addr.load(.acquire));
    try testing.expectEqual(@as(u32, 128), mock.last_recv_len.load(.acquire));

    // Core batched replenishment: flush every 16 completions, strictly AFTER publishing done[s] = q.
    var shared = std.mem.zeroes(Shared);
    var mock2: MockHca = .{};
    mock2.init(&tx, &rx);
    mock2.observe_shared = &shared;
    mock2.observe_slot = 16 % nslot;
    var nic2 = mock2.makeNic(256);
    var stop: std.atomic.Value(u32) = .init(0);
    var exchanged: std.atomic.Value(u64) = .init(0);
    const epoch: [16]u8 = @splat(4);
    var core: Core = .{
        .shared = &shared,
        .tx = &tx,
        .rx = &rx,
        .nslot = nslot,
        .slot_bytes = slot_bytes,
        .nic = &nic2,
        .peer_rx = 0x1000_0000,
        .peer_rkey = 0x5555,
        .epoch = epoch,
        .stop = &stop,
        .exchanged = &exchanged,
        .recv_batch = 16,
        .rank = 0,
    };
    const Runner = struct {
        fn run(k: *Core, code: *u32) void {
            code.* = k.run();
        }
    };
    var code: u32 = 99;
    const th = try std.Thread.spawn(.{}, Runner.run, .{ &core, &code });
    errdefer {
        stop.store(1, .release);
        th.join();
    }

    for (1..36) |qi| {
        const q: u64 = qi;
        try stageAndDeliverRecv(&shared, &rx, &mock2, nslot, slot_bytes, epoch, q, 128, 7);
        mock2.pushSendOk(q);
        try waitForU64(&shared.slot[@intCast(q % nslot)].done, q);
        if (qi < 16) {
            try testing.expectEqual(@as(usize, 0), mock2.recv_calls.load(.acquire));
        } else if (qi == 16) {
            try waitForUsize(&mock2.recv_calls, 1);
            try testing.expectEqual(@as(usize, 16), mock2.recv_wrs.load(.acquire));
            try testing.expectEqual(@as(u64, 16), mock2.done_at_first_recv_post.load(.acquire));
        } else if (qi == 32) {
            try waitForUsize(&mock2.recv_calls, 2);
            try testing.expectEqual(@as(usize, 32), mock2.recv_wrs.load(.acquire));
        }
    }
    try waitForU64(&core.reaped_send, 35);
    stop.store(1, .release);
    th.join();
    try testing.expectEqual(@as(u32, 0), code);
    try testing.expectEqual(@as(usize, 2), mock2.recv_calls.load(.acquire));
    try testing.expectEqual(@as(usize, 32), mock2.recv_wrs.load(.acquire));
    try testing.expectEqual(@as(usize, 3), core.pending_recvs);
    try testing.expectEqual(@as(usize, 0), mock2.recv_bad_chain.load(.acquire));
}

test "rdma nic: createQp inline negotiation/fallback and inline flag selection across send paths" {
    var tx: [4096]u8 align(64) = @splat(0);
    var rx: [4096]u8 align(64) = @splat(0);
    var mock: MockHca = .{};
    mock.init(&tx, &rx);

    // Test Nic.createQp: provider accepts requested_max_inline and reports negotiated cap, then rejects and falls back to 0.
    const QpProbe = struct {
        var target_qp: *vabi.Qp = undefined;
        var reject_inline: bool = false;
        var calls: usize = 0;
        var last_req: u32 = 0;

        fn createQp(_: *vabi.Pd, init: *vabi.QpInitAttr) callconv(.c) ?*vabi.Qp {
            calls += 1;
            last_req = init.cap.max_inline_data;
            if (reject_inline and init.cap.max_inline_data > 0) return null;
            if (init.cap.max_inline_data > 0) init.cap.max_inline_data = 512;
            return target_qp;
        }
    };
    QpProbe.target_qp = &mock.qp;
    var api: @FieldType(Nic, "api") = undefined;
    api.ibv_create_qp = QpProbe.createQp;

    var negotiated: u32 = 0;
    QpProbe.reject_inline = false;
    QpProbe.calls = 0;
    _ = try Nic.createQp(api, &mock.pd, &mock.cq_send, &mock.cq_recv, &negotiated);
    try testing.expectEqual(@as(usize, 1), QpProbe.calls);
    try testing.expectEqual(nic.requested_max_inline, QpProbe.last_req);
    try testing.expectEqual(@as(u32, 512), negotiated);

    QpProbe.reject_inline = true;
    QpProbe.calls = 0;
    negotiated = 999;
    _ = try Nic.createQp(api, &mock.pd, &mock.cq_send, &mock.cq_recv, &negotiated);
    try testing.expectEqual(@as(usize, 2), QpProbe.calls);
    try testing.expectEqual(@as(u32, 0), QpProbe.last_req);
    try testing.expectEqual(@as(u32, 0), negotiated);

    // Test send_flags with max_inline_data = 0 (never sets send_inline).
    var n0 = mock.makeNic(0);
    try testing.expectEqual(@as(c_uint, 0), n0.inlineFlag(0));
    try testing.expectEqual(@as(c_uint, 0), n0.inlineFlag(64));
    try n0.postWrite(tx[0..64], 0x2000, 0x4444, 1);
    try testing.expectEqual(@as(u32, vabi.send_signaled), mock.last_send_flags.load(.acquire));
    try n0.postWriteKeys(@intFromPtr(&tx), 0, n0.mr_tx.lkey, 0x2000, 0x4444, 2, 0);
    try testing.expectEqual(@as(u32, vabi.send_signaled), mock.last_send_flags.load(.acquire));
    try n0.postControlAt(0, 128, 3);
    try testing.expectEqual(@as(u32, vabi.send_signaled), mock.last_send_flags.load(.acquire));

    // Test send_flags with max_inline_data = 256 across postWrite, postWriteKeys, postControlAt, and postWrites.
    var n256 = mock.makeNic(256);
    try testing.expectEqual(@as(c_uint, 0), n256.inlineFlag(0));
    try testing.expectEqual(@as(c_uint, vabi.send_inline), n256.inlineFlag(1));
    try testing.expectEqual(@as(c_uint, vabi.send_inline), n256.inlineFlag(256));
    try testing.expectEqual(@as(c_uint, 0), n256.inlineFlag(257));

    try n256.postWrite(tx[0..64], 0x2000, 0x4444, 10);
    try testing.expectEqual(@as(u32, vabi.send_signaled | vabi.send_inline), mock.last_send_flags.load(.acquire));
    try n256.postWrite(tx[0..256], 0x2000, 0x4444, 11);
    try testing.expectEqual(@as(u32, vabi.send_signaled | vabi.send_inline), mock.last_send_flags.load(.acquire));
    try n256.postWrite(tx[0..257], 0x2000, 0x4444, 12);
    try testing.expectEqual(@as(u32, vabi.send_signaled), mock.last_send_flags.load(.acquire));

    try n256.postWriteKeys(@intFromPtr(&tx), 0, n256.mr_tx.lkey, 0x2000, 0x4444, 13, 0);
    try testing.expectEqual(@as(u32, vabi.send_signaled), mock.last_send_flags.load(.acquire));
    try n256.postWriteKeys(@intFromPtr(&tx), 128, n256.mr_tx.lkey, 0x2000, 0x4444, 14, 0);
    try testing.expectEqual(@as(u32, vabi.send_signaled | vabi.send_inline), mock.last_send_flags.load(.acquire));
    // Foreign lkey (e.g., GPU DMA-BUF MR) must never set IBV_SEND_INLINE even when len <= max_inline_data.
    try n256.postWriteKeys(0x8000_0000, 128, n256.mr_tx.lkey ^ 0x1, 0x2000, 0x4444, 140, 0);
    try testing.expectEqual(@as(u32, vabi.send_signaled), mock.last_send_flags.load(.acquire));
    try n256.postWriteKeys(@intFromPtr(&tx), 512, n256.mr_tx.lkey, 0x2000, 0x4444, 15, 0);
    try testing.expectEqual(@as(u32, vabi.send_signaled), mock.last_send_flags.load(.acquire));

    // Bulk READY control message (128 bytes) uses IBV_SEND_INLINE; > 256 bytes does not.
    try n256.postControlAt(0, 128, 16);
    try testing.expectEqual(@as(u32, vabi.send_signaled | vabi.send_inline), mock.last_send_flags.load(.acquire));
    try n256.postControlAt(128, 256, 17);
    try testing.expectEqual(@as(u32, vabi.send_signaled | vabi.send_inline), mock.last_send_flags.load(.acquire));
    try n256.postControlAt(0, 257, 18);
    try testing.expectEqual(@as(u32, vabi.send_signaled), mock.last_send_flags.load(.acquire));

    // Bulk GPU DMA-BUF postWrites must never set IBV_SEND_INLINE (device pointers are not CPU-inlinable).
    const writes = [_]Nic.Write{.{ .address = 0x8000_0000, .len = 128, .lkey = 0x1111, .remote = 0x9000_0000, .rkey = 0x4444, .id = 19, .imm = 0, .signaled = true }};
    try n256.postWrites(&writes);
    try testing.expectEqual(@as(u32, vabi.send_signaled), mock.last_send_flags.load(.acquire));
}
