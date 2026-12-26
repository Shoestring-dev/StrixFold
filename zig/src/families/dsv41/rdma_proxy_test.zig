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

// E810/irdma: accept RECV (128) with WITH_IMM as well
test "a write with immediate completes as RECV (128) or RECV_RDMA_WITH_IMM (129), both need WITH_IMM" {
    try testing.expect(nic.isImmRecv(128, 2));
    try testing.expect(nic.isImmRecv(129, 2));
    try testing.expect(!nic.isImmRecv(128, 0));
    try testing.expect(!nic.isImmRecv(129, 0));
    try testing.expect(!nic.isImmRecv(0, 2)); // a send completion with WITH_IMM is not a receive
    try testing.expect(!nic.isImmRecv(2, 2));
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

test "rail plan: one rail needs none of the three settings, two need all three, anything between is refused by name" {
    try testing.expect(nic.railPlan(false, 0, false) == .one);
    try testing.expect(nic.railPlan(true, 16, true) == .two);
    // threshold 0 with the rest set: the second QP would never be used
    const zero = nic.railPlan(true, 0, true);
    try testing.expect(zero == .refused);
    try testing.expect(std.mem.indexOf(u8, zero.refused, "TF_COLL_PROXY_STRIPE_KIB") != null);
    // the old single-rail refusals: a stripe setting alone is still refused
    try testing.expect(std.mem.indexOf(u8, nic.railPlan(false, 16, false).refused, "TF_TP_STRIPE") != null);
    try testing.expect(std.mem.indexOf(u8, nic.railPlan(true, 16, false).refused, "TF_RDMA_DEVICES2") != null);
    try testing.expect(nic.railPlan(true, 0, false) == .refused);
    try testing.expect(nic.railPlan(false, 0, true) == .refused);
    try testing.expect(nic.railPlan(false, 16, true) == .refused);
}

test "the wire bytes of a split gather: halves rounded to 64, nothing lost, the trailer in the second part" {
    for ([_]u64{ 0, 1, 1000, 16384, 20480, 65536, 4_136_960, 4_456_448 - 64 }) |bytes| {
        const len = nic.wireLen(bytes);
        const s = nic.splitWire(len);
        try testing.expectEqual(len, s.first + s.second);
        try testing.expectEqual(@as(u64, 0), s.first % 64);
        try testing.expect(s.first <= s.second + 64);
        if (bytes >= 1024) try testing.expect(s.second >= 64 and s.first >= 64); // both rails carry something
        try testing.expect(s.first <= nic.trailerAt(bytes) or bytes == 0); // the trailer is never in the first part
    }
    try testing.expectEqual(@as(u64, 10304), nic.splitWire(nic.wireLen(20480)).first); // 20544 / 2 = 10272, up to 10304
}

test "the second rail's device is picked from a per-rank list, like TF_RDMA_DEVICES" {
    var buf: [64]u8 = undefined;
    try testing.expectEqualStrings("rocep100s0f1", nic.pickDevice("rocep100s0f1", &buf, 0).?);
    try testing.expectEqualStrings("rocep100s0f1", nic.pickDevice("rocep100s0f1", &buf, 1).?);
    try testing.expectEqualStrings("b", nic.pickDevice("a,b", &buf, 1).?);
    try testing.expect(nic.pickDevice("a,b", &buf, 2) == null);
    try testing.expect(nic.pickDevice("", &buf, 0) == null);
}

fn testInfo(qpn: u32) nic.Info {
    return .{ .qpn = qpn, .psn = qpn + 1, .rkey = qpn + 2, .gid = @splat(@truncate(qpn)), .active_mtu = 5, .nslot = 8, .rx_base = 0x1000 * qpn, .rx_len = 8 << 20, .slot_bytes = 1 << 20 };
}

test "Info frames: one rail is the old single Info, two rails round-trip both QPs, a different rail count is refused" {
    var buf: [nic.max_rails * @sizeOf(nic.Info)]u8 = undefined;
    const one = [_]nic.Info{testInfo(7)};
    const two = [_]nic.Info{ testInfo(7), testInfo(9) };
    // one rail: exactly the bytes the single-rail code sent
    try testing.expectEqualSlices(u8, std.mem.asBytes(&one[0]), nic.encodeInfos(&buf, &one));
    var got1: [1]nic.Info = undefined;
    try nic.decodeInfos(nic.encodeInfos(&buf, &one), &one, &got1);
    try testing.expectEqual(@as(u32, 7), got1[0].qpn);
    // two rails: both QPs and both rkeys come back in order
    const frame = nic.encodeInfos(&buf, &two);
    try testing.expectEqual(@as(usize, 2 * @sizeOf(nic.Info)), frame.len);
    var got2: [2]nic.Info = undefined;
    try nic.decodeInfos(frame, &two, &got2);
    try testing.expectEqual(@as(u32, 7), got2[0].qpn);
    try testing.expectEqual(@as(u32, 9), got2[1].qpn);
    try testing.expectEqual(@as(u32, 11), got2[1].rkey);
    try testing.expectEqual(@as(u64, 0x9000), got2[1].rx_base);
    // rail counts differ in either direction
    try testing.expectError(error.RailsDiffer, nic.decodeInfos(frame, &one, &got1));
    try testing.expectError(error.RailsDiffer, nic.decodeInfos(nic.encodeInfos(&buf, &one), &two, &got2));
    // a torn frame, a wrong magic, a different slot geometry on the second rail only
    try testing.expectError(error.BadInfo, nic.decodeInfos(frame[0..70], &two, &got2));
    try testing.expectError(error.BadInfo, nic.decodeInfos(frame[0..0], &two, &got2));
    var bad = two;
    bad[1].magic = 1;
    try testing.expectError(error.BadInfo, nic.decodeInfos(nic.encodeInfos(&buf, &bad), &two, &got2));
    bad = two;
    bad[1].nslot = 4;
    try testing.expectError(error.Mismatch, nic.decodeInfos(nic.encodeInfos(&buf, &bad), &two, &got2));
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
    /// the second rail's QP (two-rail tests)
    nic2: ?Nic = null,
    core: Core = undefined,
    stop: std.atomic.Value(u32) = .init(0),
    exchanged: std.atomic.Value(u64) = .init(0),
    code: u32 = 0,
    alive: bool = true,

    fn runCore(r: *TestRank) void {
        r.code = r.core.run();
    }

    fn toErr(r: *TestRank) void {
        r.nic.toErr();
        if (r.nic2) |*n2| n2.toErr();
    }

    fn kill(r: *TestRank) void {
        if (r.alive) {
            r.nic.close();
            if (r.nic2) |*n2| n2.close();
        }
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

/// testPair plus a second QP per rank on TF_RDMA_TEST_DEVICE2 (a different device from the first: its own PD and
/// registrations of the same slab), gathers from `stripe_min` payload bytes cut over both; null without both devices.
fn testPair2(nslot: u32, slot_bytes: u64, progress_ns: u64, stripe_min: u64) !?Pair {
    const dev2 = c.getenv("TF_RDMA_TEST_DEVICE2") orelse return null;
    var p = (try testPair(nslot, slot_bytes, progress_ns)) orelse return null;
    errdefer p.close();
    const gid_index = try nic.parseGidIndex(if (c.getenv("TF_RDMA_GID_INDEX")) |v| std.mem.span(v) else null);
    for (p.rk) |r| r.nic2 = try Nic.open(&p.v, std.mem.span(dev2), gid_index, r.tx, r.rx);
    for (p.rk, 0..) |r, i| {
        const peer = p.rk[1 - i];
        try r.nic2.?.connect(peer.nic2.?.info(nslot, slot_bytes));
        r.core.nic2 = &r.nic2.?;
        r.core.peer_rx2 = peer.nic2.?.rx_base;
        r.core.peer_rkey2 = peer.nic2.?.mr_rx.rkey;
        r.core.stripe_min = stripe_min;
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
    for (p.rk) |r| r.toErr(); // a core waiting for a completion that never comes leaves at once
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

test "rdma two rails (TF_RDMA_TEST_DEVICE and TF_RDMA_TEST_DEVICE2): split gathers are byte-verified, small ones stay on rail 1" {
    // sizes run 1000..25000 B (bytesOf): with the threshold at 8192 both kinds occur
    var p = (try testPair2(4, 32768, 2 * std.time.ns_per_s, 8192)) orelse return error.SkipZigTest;
    defer p.close();
    var g = p.gpus(1400);
    try runBoth(&p, &g);
    try testing.expectEqual(@as(usize, 0), g[0].bad + g[1].bad);
    for (p.rk) |r| {
        try testing.expectEqual(@as(u32, 0), r.code);
        try testing.expectEqual(@as(u64, 1400), r.exchanged.load(.acquire));
        // sends and receives are counted per completion: one per rail used by a gather
        var split: u64 = 0;
        for (1..1401) |q| split += @intFromBool(@as(u64, 1000 + (q % 7) * 4096) >= 8192);
        try testing.expectEqual(1400 + split, r.core.sends);
        try testing.expectEqual(1400 + split, r.core.recvs);
    }
}

test "rdma two rails: a dead peer on the second rail fails the call promptly with PeerLost, not at the progress deadline" {
    var p = (try testPair2(4, 32768, 20 * std.time.ns_per_s, 8192)) orelse return error.SkipZigTest;
    defer p.close();
    // rank 1's second QP goes to ERR; rank 0 stages a split gather (20480 B) and must see the rail-2 failure
    p.rk[1].nic2.?.toErr();
    p.rk[0].shared.slot[1].bytes = 20480;
    p.rk[0].shared.slot[1].site = (@as(u32, @intFromEnum(coll.Phase.round_attn)) << 16) | 3;
    @atomicStore(u64, &p.rk[0].shared.slot[1].ready, 1, .release);
    const t0 = wire.monotonicNs();
    const code = p.rk[0].core.run();
    const waited = wire.monotonicNs() - t0;
    try testing.expect(code == 1 or code == 5);
    try testing.expect(waited < 8 * std.time.ns_per_s);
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

test "index selections below the legacy slot threshold still use DMA-BUF without rerouting ordinary gathers" {
    const t = std.testing;
    const Rp = @import("rdma_proxy.zig").RdmaProxy;
    const cap = 4352 * 1024 - 256;
    try t.expect(Rp.bulkFor(.prompt_index, 4 << 20, cap, true));
    try t.expect(Rp.bulkFor(.prompt_index, 2 << 20, cap, true));
    try t.expect(!Rp.bulkFor(.prompt_index, 4 << 20, cap, false));
    try t.expect(!Rp.bulkFor(.prompt_index, 0, cap, true));
    try t.expect(!Rp.bulkFor(.prompt_attn, 4 << 20, cap, true));
    try t.expect(Rp.bulkFor(.prompt_attn, 32 << 20, cap, true));
    try t.expect(Rp.bulkFor(.prompt_attn, 32 << 20, cap, false));
    try t.expectEqual(@as(u16, 15), @backingInt(@import("coll.zig").Phase.prompt_index));
}
