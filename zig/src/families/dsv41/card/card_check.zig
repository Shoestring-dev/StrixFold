//! The checks of a start that run on the card: the flags' way there and back, then whole rounds of made-up inputs.
const std = @import("std");
const api = @import("api.zig");
const slab = @import("slab.zig");
const glue = @import("glue.zig");
const Impl = @import("card.zig").Impl;
const Io = std.Io;

pub const round_trips = 1000;

/// The host raises a flag, the card's poll copies the data after it and its publish answers: 1,000 times.
pub fn roundTrips(c: *Impl, io: Io) !void {
    const m = c.mem;
    const a = &c.s.grp[0];
    var ns: [round_trips]u64 = undefined;
    const sum = m.span(.{ .off = slab.sum_off, .len = slab.part_row });
    const x = m.span(.{ .off = slab.x_off, .len = slab.x_row });
    for (&ns, 1..) |*n, i| {
        const epoch: u32 = @intCast(i);
        const at: glue.At = .{ .slab = c.s.slab_at, .state = c.s.status, .wait_ns = c.s.wait_ns, .epoch = epoch, .group = 0, .start = 0, .rows = 1 };
        try c.s.poll(0, glue.pollSum(at, 0, a.G));
        try c.s.publish(0, glue.publishX(at, 0, a.G, a.pick, a.wts));
        @memset(sum, @truncate(i));
        // the poll runs by now or soon: what is timed is the flags' way, not the launches
        const wait = Io.Timestamp.now(io, .awake);
        while (wait.durationTo(Io.Timestamp.now(io, .awake)).nanoseconds < 20_000) std.atomic.spinLoopHint();
        const t = Io.Timestamp.now(io, .awake);
        m.raise(slab.flagAt(.ret, 0, 0), epoch);
        while (true) {
            const now: u64 = @intCast(t.durationTo(Io.Timestamp.now(io, .awake)).nanoseconds);
            if (m.isUp(slab.flagAt(.pub_x, 0, 0), epoch)) {
                n.* = now;
                break;
            }
            if (now > c.s.wait_ns or m.failed()) {
                std.log.err("dsv41: card: flag round trip {d} did not come back in {d} ms", .{ i, now / 1_000_000 });
                return error.FlagLate;
            }
        }
        if (!std.mem.allEqual(u8, x, @truncate(i))) return error.FlagBeforeData;
    }
    try c.ctx.synchronize();
    std.mem.sort(u64, &ns, {}, std.sort.asc(u64));
    std.log.info("dsv41: card: {d} flag round trips: median {d:.1} us, the longest {d:.1} us", .{ round_trips, us(ns[round_trips / 2]), us(ns[round_trips - 1]) });
}

fn us(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e3;
}

/// Two made-up rows on an empty state, in two groups and in one, in the smallest bucket and a larger one: all agree.
pub fn replay(c: *Impl) !void {
    const m = c.mem;
    var rng: std.Random.DefaultPrng = .init(41);
    const r = rng.random();
    for (m.at([2 * slab.hidden]u16, slab.emb_off)) |*x| x.* = bf16(0.05 * r.floatNorm(f32));
    for (0..slab.engram_layers) |j| for (m.at([2 * slab.engram_k]u16, slab.engram_off + j * slab.engram_step)) |*x| {
        x.* = bf16(r.floatNorm(f32));
    };
    var sums: [2][slab.hidden]f32 = undefined;
    for (&sums) |*s| for (s) |*x| {
        x.* = 0.02 * r.floatNorm(f32);
    };
    const card = c.card();
    const first = try c.gpa.create([2 * slab.vocab]f32);
    defer c.gpa.destroy(first);
    const logit = m.at([2 * slab.vocab]f32, slab.logits_off);
    var epoch: u32 = m.desc().epoch;
    const deep: u32 = @intCast(@min(c.s.keys, 65536));
    for ([_]struct { groups: u32, bucket: u32, head: slab.HeadOut }{
        .{ .groups = 2, .bucket = 1024, .head = .candidates },
        .{ .groups = 1, .bucket = 1024, .head = .argmax },
        .{ .groups = 2, .bucket = deep, .head = .full },
        .{ .groups = 1, .bucket = deep, .head = .full },
    }, 0..) |v, n| {
        try c.enter();
        try c.zeroStore();
        epoch = @max(epoch, round_trips) + 1;
        var d: api.Desc = .{ .epoch = epoch, .rows = 2, .groups = v.groups, .start = .{ 0, 1 }, .count = if (v.groups == 2) .{ 1, 1 } else .{ 2, 0 }, .head = @backingInt(v.head), .want = if (v.head == .candidates) 24 else 0, .taps = 1, .engram = if (c.s.engram) slab.engram_layers else 0, .streams = 1, .bucket = v.bucket };
        d.pos[1] = 1;
        d.end = @splat(@intCast(c.pool));
        for (0..2) |i| {
            const off = if (v.groups == 2) i * slab.part_step else i * slab.part_row;
            m.at([slab.hidden]f32, slab.sum_off + off).* = sums[i];
        }
        m.publish(d);
        for (0..v.groups) |g| for (0..slab.layers) |l| m.raise(slab.flagAt(.ret, g, l), epoch);
        for (0..slab.engram_layers) |j| m.raise(slab.flagAt(.engram, 0, j), epoch);
        try card.queueRound(&d);
        try card.finish();
        try card.check();
        try card.logits(2);
        // the first two rounds differ from the last two in the ids an unfilled index holds, which nothing may read
        if (n == 0) first.* = logit.* else if (!std.mem.eql(u8, std.mem.asBytes(first), std.mem.asBytes(logit))) {
            std.log.err("dsv41: card: the start's round {d} (groups {d}, bucket {d}) gives other logits than the first", .{ n, v.groups, v.bucket });
            return error.CardRoundDiffers;
        }
    }
    for (0..2) |i| {
        const row = first[i * slab.vocab ..][0..slab.vocab];
        const top = std.mem.findMax(f32, row);
        if (!std.math.isFinite(row[top])) return error.CardRoundNotFinite;
        std.log.info("dsv41: card: the start's round, row {d}: token {d}, logit {d:.6}", .{ i, top, row[top] });
    }
}

fn bf16(x: f32) u16 {
    return @intCast(@as(u32, @bitCast(x)) >> 16);
}
