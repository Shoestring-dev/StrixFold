//! tf-dsv41-card-link: the card link's checks and times, with no GPU. Loopback, or rank0 and rank1 on two machines.
const std = @import("std");
const slab = @import("card/slab.zig");
const net = @import("link.zig");
const core = @import("card/link_core.zig");
const play = @import("card/link_play.zig");
const fill = @import("card/fill_slab.zig");
const fill_play = @import("card/fill_play.zig");
const linux = std.os.linux;
const us = std.time.ns_per_us;

const max_sets = 4;

const Args = struct {
    rank: ?u32 = null, // null: loopback, both
    ip: ?[4]u8 = null,
    ip2: ?[4]u8 = null,
    port: u16 = 29720,
    cpus: [max_sets][8]?u16 = @splat(@splat(null)),
    sets: usize = 1,
    play_cpu: ?u16 = null,
    rounds: usize = 300,
    chunks: usize = 0,
};

fn usage() u8 {
    std.debug.print("usage: tf-dsv41-card-link loopback|rank0|rank1 [--ip A] [--ip2 B] [--port P] [--cpus S,R[,S2,R2][:S,R,S2,R2..]] [--play-cpu N] [--rounds N] [--chunks N]\n", .{});
    return 2;
}

pub fn main(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    const argv = try init.minimal.args.toSlice(a);
    if (argv.len < 2) return usage();
    var o: Args = .{};
    if (std.mem.eql(u8, argv[1], "rank0")) o.rank = 0 else if (std.mem.eql(u8, argv[1], "rank1")) o.rank = 1 else if (!std.mem.eql(u8, argv[1], "loopback")) return usage();
    var i: usize = 2;
    while (i + 1 < argv.len) : (i += 2) {
        const k = argv[i];
        const v = argv[i + 1];
        if (std.mem.eql(u8, k, "--ip")) {
            o.ip = try net.parseIp(v);
        } else if (std.mem.eql(u8, k, "--ip2")) {
            o.ip2 = try net.parseIp(v);
        } else if (std.mem.eql(u8, k, "--port")) {
            o.port = try std.fmt.parseInt(u16, v, 10);
        } else if (std.mem.eql(u8, k, "--play-cpu")) {
            o.play_cpu = try std.fmt.parseInt(u16, v, 10);
        } else if (std.mem.eql(u8, k, "--rounds")) {
            o.rounds = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, k, "--chunks")) {
            o.chunks = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, k, "--cpus")) {
            var sets = std.mem.splitScalar(u8, v, ':');
            o.sets = 0;
            while (sets.next()) |set| : (o.sets += 1) {
                if (o.sets == max_sets) return usage();
                var it = std.mem.splitScalar(u8, set, ',');
                for (&o.cpus[o.sets]) |*c| c.* = if (it.next()) |n| try std.fmt.parseInt(u16, n, 10) else break;
            }
        } else return usage();
    }
    if (i != argv.len or (o.rank == null) != (o.ip == null) or (o.rank == null and o.ip2 != null) or (o.sets > 1 and o.ip2 == null) or (o.chunks > 0 and o.rank != null and o.ip2 == null)) return usage();
    if (o.rank) |r| {
        try run(init.io, r, &o, null);
        return 0;
    }
    var clock: play.Clock = .{ .x_took = .init(std.heap.c_allocator) };
    var other: anyerror!void = {};
    const th = try std.Thread.spawn(.{}, struct {
        fn f(io: std.Io, x: *const Args, c: *play.Clock, e: *anyerror!void) void {
            e.* = run(io, 1, x, c);
        }
    }.f, .{ init.io, &o, &clock, &other });
    const mine = run(init.io, 0, &o, &clock);
    th.join();
    try mine;
    try other;
    return 0;
}

const Pattern = struct {
    name: []const u8,
    rounds: u32,
    /// both ranks asleep before a round, as while the drafter runs
    idle_ns: u64 = 0,
    /// rank 0 tells rank 1 to begin, as its verify frame does
    meet: bool = true,
    /// a layer's work on the GPUs: before every x but layer 0's, and before layer 0's
    gap_ns: u64 = 0,
    first_ns: u64 = 0,
    rows: []const u32 = &.{ 1, 2, 3, 4, 6, 8 },
};
/// The first is a round as it will be. The others tell what layer 0 costs, and why.
const patterns = [_]Pattern{
    .{ .name = "after 5 ms asleep, 300 us of work before every x", .rounds = 40, .idle_ns = 5000 * us, .gap_ns = 300 * us, .first_ns = 300 * us },
    .{ .name = "the same, layer 0's x at once", .rounds = 25, .idle_ns = 5000 * us, .gap_ns = 300 * us },
    .{ .name = "the same, and rank 1 begins when it wakes, not when rank 0 does", .rounds = 25, .idle_ns = 5000 * us, .gap_ns = 300 * us, .meet = false, .rows = &.{ 1, 4 } },
    .{ .name = "no work, no sleep", .rounds = 60 },
};

fn run(io: std.Io, rank: u32, o: *const Args, clock: ?*play.Clock) !void {
    if (o.play_cpu) |cpu| {
        var set: linux.cpu_set_t = @splat(0);
        set[cpu / @bitSizeOf(usize)] = @as(usize, 1) << @intCast(cpu % @bitSizeOf(usize));
        try linux.sched_setaffinity(0, &set);
    }
    const gpa = std.heap.c_allocator;
    const t0 = core.monotonicNs();
    if (o.chunks > 0) return runChunks(io, gpa, rank, o);
    for (0..o.sets) |set| try runSet(io, gpa, rank, o, set, clock);
    std.debug.print("rank {d}: {d} ms in all\n", .{ rank, (core.monotonicNs() - t0) / std.time.ns_per_ms });
}

/// One set of cores: links of its own.
fn runSet(io: std.Io, gpa: std.mem.Allocator, rank: u32, o: *const Args, set: usize, clock: ?*play.Clock) !void {
    const home: [4]u8 = .{ 127, 0, 0, 1 };
    const ip2 = if (o.rank == null) home else o.ip2;
    const n: usize = if (ip2 != null) 2 else 1;
    const cpus = o.cpus[set][if (o.rank == null) 4 * rank else 0..][0..4].*;
    if (rank == 0 or clock == null) std.debug.print("\n==== cores {any}\n", .{cpus});
    // ends[0]: one cable, ends[1]: both
    var ends: [2]play.End = undefined;
    for (0..n) |k| {
        const mem = try slab.Slab.map(); // (the process' end unmaps it)
        mem.init(rank, 10 * std.time.ns_per_s);
        ends[k] = .{ .mem = mem, .link = core.Core.open(gpa, io, mem, .{
            .rank = rank,
            .ip = o.ip orelse home,
            .ip2 = if (k == 0) null else ip2,
            .port = o.port + @as(u16, @intCast(6 * set + 2 * k)),
            .progress_ns = 2 * std.time.ns_per_s,
            .cpus = cpus,
            .identity = try std.fmt.allocPrint(gpa, "bench=3 rounds={d} links={d} sets={d}", .{ o.rounds, n, o.sets }),
        }) catch |e| {
            for (ends[0..k]) |x| x.link.close();
            return e;
        } };
    }
    defer for (ends[0..n]) |e| e.link.close();

    var epoch: u32 = 0;
    if (set == 0) {
        const t0 = core.monotonicNs();
        for (ends[0..n], 0..) |e, k| try play.soak(rank, e, 1, o.rounds, 77 + k);
        epoch = @intCast(o.rounds);
        if (rank == 0) std.debug.print("{d} random rounds a link with states between them, every byte right: {d} ms\n", .{ o.rounds, (core.monotonicNs() - t0) / std.time.ns_per_ms });
    }

    var t = play.Times.init(gpa);
    var wake: @TypeOf(t.wake) = .init(gpa);
    for (patterns, 0..) |p, which| {
        if (set > 0 and which > 0 and which < patterns.len - 1) continue;
        if (rank == 0 or clock == null) std.debug.print("\n{s}; us, p50 / p99 / max\n", .{p.name});
        for (p.rows) |rows| for (ends[0..n], 1..) |e, cables| {
            if (set > 0 and cables == 1) continue;
            t.clear();
            for (0..p.rounds + 2) |k| {
                epoch += 1;
                if (p.idle_ns > 0) core.sleepNs(p.idle_ns);
                if (p.meet) try play.meet(rank, e);
                // (the first two rounds of a shape only warm it)
                try play.round(rank, e, &play.desc(epoch, 2 * rows, true), .{ .check = false, .gap_ns = p.gap_ns, .first_ns = p.first_ns, .clock = clock, .times = if (k < 2) null else &t });
            }
            if (p.idle_ns > 0) try wake.appendSlice(t.wake.items);
            if (rank == 1) {
                if (clock != null) continue;
                std.debug.print("{d} rows, {d} cable(s): begin() to layer 0's x", .{ rows, cables });
                show(&t.first);
                std.debug.print("\n", .{});
                continue;
            }
            std.debug.print("{d} rows, {d} cable(s): trip", .{ rows, cables });
            show(&t.trip);
            std.debug.print("; layer 0", .{});
            show(&t.first);
            if (clock) |c| {
                std.debug.print("; one way x", .{});
                show(&c.x_took);
                std.debug.print(", part", .{});
                show(&t.part);
                c.x_took.clearRetainingCapacity();
            }
            std.debug.print("\n", .{});
        };
    }
    std.debug.print("rank {d}: begin() to a thread's first look after 5 ms asleep", .{rank});
    show(&wake);
    std.debug.print(" us\n", .{});
}

/// Prompt chunks on both cables, on the first set of cores.
fn runChunks(io: std.Io, gpa: std.mem.Allocator, rank: u32, o: *const Args) !void {
    const home: [4]u8 = .{ 127, 0, 0, 1 };
    const mem = try slab.Slab.map(); // (the process' end unmaps both)
    mem.init(rank, 10 * std.time.ns_per_s);
    const chunks = try fill.Fill.map(rank);
    chunks.init(rank, 10 * std.time.ns_per_s);
    const l = try core.Core.open(gpa, io, mem, .{
        .rank = rank,
        .ip = o.ip orelse home,
        .ip2 = if (o.rank == null) home else o.ip2,
        .port = o.port,
        .progress_ns = 2 * std.time.ns_per_s,
        .cpus = o.cpus[0][if (o.rank == null) 4 * rank else 0..][0..4].*,
        .identity = try std.fmt.allocPrint(gpa, "bench=4 chunks={d}", .{o.chunks}),
    });
    defer l.close();
    try l.attach(chunks.s);
    const e: fill_play.End = .{ .mem = chunks, .link = l };
    var epoch: u32 = 0;
    const took = try gpa.alloc(u64, o.chunks);
    for ([_]usize{ 1024, 1500, 2048 }) |rows| for ([_]enum { checked, played, flood }{ .checked, .played, .flood }) |what| {
        const n = if (what == .checked) 1 else o.chunks;
        const x = fill_play.shape(1, rows, 128);
        for (took[0..n]) |*ns| {
            epoch += 1;
            var y = x;
            y.epoch = epoch;
            try play.meet(rank, .{ .mem = mem, .link = l });
            const t0 = core.monotonicNs();
            if (what == .flood) {
                ns.* = try fill_play.flood(rank, e, &y);
            } else {
                try fill_play.chunk(rank, e, &y, .{ .check = what == .checked });
                ns.* = core.monotonicNs() - t0;
            }
        }
        if (rank == 1) continue;
        std.mem.sort(u64, took[0..n], {}, std.sort.asc(u64));
        const ns: f64 = @floatFromInt(took[n / 2]);
        const out: f64 = @floatFromInt(fill_play.sent(&x, 0, 0, 1, std.math.maxInt(u16)));
        const back: f64 = @floatFromInt(fill_play.sent(&x, 1, 0, 1, std.math.maxInt(u16)));
        std.debug.print("{d} rows, {s}: {d} chunk(s), median {d:.1} ms, {d:.2} ms a layer; {d:.2} GB/s out, {d:.2} back\n", .{ rows, switch (what) {
            .checked => "every byte checked",
            .played => "no work, flags in order",
            .flood => "every flag up at once",
        }, n, ns / 1e6, ns / 1e6 / fill.layers, out / ns, back / ns });
    };
}

fn show(l: anytype) void {
    const v = l.items;
    if (v.len == 0) return std.debug.print(" -", .{});
    std.mem.sort(u64, v, {}, std.sort.asc(u64));
    std.debug.print(" {d:.1} / {d:.1} / {d:.1}", .{ micros(v[v.len / 2]), micros(v[v.len * 99 / 100]), micros(v[v.len - 1]) });
}

fn micros(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / us;
}

test {
    _ = @import("card/link_test.zig");
    _ = @import("card/link_fill_test.zig");
}
