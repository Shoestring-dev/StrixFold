//! TF_DS_PREFILL_KL, a test: forced texts' prompts read plainly, nudged or with a planted error (docs/KL-CHECK.md)
const std = @import("std");
const gpu = @import("gpu");
const prompt = @import("prompt.zig");

/// Only chunks of this many rows and more are changed.
pub const least_rows = 1024;
/// A nudged pass changes the streams before every one of these layers of the encoder.
pub const nudge_every = 4;
pub const max_passes = 8;
pub const most_text = 80;
/// ChunkFrame.pass of a prompt that is no forced text (the start's probe): read plainly.
pub const no_pass = 0xff;

pub const Planted = struct { layer: u8, from: u16, to: u16, steps: u8 };
pub const Pass = union(enum) { plain, nudge: u16, planted: Planted };

pub const Settings = struct {
    passes: [max_passes]Pass = undefined,
    n: usize = 0,
    encoder: usize, // its layers: a chunk read whole and one read in halves change in these alone
    text: []const u8, // as given: the handshake's plan compares it

    /// `encoder`: its layers. error.BadSetting on anything but the list above.
    pub fn parse(text: []const u8, encoder: usize) error{BadSetting}!Settings {
        if (text.len > most_text) return error.BadSetting;
        var s: Settings = .{ .encoder = encoder, .text = text };
        var it = std.mem.splitScalar(u8, text, ',');
        while (it.next()) |w| {
            if (s.n == max_passes or w.len == 0) return error.BadSetting;
            s.passes[s.n] = if (std.mem.eql(u8, w, "-")) .plain else if (w[0] == 'e') .{ .planted = try planted(w[1..], encoder) } else .{ .nudge = int(u16, w) orelse return error.BadSetting };
            s.n += 1;
        }
        return s;
    }

    fn planted(text: []const u8, encoder: usize) error{BadSetting}!Planted {
        var it = std.mem.splitScalar(u8, text, ':');
        const e: Planted = .{
            .layer = int(u8, it.next() orelse "") orelse return error.BadSetting,
            .from = int(u16, it.next() orelse "") orelse return error.BadSetting,
            .to = int(u16, it.next() orelse "") orelse return error.BadSetting,
            .steps = int(u8, it.next() orelse "") orelse return error.BadSetting,
        };
        if (it.next() != null or e.layer >= encoder or e.from >= e.to or e.steps == 0 or e.steps > 64) return error.BadSetting;
        return e;
    }

    fn int(comptime T: type, w: []const u8) ?T {
        for (w) |ch| if (!std.ascii.isDigit(ch)) return null;
        return std.fmt.parseInt(T, w, 10) catch null;
    }
};

/// TF_DS_PREFILL_KL: null when unset or empty: nothing below is ever reached. disk: whether kept states go to disk.
pub fn settings(encoder: usize, disk: bool) error{BadSetting}!?Settings {
    const text = std.mem.span(std.c.getenv("TF_DS_PREFILL_KL") orelse return null);
    if (text.len == 0) return null;
    const s = Settings.parse(text, encoder) catch return refused("not a list of -, seeds and eLAYER:FROM:TO:STEPS: {s}", .{text});
    if (gpu.backend != .hip) return refused("a test of the HIP build", .{});
    if (disk) return refused("a changed prompt's states must never reach the disk cache: TF_DS_PROMPT_DISK_GIB must be 0", .{});
    std.log.warn("dsv41: TF_DS_PREFILL_KL={s}: a test: the forced texts are read {d} times, and - is the only pass whose prompts are read unchanged", .{ text, s.n });
    return s;
}

fn refused(comptime fmt: []const u8, args: anytype) error{BadSetting} {
    std.log.err("dsv41: TF_DS_PREFILL_KL: " ++ fmt, args);
    return error.BadSetting;
}

/// Who takes the logits of a chunk's rows (rank 0, a forced text): rows [start, start + n) of the prompt.
pub const Sink = struct {
    ctx: *anyopaque,
    take: *const fn (ctx: *anyopaque, start: usize, n: usize, logits: []const f32) anyerror!void,
};

pub const Run = struct {
    set: Settings,
    pass: u8 = no_pass, // of the prompt in hand
    on: bool = false, // the chunk in hand is one the pass changes
    start: usize = 0, // its first row's position
    sink: ?Sink = null,
    host: ?gpu.HostBuffer = null, // a half chunk's streams, pinned

    pub fn close(x: *Run) void {
        if (x.host) |*b| b.free();
        x.host = null;
    }

    fn what(x: *const Run) Pass {
        return if (x.pass < x.set.n) x.set.passes[x.pass] else .plain;
    }

    /// Before the chunk of n rows from position `start`.
    pub fn begin(x: *Run, start: usize, n: usize, pictures: bool) void {
        x.start = start;
        x.on = n >= least_rows and !pictures and x.what() != .plain;
    }

    /// Whether this chunk changes before layer li: the caller then ends its pending gathers and drains the stream.
    pub fn changes(x: *const Run, li: usize) bool {
        if (!x.on or li >= x.set.encoder) return false;
        return switch (x.what()) {
            .plain => false,
            .nudge => li % nudge_every == 0,
            .planted => |e| li == e.layer,
        };
    }

    /// The streams of `ch` (the chunk in hand, or its half) changed before layer li. The stream is idle.
    pub fn apply(x: *Run, e: *const prompt.Engine, ch: *const prompt.Chunk, li: usize) !void {
        const width = e.c.hc * e.c.hidden;
        const bytes = ch.n * width * 2;
        if (x.host) |*b| if (b.slice(u8).len < bytes) x.close();
        if (x.host == null) x.host = try gpu.HostBuffer.alloc(e.d, @max(bytes, ch.cap * width * 2));
        const h = x.host.?.slice(u16)[0 .. ch.n * width];
        try gpu.copyD2H(e.d, std.mem.sliceAsBytes(h), ch.h);
        x.onHost(h, width, ch.start, li);
        try gpu.copyH2D(e.d, ch.h, std.mem.sliceAsBytes(h)[0..bytes]);
    }

    /// Rows h [n, width] of the chunk in hand, the first at position `at` of the prompt.
    fn onHost(x: *const Run, h: []u16, width: usize, at: usize, li: usize) void {
        change(x.what(), h, width, at, at - x.start, li);
    }
};

/// Rows h [n, width], the first at position `at` of the prompt and row `row0` of its chunk.
fn change(p: Pass, h: []u16, width: usize, at: usize, row0: usize, li: usize) void {
    for (0..h.len / width) |r| {
        const row = h[r * width ..][0..width];
        switch (p) {
            .plain => {},
            .nudge => |seed| move(row, key(seed, li, at + r), 1, false),
            .planted => |e| if (row0 + r >= e.from and row0 + r < e.to) move(row, key(0, li, at + r), e.steps, true),
        }
    }
}

fn key(seed: u64, li: usize, at: usize) u64 {
    return std.hash.int((seed << 48) ^ (@as(u64, li) << 40) ^ at);
}

const lanes = 16;
const V = @Vector(lanes, u32);

/// A quarter of the values (all: every one) `steps` bf16 steps up or down. Zeros, the smallest and the largest stay.
fn move(row: []u16, k: u64, steps: u8, all: bool) void {
    const k0: V = @splat(@truncate(k));
    const k1: V = @splat(@truncate(k >> 32 | 1));
    const mul: V = @splat(0x9E3779B1);
    const mix: V = @splat(0x85EBCA77);
    const by: @Vector(lanes, u16) = @splat(steps);
    const lo: @Vector(lanes, u16) = @splat(0x100);
    const hi: @Vector(lanes, u16) = @splat(0x7f00);
    var i: usize = 0;
    var count: V = std.simd.iota(u32, lanes);
    std.debug.assert(row.len % lanes == 0);
    while (i < row.len) : (i += lanes) {
        var x = (count ^ k0) *% mul;
        x ^= x >> @splat(15);
        x = (x +% k1) *% mix;
        x ^= x >> @splat(13);
        x *%= mul;
        x ^= x >> @splat(16);
        const v: @Vector(lanes, u16) = row[i..][0..lanes].*;
        const size = v & @as(@Vector(lanes, u16), @splat(0x7fff));
        const zero: V = @splat(0);
        const chosen = if (all) @as(@Vector(lanes, bool), @splat(true)) else (x & @as(V, @splat(3))) == zero;
        const fits = @select(bool, size >= lo, size < hi, @as(@Vector(lanes, bool), @splat(false)));
        const up = (x & @as(V, @splat(4))) != zero;
        const moved = @select(u16, up, v +% by, v -% by);
        row[i..][0..lanes].* = @select(u16, @select(bool, chosen, fits, @as(@Vector(lanes, bool), @splat(false))), moved, v);
        count +%= @splat(lanes);
    }
}

// ---- tests ----

const t = std.testing;

fn value(b: u16) f64 {
    return @as(f32, @bitCast(@as(u32, b) << 16));
}

/// The change's size, relative.
fn relative(was: []const u16, now: []const u16) f64 {
    var d: f64 = 0;
    var s: f64 = 0;
    for (was, now) |a, b| {
        d += (value(b) - value(a)) * (value(b) - value(a));
        s += value(a) * value(a);
    }
    return @sqrt(d / s);
}

test "TF_DS_PREFILL_KL's list" {
    const s = try Settings.parse("-,0,65535,e19:0:2048:64", 20);
    try t.expectEqual(@as(usize, 4), s.n);
    try t.expect(s.passes[0] == .plain and s.passes[1].nudge == 0 and s.passes[2].nudge == 65535);
    try t.expectEqual(Planted{ .layer = 19, .from = 0, .to = 2048, .steps = 64 }, s.passes[3].planted);
    for ([_][]const u8{ "", ",", "-,", "65536", "+1", "1_0", " 1", "--", "e20:0:1:1", "e1:5:5:1", "e1:0:9", "e1:0:9:0", "e1:0:9:65", "e1:0:9:1:1", "e", "-,-,-,-,-,-,-,-,-" }) |bad|
        try t.expectError(error.BadSetting, Settings.parse(bad, 20));
}

test "a nudge is a rounding: a quarter of the values one step, as many up as down; by seed, layer and position, not by the chunk's cut" {
    const width = 4 * 5120;
    const n = 6;
    const gpa = t.allocator;
    const was = try gpa.alloc(u16, n * width);
    defer gpa.free(was);
    var prng: std.Random.DefaultPrng = .init(5);
    for (was) |*v| v.* = @truncate(@as(u32, @bitCast(prng.random().floatNorm(f32) * 3)) >> 16);
    was[0] = 0;
    was[1] = 0x8000;
    was[2] = 0x7f7f;
    was[3] = 0xff7f;
    const now = try gpa.dupe(u16, was);
    defer gpa.free(now);
    change(.{ .nudge = 7 }, now, width, 1000, 0, 4);
    var moved: usize = 0;
    var up: usize = 0;
    var both: usize = 0; // moved in this row and in the one before it: a pattern of its own a row
    for (was, now, 0..) |a, b, i| {
        if (a == b) continue;
        try t.expect(b == a + 1 or b + 1 == a);
        moved += 1;
        up += @intFromBool(b > a);
        if (i >= width) both += @intFromBool(was[i - width] != now[i - width]);
    }
    const all: f64 = @floatFromInt(was.len);
    try t.expectApproxEqAbs(0.25, @as(f64, @floatFromInt(moved)) / all, 0.005);
    try t.expectApproxEqAbs(0.5, @as(f64, @floatFromInt(up)) / @as(f64, @floatFromInt(moved)), 0.01);
    try t.expectApproxEqAbs(1.0 / 16.0, @as(f64, @floatFromInt(both)) / @as(f64, @floatFromInt((n - 1) * width)), 0.004);
    try t.expectEqualSlices(u16, was[0..4], now[0..4]);
    // the decode check's nudge has the same size (nudge.zig)
    try t.expect(relative(was[width..], now[width..]) > 2.4e-3 and relative(was[width..], now[width..]) < 3.1e-3);
    // the same rows as two pieces
    const cut = try gpa.dupe(u16, was);
    defer gpa.free(cut);
    change(.{ .nudge = 7 }, cut[0 .. 2 * width], width, 1000, 0, 4);
    change(.{ .nudge = 7 }, cut[2 * width ..], width, 1002, 2, 4);
    try t.expectEqualSlices(u16, now, cut);
    // another seed, layer or place: another pattern
    for ([_][3]usize{ .{ 8, 4, 1000 }, .{ 7, 8, 1000 }, .{ 7, 4, 1001 } }) |o| {
        @memcpy(cut, was);
        change(.{ .nudge = @intCast(o[0]) }, cut, width, o[2], 0, o[1]);
        try t.expect(!std.mem.eql(u16, now, cut));
    }
    @memcpy(cut, was);
    change(.plain, cut, width, 1000, 0, 4);
    try t.expectEqualSlices(u16, was, cut);
}

test "a planted error changes its rows of the chunk alone, by its steps" {
    const width = 64;
    const was: [8 * width]u16 = @splat(0x4000);
    var now = was;
    change(.{ .planted = .{ .layer = 3, .from = 101, .to = 103, .steps = 8 } }, &now, width, 5000, 100, 3);
    for (was, now, 0..) |a, b, i| {
        const row = i / width;
        if (row == 1 or row == 2) try t.expect(b == a + 8 or b + 8 == a) else try t.expectEqual(a, b);
    }
}

test "which chunks and layers a pass changes" {
    var x: Run = .{ .set = try Settings.parse("-,3,e5:0:9:1", 20) };
    for ([_]u8{ no_pass, 0, 1, 2 }) |pass| for ([_]usize{ 1023, 1024, 2048 }) |n| for ([_]bool{ false, true }) |pictures| {
        x.pass = pass;
        x.begin(0, n, pictures);
        for (0..20) |li| {
            const want = n >= 1024 and !pictures and ((pass == 1 and li % 4 == 0) or (pass == 2 and li == 5));
            try t.expectEqual(want, x.changes(li));
        }
    };
}

test "a chunk read whole, through all layers, and in halves, through the encoder's, is changed alike" {
    const width = 32;
    const n = 1030;
    var x: Run = .{ .set = try Settings.parse("3,e19:512:530:2,-", 20) };
    for (0..3) |pass| {
        var whole: [n * width]u16 = @splat(0x4000);
        var halves = whole;
        x.pass = @intCast(pass);
        x.begin(4096, n, false);
        var changed: usize = 0;
        for (0..40) |li| if (x.changes(li)) { // (Model.fillWhole)
            x.onHost(&whole, width, 4096, li);
            changed += 1;
        };
        for (0..20) |li| if (x.changes(li)) { // (Model.fillSplit)
            x.onHost(halves[0 .. 517 * width], width, 4096, li);
            x.onHost(halves[517 * width ..], width, 4096 + 517, li);
        };
        try t.expectEqual(([_]usize{ 5, 1, 0 })[pass], changed);
        try t.expectEqualSlices(u16, &whole, &halves);
    }
}
