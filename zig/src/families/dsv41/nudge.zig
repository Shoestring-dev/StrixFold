//! TF_DS_NUDGE, a test: every decode round's streams changed by a rounding error, the KL check's yardstick
const std = @import("std");
const gpu = @import("gpu");
const prompt = @import("prompt.zig");
const round = @import("round.zig");
const Model = @import("model.zig").Model;

pub const Settings = struct {
    every: bool, // before every layer (2, same), not only before layer 0 (1)
    seed: u16 = 0,
    same: bool = false, // the nudge's way with no value changed

    /// TF_DS_NUDGE and TF_DS_NUDGE_SEED; null when the first is unset, empty or 0.
    pub fn parse(mode: ?[]const u8, seed: ?[]const u8) error{BadSetting}!?Settings {
        const s = std.mem.trim(u8, seed orelse "", " ");
        const n: u16 = if (s.len == 0) 0 else std.fmt.parseInt(u16, s, 10) catch {
            std.log.err("dsv41: TF_DS_NUDGE_SEED takes 0 to 65535, not \"{s}\"", .{s});
            return error.BadSetting;
        };
        const m = mode orelse return null;
        if (m.len == 0 or std.mem.eql(u8, m, "0")) return null;
        if (std.mem.eql(u8, m, "1")) return .{ .every = false, .seed = n };
        if (std.mem.eql(u8, m, "2")) return .{ .every = true, .seed = n };
        if (std.mem.eql(u8, m, "same")) return .{ .every = true, .same = true };
        std.log.err("dsv41: TF_DS_NUDGE takes 0, 1, 2 or same, not \"{s}\"", .{m});
        return error.BadSetting;
    }

    pub fn fromEnv() error{BadSetting}!?Settings {
        const get = struct {
            fn get(name: [*:0]const u8) ?[]const u8 {
                return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
            }
        }.get;
        const x = try parse(get("TF_DS_NUDGE"), get("TF_DS_NUDGE_SEED")) orelse return null;
        if (x.same) {
            std.log.warn("dsv41: TF_DS_NUDGE=same: a test: every decode round goes the nudge's way, unchanged", .{});
            return x;
        }
        std.log.warn("dsv41: TF_DS_NUDGE={d}, TF_DS_NUDGE_SEED={d}: a test: every decode round is changed by a rounding error before {s}", .{ @as(u8, if (x.every) 2 else 1), x.seed, if (x.every) "every layer" else "layer 0" });
        return x;
    }

    /// Its text in the handshake's plan.
    pub fn plan(x: Settings, buf: []u8) ![]const u8 {
        if (x.same) return " nudge=same";
        return std.fmt.bufPrint(buf, " nudge={d}/{d}", .{ @as(u8, if (x.every) 2 else 1), x.seed });
    }
};

pub const Nudge = struct {
    h: []u16, // [rows, hc, hidden]
    layers: usize, // before the first `layers` layers
    seed: u16 = 0,
    same: bool = false,
    run: *const @TypeOf(round.forward) = &round.forward, // (a test's own)
    // the round in hand
    e: *const prompt.Engine = undefined,
    rd: *round.Round = undefined,
    rows: usize = 0,

    /// In round.forward's place. Without graphs, whose launches a probe does not see; the head is the full one.
    pub fn forward(x: *Nudge, m: *Model, rows: round.Rows) !void {
        x.e = &m.eng;
        x.rd = &m.rd;
        x.rows = rows.ids.len;
        try x.run(&m.eng, &m.rd, &m.ch, &m.caches, m.rings, if (m.eh) |*eh| eh else null, &.{}, rows, m.context_cap, .{ .ctx = x, .at = seen, .anchor = anchor }, null);
    }

    fn seen(_: *anyopaque, _: round.Point, _: usize, _: u64) anyerror!bool {
        return true;
    }

    /// False: a pending post still goes over the streams.
    fn anchor(ctx: *anyopaque, layer: usize, dev: u64, _: u64) anyerror!bool {
        const x: *Nudge = @ptrCast(@alignCast(ctx));
        if (layer >= x.layers) return false;
        try x.rd.joinSide(x.e);
        try x.e.s.synchronize();
        const width = x.e.c.hc * x.e.c.hidden;
        const h = x.h[0 .. x.rows * width];
        try gpu.copyD2H(x.e.d, std.mem.sliceAsBytes(h), dev);
        if (!x.same) for (0..x.rows) |r| step(h[r * width ..][0..width], (@as(u64, x.seed) << 16) + (layer << 8) + r);
        try gpu.copyH2D(x.e.d, dev, std.mem.sliceAsBytes(h));
        return false;
    }
};

/// A quarter of the bf16 values, chosen by `seed`, one step up or down: about 2.6e-3 of the whole.
pub fn step(h: []u16, seed: u64) void {
    for (h, 0..) |*v, i| {
        const x = std.hash.int((seed << 32) + i);
        const size = v.* & 0x7fff;
        if (x & 3 != 0 or size < 0x100 or size >= 0x7f7f) continue; // (zeros, the smallest, the largest: left)
        if (x & 4 != 0) v.* += 1 else v.* -= 1;
    }
}

const t = std.testing;

fn value(b: u16) f64 {
    return @as(f32, @bitCast(@as(u32, b) << 16));
}

test "a nudge: the same values every time, one bf16 step, between 2e-3 and 3e-3 of the streams, another seed's others" {
    const gpa = t.allocator;
    const h = try gpa.alloc(u16, 3 * 20480);
    defer gpa.free(h);
    var prng: std.Random.DefaultPrng = .init(1);
    const a, const b, const c = .{ h[0..20480], h[20480..][0..20480], h[2 * 20480 ..][0..20480] };
    for (a) |*v| v.* = @truncate(@as(u32, @bitCast(prng.random().floatNorm(f32))) >> 16);
    a[0] = 0;
    @memcpy(b, a);
    @memcpy(c, a);
    step(b, 5);
    step(c, 5);
    try t.expectEqualSlices(u16, b, c);
    var moved: usize = 0;
    var d2: f64 = 0;
    var h2: f64 = 0;
    for (a, b) |x, y| {
        try t.expect(@max(x, y) - @min(x, y) <= 1);
        moved += @intFromBool(x != y);
        d2 += (value(x) - value(y)) * (value(x) - value(y));
        h2 += value(x) * value(x);
    }
    const size = @sqrt(d2 / h2);
    try t.expect(size > 2e-3 and size < 3e-3);
    try t.expect(b[0] == 0 and moved > a.len / 5 and moved < a.len * 3 / 10);
    @memcpy(c, a);
    step(c, 6);
    try t.expect(!std.mem.eql(u16, b, c));
}

test "TF_DS_NUDGE's settings: off by default, a wrong one refused, the plan tells mode and seed" {
    for ([_]?[]const u8{ null, "", "0" }) |v| try t.expect(try Settings.parse(v, "7") == null);
    var buf: [16]u8 = undefined;
    try t.expectEqualStrings(" nudge=2/65535", try (try Settings.parse("2", "65535")).?.plan(&buf));
    try t.expectEqualStrings(" nudge=same", try (try Settings.parse("same", null)).?.plan(&buf));
    try t.expectEqualStrings(" nudge=1/0", try (try Settings.parse("1", null)).?.plan(&buf));
}
