//! TF_DS_NON_BOS_GUARD: the 22 experts DeepSeek-V4.1-Flash-1214 keeps for position 0 (yudian0504, sglang#58929).
const std = @import("std");

pub const layers = 40;
pub const experts = 384;
pub const masked: f32 = -10000.0; // their routing bias at every later position; position 0 keeps the checkpoint's

const Pair = struct { layer: usize, expert: usize };
pub const spine = blk: {
    const table = [_][2]usize{
        .{ 15, 355 }, .{ 16, 3 },   .{ 18, 147 }, .{ 20, 180 }, .{ 21, 320 }, .{ 22, 121 }, .{ 23, 268 }, .{ 24, 339 },
        .{ 25, 244 }, .{ 26, 170 }, .{ 27, 223 }, .{ 28, 7 },   .{ 29, 18 },  .{ 29, 243 }, .{ 30, 50 },  .{ 31, 370 },
        .{ 33, 332 }, .{ 34, 344 }, .{ 35, 282 }, .{ 35, 316 }, .{ 35, 364 }, .{ 37, 290 },
    };
    var out: [table.len]Pair = undefined;
    for (table, &out) |t, *o| o.* = .{ .layer = t[0], .expert = t[1] };
    break :blk out;
};

/// TF_DS_NON_BOS_GUARD's value: unset, empty and 0 are off.
pub fn parse(v: ?[]const u8) error{BadSetting}!bool {
    const s = v orelse return false;
    if (s.len == 0 or std.mem.eql(u8, s, "0")) return false;
    if (std.mem.eql(u8, s, "1")) return true;
    return error.BadSetting;
}

/// The table names experts of a 40-layer, 384-expert trunk: no other shape is served with it.
pub fn fits(layer_count: usize, expert_count: usize) bool {
    return layer_count == layers and expert_count == experts;
}

pub fn affects(layer: usize) bool {
    for (spine) |p| if (p.layer == layer) return true;
    return false;
}

/// `bias` (a layer's, as read back from the device) with its spine experts masked, in place.
pub fn mask(layer: usize, bias: *[experts]f32) void {
    for (spine) |p| if (p.layer == layer) {
        bias[p.expert] = masked;
    };
}

test "TF_DS_NON_BOS_GUARD: unset, empty and 0 are off, 1 is on, anything else is refused" {
    for ([_]?[]const u8{ null, "", "0" }) |v| try std.testing.expect(!try parse(v));
    try std.testing.expect(try parse("1"));
    for ([_][]const u8{ "2", "on", "true", " 1", "check" }) |v| try std.testing.expectError(error.BadSetting, parse(v));
}

test "the guard's table: 22 experts in 19 layers, in order, inside the only shape it is served with" {
    try std.testing.expectEqual(@as(usize, 22), spine.len);
    var hit: usize = 0;
    for (0..layers) |l| hit += @intFromBool(affects(l));
    try std.testing.expectEqual(@as(usize, 19), hit);
    for (spine) |p| try std.testing.expect(p.layer < layers and p.expert < experts);
    for (spine[0 .. spine.len - 1], spine[1..]) |a, b| {
        try std.testing.expect(a.layer < b.layer or (a.layer == b.layer and a.expert < b.expert));
    }
    try std.testing.expect(fits(40, 384));
    try std.testing.expect(!fits(43, 384) and !fits(40, 256));
}

test "a masked bias differs from the checkpoint's at the layer's own experts only, bit for bit" {
    var original: [experts]f32 = undefined;
    for (&original, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i)) * 0.25 - 40.0;
    original[1] = -0.0;
    original[2] = std.math.nan(f32);
    for (0..layers) |l| {
        var bias = original;
        mask(l, &bias);
        for (bias, original, 0..) |b, o, x| {
            const own = for (spine) |p| {
                if (p.layer == l and p.expert == x) break true;
            } else false;
            const want: f32 = if (own) masked else o;
            try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(b)));
        }
    }
}
