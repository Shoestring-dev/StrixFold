//! What a forced row keeps of its logits (forced.zig, a test): the likeliest tokens and their log chances
const std = @import("std");
const Meta = @import("forced.zig").Meta;

/// Whether a comes behind b: the smaller logit, of two equal ones the later token.
fn behind(logits: []const f32, a: u32, b: u32) bool {
    return logits[a] < logits[b] or (logits[a] == logits[b] and a > b);
}

/// The ids.len largest logits' tokens, the largest first.
pub fn likeliest(logits: []const f32, ids: []u32) void {
    // a heap with the last of them at its top; then taken apart from its end
    for (ids, 0..) |*v, i| v.* = @intCast(i);
    var i = ids.len / 2;
    while (i > 0) {
        i -= 1;
        sink(logits, ids, i);
    }
    for (ids.len..logits.len) |t| if (behind(logits, ids[0], @intCast(t))) {
        ids[0] = @intCast(t);
        sink(logits, ids, 0);
    };
    var n = ids.len;
    while (n > 1) {
        n -= 1;
        std.mem.swap(u32, &ids[0], &ids[n]);
        sink(logits, ids[0..n], 0);
    }
}

fn sink(logits: []const f32, heap: []u32, from: usize) void {
    var i = from;
    while (true) {
        var c = 2 * i + 1;
        if (c >= heap.len) return;
        if (c + 1 < heap.len and behind(logits, heap[c + 1], heap[c])) c += 1;
        if (!behind(logits, heap[c], heap[i])) return;
        std.mem.swap(u32, &heap[c], &heap[i]);
        i = c;
    }
}

/// The log chances of `ids`, of m.target and of the two likeliest, and the chance of every token not in `ids`.
pub fn measure(logits: []const f32, ids: []const u32, listed: []bool, m: *Meta, lps: []f32) void {
    @memset(lps, std.math.nan(f32));
    for (logits) |v| if (!std.math.isFinite(v)) {
        m.done = 2;
        return;
    };
    var top: [2]u32 = if (behind(logits, 0, 1)) .{ 1, 0 } else .{ 0, 1 };
    for (2..logits.len) |i| {
        if (logits[i] > logits[top[0]]) {
            top[1] = top[0]; // (not in one literal: it would be written over first)
            top[0] = @intCast(i);
        } else if (logits[i] > logits[top[1]]) top[1] = @intCast(i);
    }
    for (ids) |id| listed[id] = true;
    defer for (ids) |id| {
        listed[id] = false;
    };
    const max = logits[top[0]];
    var in: f64 = 0; // both without the likeliest's 1, so that a sure word's log chance keeps its digits
    var out: f64 = 0;
    for (logits, listed, 0..) |v, l, i| {
        if (i == top[0]) continue;
        const e: f64 = @exp(v - max);
        if (l) in += e else out += e;
    }
    const z = std.math.log1p(in + out);
    if (!listed[top[0]]) out += 1;
    const lp = struct {
        fn of(v: f32, most: f32, log_z: f64) f32 {
            return @floatCast(@as(f64, v) - most - log_z);
        }
    }.of;
    for (ids, lps) |id, *p| p.* = lp(logits[id], max, z);
    m.target_lp = lp(logits[m.target], max, z);
    m.top = top;
    m.top_lp = .{ lp(max, max, z), lp(logits[top[1]], max, z) };
    m.rest = @floatCast(out / @exp(z));
}

const t_ = std.testing;

test "the likeliest tokens and their chances are a full sort's, ties by token; what is not listed adds up to the rest" {
    const n = 5000;
    var logits: [n]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(3);
    for (&logits) |*v| v.* = @round(prng.random().floatNorm(f32) * 40) / 8; // (many equal ones)
    var order: [n]u32 = undefined;
    for (&order, 0..) |*o, i| o.* = @intCast(i);
    std.mem.sort(u32, &order, @as([]const f32, &logits), struct {
        fn less(l: []const f32, a: u32, b: u32) bool {
            return behind(l, b, a);
        }
    }.less);
    var listed: [n]bool = @splat(false);
    for ([_]usize{ 2, 3, 64, 1000, n }) |k| {
        var ids: [n]u32 = undefined;
        likeliest(&logits, ids[0..k]);
        try t_.expectEqualSlices(u32, order[0..k], ids[0..k]);
        var lps: [n]f32 = undefined;
        var m: Meta = .{ .text = 0, .j = 0, .round = 0, .rows = 1, .row = 0, .width = 1, .at = 0, .streams = 1, .ms = 0, .target = 77 };
        measure(&logits, ids[0..k], &listed, &m, lps[0..k]);
        var z: f64 = 0;
        for (logits) |v| z += @exp(@as(f64, v));
        var sum: f64 = m.rest;
        for (ids[0..k], lps[0..k]) |id, p| {
            try t_.expectApproxEqAbs(@as(f64, logits[id]) - @log(z), p, 1e-5);
            sum += @exp(@as(f64, p));
        }
        try t_.expectApproxEqAbs(@as(f64, 1), sum, 1e-6);
        try t_.expect(m.top[0] == order[0] and m.top[1] == order[1] and m.top_lp[0] == lps[0] and m.done == 1);
        try t_.expectApproxEqAbs(@as(f64, logits[77]) - @log(z), m.target_lp, 1e-5);
        // the same from a list that lacks the likeliest: another run's
        if (k == 64) {
            measure(&logits, order[1..65], &listed, &m, lps[0..64]);
            sum = m.rest;
            for (lps[0..64]) |p| sum += @exp(@as(f64, p));
            try t_.expectApproxEqAbs(@as(f64, 1), sum, 1e-6);
        }
        for (listed) |l| try t_.expect(!l);
    }
    logits[9] = std.math.nan(f32);
    var m: Meta = .{ .text = 0, .j = 0, .round = 0, .rows = 1, .row = 0, .width = 1, .at = 0, .streams = 1, .ms = 0, .target = 77 };
    var lps: [2]f32 = undefined;
    measure(&logits, order[0..2], &listed, &m, &lps);
    try t_.expect(m.done == 2 and std.math.isNan(lps[0]) and std.math.isNan(m.target_lp));
}

test "a sure word's log chance keeps its digits" {
    var logits: [100]f32 = @splat(-30);
    logits[4] = 0;
    var listed: [100]bool = @splat(false);
    var m: Meta = .{ .text = 0, .j = 0, .round = 0, .rows = 1, .row = 0, .width = 1, .at = 0, .streams = 1, .ms = 0, .target = 4 };
    var lps: [2]f32 = undefined;
    measure(&logits, &.{ 4, 0 }, &listed, &m, &lps);
    const want = 99 * @exp(@as(f64, -30));
    try t_.expectApproxEqRel(-want, @as(f64, m.target_lp), 1e-6);
    try t_.expectApproxEqRel(want * 98 / 99, @as(f64, m.rest), 1e-6);
}
