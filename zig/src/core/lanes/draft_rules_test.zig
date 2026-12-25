//! KEEP_DRAFTS and RATE_BLEND on the fake target: other rows verified for the same replies.
const std = @import("std");
const base = @import("engine_test.zig");
const Engine = @import("engine.zig").Engine;
const be = @import("backend.zig");
const sm = @import("stream.zig");
const fake = @import("fake.zig");
const Sampling = @import("sampling.zig").Sampling;
const Table = @import("table.zig").Table;

const gpa = std.testing.allocator;
const p1 = base.p1;
const p2 = base.p2;

/// Rounds that take their rows' configured ms and one more, however often the clock is read.
const RowClock = struct {
    target: *const fake.Fake,
    costs: *const Table,
    before: usize = 0,

    fn clock(c: *RowClock) be.Clock {
        return .{ .ptr = c, .vtable = &.{ .start = start, .elapsed_ms = elapsed } };
    }

    fn start(ptr: *anyopaque) void {
        const c: *RowClock = @ptrCast(@alignCast(ptr));
        c.before = c.target.verified_rows;
    }

    fn elapsed(ptr: *anyopaque, _: be.Mark) f64 {
        const c: *RowClock = @ptrCast(@alignCast(ptr));
        return 1.0 + (c.costs.get(@intCast(c.target.verified_rows - c.before)) orelse 0.0);
    }
};

test "KEEP_DRAFTS and RATE_BLEND change no reply: mixed requests through joins and unequal endings, greedy and sampled" {
    const sampling = Sampling{ .seed = 5, .temperature = 0.7, .top_k = 0, .top_p = 0.95 };
    const cases = [_]base.Case{
        .{ .prompt = &p1, .max_new = 900 },
        .{ .prompt = &p2, .sampling = sampling, .max_new = 700 },
        .{ .prompt = &p2, .max_new = 150, .think_budget = 60 },
        .{ .prompt = &p1, .sampling = sampling, .max_new = 90, .drafts = false },
        .{ .prompt = &p1, .max_new = 660 },
        .{ .prompt = &p2, .sampling = sampling, .max_new = 33 },
    };
    var rows: [4]usize = undefined;
    for (&rows, 0..) |*count, mask| {
        var cfg = try base.servedModel();
        defer cfg.deinit(gpa);
        try std.testing.expect(cfg.setKeepDrafts(mask & 1 != 0) and cfg.setRateBlend(mask & 2 != 0));
        var target: fake.Fake = .{ .gpa = gpa, .uneven_chances = true };
        defer target.deinit();
        var clock: RowClock = .{ .target = &target, .costs = &cfg.shared_costs };
        var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
        defer engine.deinit();
        var streams: [cases.len]sm.Stream = undefined;
        for (&streams, cases) |*s, c| s.* = try sm.Stream.init(gpa, .{ .id = "s", .prompt = c.prompt, .max_new = c.max_new, .eos = &.{}, .sampling = c.sampling, .drafts = c.drafts, .think_budget = c.think_budget, .think_close = &.{ 90, 91, 92 }, .think_end = 91 });
        defer for (&streams) |*s| s.deinit(gpa);
        // two at first, then one more every ninth round; the second pauses for a while
        var joined: usize = 0;
        while (joined < 2) : (joined += 1) try engine.addStream(&streams[joined]);
        var steps: usize = 0;
        while (engine.activeCount() > 0 or joined < streams.len) : (steps += 1) {
            if (joined < streams.len and steps % 9 == 8) {
                try engine.addStream(&streams[joined]);
                joined += 1;
            }
            streams[1].paused = steps >= 20 and steps < 40;
            try engine.step();
        }
        try std.testing.expect(target.max_verify_rows <= 16);
        count.* = target.verified_rows;
        for (&streams, cases) |*s, c| {
            try std.testing.expectEqual(@as(usize, c.max_new), s.emitted().len);
            if (c.think_budget == 0) try base.expectFakeHistory(s);
        }
        // (the budget's forced close is not the fake's draw: that reply against the plain decode's)
        const plain = try base.runWithBypass(&.{.{ .prompt = &p2, .max_new = 150, .think_budget = 60, .drafts = false }}, null);
        defer base.free(plain);
        try std.testing.expectEqualSlices(u32, plain[0], streams[2].emitted()[0..plain[0].len]);
        // the rate is learned only with its switch, for each count apart
        try std.testing.expectEqual(mask & 2 != 0, engine.rule.pace.items.len > 1);
    }
    // each switch does act here: other rows verified for the same replies
    try std.testing.expect(rows[1] != rows[0] and rows[2] != rows[0]);
}

test "each switch across the draft bypass: drafts cleared at its load, back below it, none left to a cancelled stream's successor" {
    for ([_]bool{ true, false }) |keep| {
        var cfg = try base.servedModel();
        defer cfg.deinit(gpa);
        try std.testing.expect(cfg.setKeepDrafts(keep) and cfg.setRateBlend(!keep));
        try base.bypassLoads(&cfg);
    }
}

/// The head's chances for a block of five, a test's own.
const Chances = struct {
    now: [5]f64 = .{ 0.99, 0.98, 0.97, 0.96, 0.95 },

    fn of(ctx: *anyopaque, _: *sm.Stream, out: []f64) void {
        const c: *Chances = @ptrCast(@alignCast(ctx));
        @memcpy(out, c.now[0..out.len]);
    }
};

test "RATE_BLEND grants fewer drafts after good rounds and more after poor ones; without it the round alone decides" {
    // 65 learned rounds of six rows land every draft or none, then one whose own best ratio pays for two drafts
    for ([_]bool{ true, false }) |good| for ([_]bool{ false, true }) |blend| {
        var cfg = try base.servedModel();
        defer cfg.deinit(gpa);
        try std.testing.expect(cfg.setRateBlend(blend));
        var chances: Chances = .{};
        var target: fake.Fake = .{ .gpa = gpa, .wrong_every = if (good) 1 << 40 else 1, .chance = Chances.of, .chance_ctx = &chances };
        defer target.deinit();
        var clock: RowClock = .{ .target = &target, .costs = &cfg.shared_costs };
        var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
        defer engine.deinit();
        var s = try sm.Stream.init(gpa, .{ .id = "s", .prompt = &p1, .max_new = 900, .eos = &.{} });
        defer s.deinit(gpa);
        try engine.addStream(&s);
        for (0..66) |_| try engine.step(); // the first round is not learned
        try std.testing.expectEqual(@as(usize, 66 * 6), target.verified_rows);
        try std.testing.expectEqual(@as(f64, 1.0), engine.rule.overheadMs(1));
        const landed: f64 = if (good) 6.0 else 1.0;
        if (blend) try std.testing.expectApproxEqRel(landed / (61.52 + 1.0), engine.rule.longRun(1).?, 1e-9) else try std.testing.expectEqual(@as(?f64, null), engine.rule.longRun(1));
        chances.now = .{ 0.6, 0.35, 0.2, 0.1, 0.05 };
        try engine.step();
        const drafts: usize = if (!blend) 2 else if (good) 1 else 4;
        try std.testing.expectEqual(66 * 6 + 1 + drafts, target.verified_rows);
        while (engine.activeCount() > 0) try engine.step();
        try base.expectFakeHistory(&s);
    };
}

test "KEEP_DRAFTS and RATE_BLEND with shared rounds of requests without drafts" {
    var cfg = try base.servedModel();
    defer cfg.deinit(gpa);
    try std.testing.expect(cfg.setKeepDrafts(true) and cfg.setRateBlend(true));
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    var streams: [2]sm.Stream = undefined;
    for (&streams) |*s| s.* = try sm.Stream.init(gpa, .{ .id = "s", .prompt = &p1, .max_new = 20, .eos = &.{}, .drafts = false });
    defer for (&streams) |*s| s.deinit(gpa);
    for (&streams) |*s| try engine.addStream(s);
    while (engine.activeCount() > 0) try engine.step();
    for (&streams) |*s| try base.expectFakeHistory(s);
    try std.testing.expectEqual(@as(usize, 0), engine.rule.pace.items.len);
}

/// The rounds RATE_BLEND learned from in 11 rounds of one stream.
fn paceRounds(o: struct { frozen: bool = false, capture: bool = false, hopeless: bool = false, force: bool = false, drafts: bool = true, bypass: u32 = 0 }) !u64 {
    var cfg = try base.servedModel();
    defer cfg.deinit(gpa);
    try std.testing.expect(cfg.setRateBlend(true));
    try cfg.setDraftBypassAt(o.bypass);
    cfg.frozen_timing = o.frozen;
    var target: fake.Fake = .{ .gpa = gpa, .capture_rounds = o.capture };
    var chances: Chances = .{ .now = @splat(0.001) };
    if (o.hopeless) {
        target.chance = Chances.of;
        target.chance_ctx = &chances;
    }
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    var s = try sm.Stream.init(gpa, .{ .id = "s", .prompt = &p1, .max_new = 200, .eos = &.{}, .drafts = o.drafts });
    defer s.deinit(gpa);
    try engine.addStream(&s);
    for (0..11) |_| {
        if (o.force) try s.force.append(gpa, 7);
        try engine.step();
    }
    if (o.hopeless) try std.testing.expectEqual(@as(usize, 11), target.verified_rows);
    var rounds: u64 = 0;
    for (engine.rule.pace.items) |p| rounds += p.rounds;
    return rounds;
}

test "RATE_BLEND learns from drafted rounds only, and not at all with frozen timing or the bypass" {
    try std.testing.expectEqual(@as(u64, 10), try paceRounds(.{})); // 11 rounds, the first left out
    try std.testing.expectEqual(@as(u64, 10), try paceRounds(.{ .hopeless = true })); // drafts asked, none worth its row
    try std.testing.expectEqual(@as(u64, 0), try paceRounds(.{ .capture = true }));
    try std.testing.expectEqual(@as(u64, 0), try paceRounds(.{ .force = true }));
    try std.testing.expectEqual(@as(u64, 0), try paceRounds(.{ .drafts = false }));
    try std.testing.expectEqual(@as(u64, 0), try paceRounds(.{ .frozen = true }));
    try std.testing.expectEqual(@as(u64, 0), try paceRounds(.{ .bypass = 2 }));
}

test "RATE_BLEND leaves out the round a reply's end cuts short, not one that ends with its last row" {
    const Stop = struct {
        fn at(ctx: *anyopaque, reply: []const u32) bool {
            const n: *const usize = @ptrCast(@alignCast(ctx));
            return reply.len >= n.*;
        }
    };
    for (13..26) |end| {
        var cfg = try base.servedModel();
        defer cfg.deinit(gpa);
        try std.testing.expect(cfg.setRateBlend(true));
        var chances: Chances = .{};
        var target: fake.Fake = .{ .gpa = gpa, .wrong_every = 1 << 40, .chance = Chances.of, .chance_ctx = &chances };
        defer target.deinit();
        var clock: RowClock = .{ .target = &target, .costs = &cfg.shared_costs };
        var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
        defer engine.deinit();
        var stop = end;
        var s = try sm.Stream.init(gpa, .{ .id = "s", .prompt = &p1, .max_new = 200, .eos = &.{}, .stop_check = .{ .ptr = &stop, .check = Stop.at } });
        defer s.deinit(gpa);
        try engine.addStream(&s);
        while (engine.activeCount() > 0) try engine.step();
        try std.testing.expectEqual(end, s.emitted().len);
        // the first token, then rounds of six: only whole ones after the first are learned
        try std.testing.expectEqual((end - 1) / 6 - 1, engine.rule.pace.items[0].rounds);
        try std.testing.expectEqual((end - 1 + 5) / 6, s.rounds);
    }
}
