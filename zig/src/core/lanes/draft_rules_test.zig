//! KEEP_DRAFTS on the fake target: other rows verified for the same replies.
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

test "KEEP_DRAFTS changes no reply: mixed requests through joins and unequal endings, greedy and sampled" {
    const sampling = Sampling{ .seed = 5, .temperature = 0.7, .top_k = 0, .top_p = 0.95 };
    const cases = [_]base.Case{
        .{ .prompt = &p1, .max_new = 900 },
        .{ .prompt = &p2, .sampling = sampling, .max_new = 700 },
        .{ .prompt = &p2, .max_new = 150, .think_budget = 60 },
        .{ .prompt = &p1, .sampling = sampling, .max_new = 90, .drafts = false },
        .{ .prompt = &p1, .max_new = 660 },
        .{ .prompt = &p2, .sampling = sampling, .max_new = 33 },
    };
    var rows: [2]usize = undefined;
    for (&rows, [_]bool{ false, true }) |*count, keep| {
        var cfg = try base.servedModel();
        defer cfg.deinit(gpa);
        try std.testing.expect(cfg.setKeepDrafts(keep));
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
    }
    // the switch does act here: other rows verified for the same replies
    try std.testing.expect(rows[1] != rows[0]);
}

test "KEEP_DRAFTS across the draft bypass: drafts cleared at its load, back below it, none left to a cancelled stream's successor" {
    var cfg = try base.servedModel();
    defer cfg.deinit(gpa);
    try std.testing.expect(cfg.setKeepDrafts(true));
    try base.bypassLoads(&cfg);
}

test "KEEP_DRAFTS with shared rounds of requests without drafts" {
    var cfg = try base.servedModel();
    defer cfg.deinit(gpa);
    try std.testing.expect(cfg.setKeepDrafts(true));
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
}
