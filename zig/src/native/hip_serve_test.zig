//! The HIP host's round settings from the environment to a reply, on the fake family.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const Host = @import("hip.zig").Host;

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

/// One request on a fake family through the host's own `serve`, which reads the settings from the environment.
const Reply = struct {
    tokens: std.ArrayList(u32) = .empty,
    telemetry: std.ArrayList(u8) = .empty,
    drafted: u64 = 0,
    done: std.atomic.Value(bool) = .init(false),

    fn deinit(r: *Reply) void {
        r.tokens.deinit(std.testing.allocator);
        r.telemetry.deinit(std.testing.allocator);
    }

    fn release(_: *anyopaque) void {}

    fn event(ctx: *anyopaque, _: api.Id, ev: *const api.Event) void {
        const r: *Reply = @ptrCast(@alignCast(ctx));
        switch (ev.*) {
            .tokens => |t| r.tokens.appendSlice(std.testing.allocator, t) catch {},
            .finished => |f| {
                r.drafted = f.stats.drafted;
                r.telemetry.appendSlice(std.testing.allocator, f.stats.telemetry_json) catch {};
                r.done.store(true, .release);
            },
            else => {},
        }
    }

    /// `drafting`: a head of five drafts, with the facts dsv41 gives (families/dsv41/lanes.zig facts).
    fn get(r: *Reply, target: *lanes.fake.Fake, drafting: bool) !void {
        const gpa = std.testing.allocator;
        var costs: [16]lanes.config.Cost = undefined;
        for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 30.0 + 5.0 * @as(f64, @floatFromInt(w)) };
        const h = try gpa.create(Host);
        defer gpa.destroy(h);
        h.* = .{ .gpa = gpa, .gpu = null, .family = target, .release = release, .inner = target.backend(), .vtable = undefined, .cfg = undefined, .clock = undefined, .core = undefined, .host = undefined };
        try h.serve(std.testing.io, .{ .exact_width = 6, .mtp = drafting, .speculate = drafting, .speculate_early = false, .drafts = 5, .window_costs = costs[0..6], .shared_costs = &costs, .streams_exact = true, .hidden_rows = true, .batch_rows = 16, .max_streams = 4, .draft_probabilities = drafting, .draft_streams = drafting }, 16, .{ .lanes = 2 }, null, null, null, null);
        defer {
            h.host.stop();
            h.core.deinit();
            h.cfg.deinit(gpa);
        }
        const prompt = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5 };
        try h.host.engine().submit(1, &.{ .prompt = &prompt, .max_tokens = 160 }, .{ .ctx = r, .event = event });
        while (!r.done.load(.acquire)) std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        try std.testing.expectEqual(@as(usize, 160), r.tokens.items.len);
    }
};

test "COPY_MATCH from its variable to the copier: the same reply, copies from 8 matching tokens, later or never" {
    var replies: [4]Reply = @splat(.{});
    defer for (&replies) |*r| r.deinit();
    defer _ = unsetenv("TF_LANES_COPY_MATCH");
    for (&replies, [_]?[*:0]const u8{ null, "8", "40", "off" }) |*r, v| {
        _ = if (v) |x| setenv("TF_LANES_COPY_MATCH", x, 1) else unsetenv("TF_LANES_COPY_MATCH");
        var target: lanes.fake.Fake = .{ .gpa = std.testing.allocator, .cycle_after = 0, .probe_prompt = 11, .pattern = &.{ 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23 } };
        defer target.deinit();
        try r.get(&target, false); // no head: every draft is a copied token
        try std.testing.expectEqualSlices(u32, replies[0].tokens.items, r.tokens.items);
    }
    // the reply repeats 13 tokens: a copy opens once a second round of them has matched far enough
    try std.testing.expectEqual(replies[0].drafted, replies[1].drafted);
    try std.testing.expect(replies[0].drafted > replies[2].drafted and replies[2].drafted > 0);
    try std.testing.expectEqual(@as(u64, 0), replies[3].drafted);
}

test "COPY_TAIL from its variable to the reply's counts, through this host's table" {
    const gpa = std.testing.allocator;
    const Sure = struct {
        fn of(_: *anyopaque, _: *lanes.Stream, out: []f64) void {
            for (out, 0..) |*o, j| o.* = 0.99 - 0.01 * @as(f64, @floatFromInt(j));
        }
    };
    const Said = struct { tail_found: u64, tail_rounds: u64, tail_rows: u64, tail_kept: u64 };
    var replies: [2]Reply = @splat(.{});
    defer for (&replies) |*r| r.deinit();
    defer _ = unsetenv("TF_LANES_COPY_TAIL");
    for (&replies, [_][*:0]const u8{ "0", "5" }) |*r, v| { // COPY_MATCH as it is by default
        _ = setenv("TF_LANES_COPY_TAIL", v, 1);
        var target: lanes.fake.Fake = .{ .gpa = gpa, .cycle_after = 20, .probe_prompt = 11, .pattern = &.{ 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23 }, .wrong_every = 17, .chance = Sure.of, .chance_ctx = r };
        defer target.deinit();
        try r.get(&target, true);
    }
    try std.testing.expectEqualSlices(u32, replies[0].tokens.items, replies[1].tokens.items);
    try std.testing.expectEqual(@as(usize, 0), replies[0].telemetry.items.len);
    const said = try std.json.parseFromSlice(Said, gpa, replies[1].telemetry.items, .{ .ignore_unknown_fields = true });
    defer said.deinit();
    const n = said.value;
    try std.testing.expect(n.tail_found >= n.tail_rounds and n.tail_rounds > 0 and n.tail_rows >= n.tail_kept and n.tail_kept > 0);
}
