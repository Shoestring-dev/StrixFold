//! COPY_TAIL through LaneHost: the same reply with it and without, its tails counted in the telemetry only when set.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;

const gpa = std.testing.allocator;

const Box = struct {
    mutex: std.Io.Mutex = .init,
    tokens: std.ArrayList(u32) = .empty,
    telemetry: std.ArrayList(u8) = .empty,
    done: bool = false,

    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *Box = @ptrCast(@alignCast(ctx));
        b.mutex.lockUncancelable(std.testing.io);
        defer b.mutex.unlock(std.testing.io);
        switch (e.*) {
            .tokens => |t| b.tokens.appendSlice(gpa, t) catch {},
            .finished => |f| {
                b.telemetry.appendSlice(gpa, f.stats.telemetry_json) catch {};
                b.done = true;
            },
            else => {},
        }
    }

    fn wait(b: *Box) void {
        while (true) {
            b.mutex.lockUncancelable(std.testing.io);
            const d = b.done;
            b.mutex.unlock(std.testing.io);
            if (d) return;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
    }

    fn deinit(b: *Box) void {
        b.tokens.deinit(gpa);
        b.telemetry.deinit(gpa);
    }
};

const Said = struct { tail_found: u64, tail_rounds: u64, tail_rows: u64, tail_kept: u64 };

/// Sure of its five drafts.
fn sure(_: *anyopaque, _: *lanes.Stream, out: []f64) void {
    for (out, 0..) |*o, j| o.* = 0.99 - 0.01 * @as(f64, @floatFromInt(j));
}

/// One request on a host whose COPY_TAIL is `tail`, its COPY_MATCH the default.
fn serve(tail: []const u8, box: *Box) !void {
    var costs: [16]lanes.config.Cost = undefined;
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 30.0 + 5.0 * @as(f64, @floatFromInt(w)) };
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 6, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 5, .window_costs = costs[0..6], .shared_costs = &costs, .hidden_rows = true, .batch_rows = 16, .max_streams = 4, .draft_probabilities = true, .draft_streams = true }, 16, 15);
    defer cfg.deinit(gpa);
    try std.testing.expect(try cfg.setCopyTail(tail));
    var target: lanes.fake.Fake = .{ .gpa = gpa, .cycle_after = 20, .probe_prompt = 11, .pattern = &.{ 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23 }, .wrong_every = 17, .chance = sure, .chance_ctx = &costs };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2 });
    try host.start();
    defer host.stop();
    const prompt = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5 };
    try host.engine().submit(1, &.{ .prompt = &prompt, .max_tokens = 160 }, .{ .ctx = box, .event = Box.event });
    box.wait();
}

test "COPY_TAIL: the same reply as without, and its tails' counts in the telemetry" {
    var boxes: [2]Box = @splat(.{});
    defer for (&boxes) |*b| b.deinit();
    try serve("0", &boxes[0]);
    try serve("5", &boxes[1]);
    try std.testing.expectEqual(@as(usize, 160), boxes[0].tokens.items.len);
    try std.testing.expectEqualSlices(u32, boxes[0].tokens.items, boxes[1].tokens.items);
    try std.testing.expectEqual(@as(usize, 0), boxes[0].telemetry.items.len); // off: as it was
    const said = try std.json.parseFromSlice(Said, gpa, boxes[1].telemetry.items, .{ .ignore_unknown_fields = true });
    defer said.deinit();
    const v = said.value;
    try std.testing.expect(v.tail_found >= v.tail_rounds and v.tail_rounds > 0);
    try std.testing.expect(v.tail_rows >= v.tail_kept and v.tail_kept > 0);
}
