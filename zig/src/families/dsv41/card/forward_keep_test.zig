//! A reply's kept states with the card: its rows reach both ranks' HIP before they are copied, or the pair ends.
const std = @import("std");
const gpu = @import("gpu");
const api = @import("api.zig");
const rig = @import("forward_rig.zig");
const Rig = rig.Rig;
const Log = rig.Log;
const Chat = rig.Chat;
const t = std.testing;

test "a state kept inside a reply: the card's rows since the last one reach both ranks' HIP before it is copied" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var x: Chat = undefined;
    try x.init();
    defer x.deinit();
    try x.save(130, 128);
    // (push checks that rank 1 has the frame already)
    try Log.expect(&.{ .push, .image_back, .push, .pool_back, .push, .kept });
    try t.expectEqual(3, Rig.wire.items.len);
    try t.expectEqual(api.state.Move{ .slot = 3, .base = 8192, .from = 100, .to = 128 }, Chat.move(0));
    Log.reset();
    try x.save(258, 256);
    try Log.expect(&.{ .push, .image_back, .push, .pool_back, .push, .kept });
    try t.expectEqual(api.state.Move{ .slot = 3, .base = 8192, .from = 128, .to = 256 }, Chat.move(3));
    try x.follow();
    try Log.expect(&.{ .pull, .kept, .pull, .kept }); // each state's bytes first, then its copy
    try t.expectEqual(0, Rig.wire.items.len);
    for (&x.r) |*r| try t.expect(r.j.side.slots[3].owner == .card and r.j.side.slots[3].hip_to == 256 and !r.j.side.mem.failed());
}

test "a state of a slot the iGPUs own, or with the card off, is copied as ever: no byte on the card's link" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    for ([_]bool{ true, false }) |card| {
        var x: Chat = undefined;
        try x.init();
        defer x.deinit();
        for (&x.r) |*r| if (card) try r.m.fillBegin(3, 8192) else {
            r.m.card = null;
        };
        x.on(0);
        try x.save(130, 128);
        try Log.expect(&.{.kept});
        try x.follow();
        try t.expectEqual(0, Rig.wire.items.len);
        try t.expect(Log.got[0] == .kept);
    }
}

/// Rank 0 with a state move that fails and a device that never comes to its end: every free would wait forever.
fn failedMove() noreturn {
    var x: Chat = undefined;
    x.init() catch std.c._exit(90);
    x.r[0].f.driver.api.hipFree = struct {
        fn never(_: ?*anyopaque) callconv(.c) gpu.abi.Result {
            for (Log.got[0..Log.n]) |e| if (e == .kept) std.c._exit(91); // (copied all the same)
            while (true) _ = std.c.nanosleep(&.{ .sec = 60, .nsec = 0 }, null);
        }
    }.never;
    Log.fail = .image_back;
    x.save(130, 128) catch {};
    std.c._exit(92);
}

test "rank 0: a move that fails while a reply's state is kept ends the pair before anything waits for the device" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const pair_exit = @import("../pair_exit.zig");
    try t.expectEqual(@as(?u8, pair_exit.code), try pair_exit.statusUnderHeldFini(failedMove, 10_000));
}

test "rank 1: a move that fails keeps nothing and takes no buffer; with its stream stuck the device counts as failed" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const Stuck = struct {
        var on = false;
        var buffers: usize = 0;
        fn query(_: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
            return if (on) gpu.abi.error_not_ready else 0;
        }
        fn take(p: *?*anyopaque, n: usize) callconv(.c) gpu.abi.Result {
            buffers += 1;
            return Rig.malloc(p, n);
        }
    };
    for ([_]bool{ false, true }) |stuck| {
        var x: Chat = undefined;
        try x.init();
        defer x.deinit();
        try x.save(130, 128);
        if (!stuck) Rig.wire.items.len = 1; // rank 1 gets the Move and no more
        Stuck.on = stuck;
        Stuck.buffers = 0;
        x.r[1].f.driver.api.hipStreamQuery = Stuck.query;
        x.r[1].f.driver.api.hipMalloc = Stuck.take;
        try t.expect(!x.r[1].m.contextFailed());
        try t.expectError(error.CollectiveFailed, x.follow());
        try t.expect(Stuck.buffers == 0 and x.r[1].j.side.mem.failed());
        for (Log.got[0..Log.n]) |e| try t.expect(e != .kept);
        try t.expectEqual(stuck, x.r[1].m.contextFailed()); // (lanes_main then leaves without Model.close)
    }
}

test "rank 1: a state's own copy that fails after the move ends the pair: rank 0 may have kept it" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var x: Chat = undefined;
    try x.init();
    defer x.deinit();
    try x.save(130, 128);
    x.r[1].f.driver.api.hipMemcpyDtoDAsync = struct {
        fn no(_: ?*anyopaque, _: ?*anyopaque, _: usize, _: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
            return gpu.abi.error_not_ready;
        }
    }.no;
    try t.expectError(error.CollectiveFailed, x.follow());
}
