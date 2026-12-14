//! Fail after publishing exactly one real GPU producer region, leaving later events unrecorded.
const std = @import("std");
const gpu = @import("gpu");
const coll = @import("dsv41").coll;
const smoke = @import("smoke_kernels");

pub fn run(e: anytype, kind: []const u8) !u8 {
    const bytes = 20 << 20;
    const ends = [_]usize{ 5 << 20, 10 << 20, 15 << 20, bytes };
    if (e.c.producerTiles() != 4 or !e.inplace) return error.MissingPartialProducer;
    var module = try gpu.Module.load(e.d, &smoke.image);
    defer module.unload();
    const pattern = try module.function("tf_smoke_bulk_pattern");
    const dst = try e.recv.at(0);
    const src = dst + @as(u64, e.rank) * bytes;
    const pending = try e.c.gatherPrepare(.at(.test_only, 0), src, dst, bytes, &ends, e.s) orelse return error.MissingPartialProducer;
    var observed: ?coll.Error = null;
    var first: usize = 0;
    for (ends, 0..) |end, tile| {
        var args: gpu.Args = .{};
        args.add(src + first);
        args.add(@as(u64, end - first));
        args.add(@as(u32, 97 + e.rank * 11));
        try pattern.d.check(pattern.d.api.hipModuleLaunchKernel(pattern.handle, @intCast((end - first + 255) / 256), 1, 1, 256, 1, 1, 0, e.s.handle, args.pointers(), null), "partial fault producer");
        try e.c.gatherPublish(pending, tile);
        if (tile == 0 and e.rank == 0) {
            // Allow the first GPU fence and 4MiB write to finish before the injected failure.
            var delay: std.c.timespec = .{ .sec = 0, .nsec = 20 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&delay, null);
            std.debug.print("tile-fault-injected: kind={s} published=1 unrecorded=3\n", .{kind});
            if (std.mem.eql(u8, kind, "duplicate") or std.mem.eql(u8, kind, "out_of_order")) {
                e.c.gatherPublish(pending, if (std.mem.eql(u8, kind, "duplicate")) 0 else 2) catch |err| {
                    observed = err;
                };
                if (observed == null) return error.InvalidTilePublicationAccepted;
            } else if (std.mem.eql(u8, kind, "abort")) {
                e.c.abort(.cancelled);
            } else if (std.mem.eql(u8, kind, "close")) {
                e.c.close();
                std.c._exit(0);
            } else if (std.mem.eql(u8, kind, "kill")) {
                _ = std.c.raise(.KILL);
                unreachable;
            } else if (!std.mem.eql(u8, kind, "withheld")) return error.BadTileFault;
            break;
        }
        first = end;
    }
    e.c.gatherEnd(pending, e.s) catch |err| {
        if (observed) |expected| if (err != expected) return error.FirstPartialErrorChanged;
        observed = err;
    };
    const expected = observed orelse return error.UnfinishedProducerConsumed;
    if (e.c.check()) |_| return error.PartialFailureNotPublished else |err| if (err != expected) return error.FirstPartialErrorChanged;
    if (e.c.gatherEnd(pending, e.s)) |_| return error.PartialFailureBecameHealthy else |err| if (err != expected) return error.FirstPartialErrorChanged;
    std.debug.print("tile-fault-result: rank={d} kind={s} error={s} persistent=1\n", .{ e.rank, kind, @errorName(expected) });
    return 3;
}
