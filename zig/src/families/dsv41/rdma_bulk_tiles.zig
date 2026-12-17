//! GPU producer prefixes share one registered gather; no unfinished byte may be posted.
const std = @import("std");
const gpu = @import("gpu");
const clock = @import("tcp_wire.zig").monotonicNs;
const max_slots = @import("rdma_bulk_queue.zig").max_slots;

pub fn rowEnds(rows: usize, requested: usize) struct { count: usize, ends: [4]usize } {
    var n: usize = 1;
    while (n * 2 <= requested and n * 2 <= rows / 256) n *= 2;
    var ends: [4]usize = @splat(rows);
    for (0..n - 1) |i| ends[i] = (rows * (i + 1) / n) / 256 * 256;
    return .{ .count = n, .ends = ends };
}
pub fn readyChunks(bytes: usize, total: usize, chunk: usize) usize {
    return if (bytes == total) total / chunk + @intFromBool(total % chunk != 0) else bytes / chunk;
}
pub fn validateEnds(ends: []const usize, bytes: usize) !void {
    if ((ends.len != 2 and ends.len != 4) or ends[ends.len - 1] != bytes) return error.BadSetting;
    var previous: usize = 0;
    for (ends) |end| {
        if (end <= previous or end > bytes) return error.BadSetting;
        previous = end;
    }
}

pub const Tiles = struct {
    reuse: [max_slots]gpu.Event,
    ready: [max_slots][4]gpu.Event,
    published: [max_slots]std.atomic.Value(usize) = .{ .init(0), .init(0), .init(0) },
    observed: [max_slots]usize = @splat(0), // worker owned while the ticket is live
    ends: [max_slots][4]usize = undefined, // immutable between command publication and finish
    count: [max_slots]usize = @splat(0),
    prepared_gathers: u64 = 0,
    published_regions: u64 = 0,

    pub fn init(d: *const gpu.Driver) !Tiles {
        var events: [max_slots * 5]gpu.Event = undefined;
        var made: usize = 0;
        errdefer for (events[0..made]) |*event| event.deinit();
        for (&events) |*event| {
            var handle: gpu.abi.Event = null;
            try d.check(d.api.hipEventCreateWithFlags(&handle, gpu.abi.event_disable_timing | @as(c_uint, 0x80000000)), "bulk tile system release event");
            event.* = .{ .d = d, .handle = handle };
            made += 1;
        }
        var out: Tiles = .{ .reuse = undefined, .ready = undefined };
        for (0..max_slots) |i| {
            out.reuse[i] = events[i];
            out.ready[i] = events[max_slots + i * 4 ..][0..4].*;
        }
        return out;
    }
    pub fn close(t: *Tiles) void {
        std.log.info("bulk_rdma_tiles prepared_gathers={d} published_regions={d}", .{ t.prepared_gathers, t.published_regions });
        for (&t.reuse) |*event| event.deinit();
        for (&t.ready) |*row| for (row) |*event| event.deinit();
    }
    pub fn prepare(t: *Tiles, index: usize, ends: []const usize, stream: gpu.Stream) !void {
        t.prepared_gathers += 1;
        t.published[index].store(0, .monotonic);
        t.observed[index] = 0;
        t.count[index] = ends.len;
        @memcpy(t.ends[index][0..ends.len], ends);
        try t.reuse[index].record(stream);
    }
    pub fn publish(t: *Tiles, b: anytype, ticket: u64, tile: usize) !void {
        for (&b.tickets, 0..) |*slot, i| if (slot.state.load(.acquire) != 0 and slot.command.ticket == ticket) {
            if (slot.command.tiles == 0 or tile >= t.count[i] or t.published[i].load(.acquire) != tile) return error.BadSetting;
            try t.ready[i][tile].record(slot.command.stream);
            if (b.markers) |*m| try m.record(i * 4 + tile, ticket, slot.command.stream);
            t.published_regions += 1;
            t.published[i].store(tile + 1, .release);
            b.notify();
            return;
        };
        return error.BadSetting;
    }
    pub fn advance(t: *Tiles, b: anytype, index: usize) !bool {
        const p = b.tickets[index].command;
        const published = t.published[index].load(.acquire);
        while (t.observed[index] < published) {
            const k = t.observed[index];
            const event = t.ready[index][k];
            const done = if (b.markers) |*m| try m.done(index * 4 + k, p.ticket, event, &b.gpu_wait_queries) else done: {
                b.gpu_wait_queries += 1;
                break :done try event.done();
            };
            if (!done) break;
            const bytes = t.ends[index][k];
            b.queue.slots[index].ready_chunks = readyChunks(bytes, p.bytes, p.chunk);
            b.queue.slots[index].last_progress = clock();
            t.observed[index] += 1;
            if (b.trace) |tr| tr.record(.bulk_tile_ready, p.trace_seq, p.site, bytes, @intCast(k));
        }
        return t.observed[index] == p.tiles;
    }
};

test "producer tiles retain aligned full rows and the final tail" {
    const a = rowEnds(8191, 4);
    try std.testing.expectEqual(@as(usize, 4), a.count);
    try std.testing.expectEqual([4]usize{ 1792, 3840, 5888, 8191 }, a.ends);
    try std.testing.expectEqual(@as(usize, 1), rowEnds(511, 4).count);
    try std.testing.expectEqual(@as(usize, 2), rowEnds(767, 4).count);
    try validateEnds(&.{ 4, 9 }, 9);
    try std.testing.expectError(error.BadSetting, validateEnds(&.{ 4, 4 }, 4));
    try std.testing.expectError(error.BadSetting, validateEnds(&.{ 4, 8 }, 9));
}
test "partial producer prefixes never expose an unfinished network chunk" {
    try std.testing.expectEqual(@as(usize, 0), readyChunks(4095, 8193, 4096));
    try std.testing.expectEqual(@as(usize, 1), readyChunks(4097, 8193, 4096));
    try std.testing.expectEqual(@as(usize, 3), readyChunks(8193, 8193, 4096));
}
