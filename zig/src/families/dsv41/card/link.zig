//! api.Link over link_core.zig: the connection that carries a card round, and a prompt chunk, between the ranks.
const std = @import("std");
const api = @import("api.zig");
const fill_api = @import("fill_api.zig");
const coll = @import("../coll.zig");
const slab = api.slab;
const Core = @import("link_core.zig").Core;

const vtable: api.Link.VTable = .{ .begin = begin, .finish = finish, .push = push, .pull = pull, .abort = abort, .close = close };

fn core(ptr: *anyopaque) *Core {
    return @ptrCast(@alignCast(ptr));
}
fn begin(ptr: *anyopaque, d: *const slab.Desc) anyerror!void {
    return core(ptr).begin(d);
}
fn finish(ptr: *anyopaque) coll.Error!void {
    return core(ptr).finish();
}
fn push(ptr: *anyopaque, site: slab.Site, bytes: []const u8) coll.Error!void {
    return core(ptr).push(site, bytes);
}
fn pull(ptr: *anyopaque, site: slab.Site, out: []u8) coll.Error!void {
    return core(ptr).pull(site, out);
}
fn abort(ptr: *anyopaque) void {
    core(ptr).abort();
}
fn close(ptr: *anyopaque) void {
    core(ptr).close();
}

/// api.OpenLink. Uses two ports a cable from o.port on.
pub fn open(gpa: std.mem.Allocator, io: std.Io, mem: api.Slab, o: *const api.LinkOptions) anyerror!api.Link {
    const l = try Core.open(gpa, io, mem, .{
        .rank = o.rank,
        .ip = o.ip,
        .ip2 = o.ip2,
        .port = o.port,
        .open_s = o.open_s,
        .progress_ns = o.progress_ns,
        .cpus = .{ o.send_cpu, o.recv_cpu, o.send_cpu2, o.recv_cpu2 },
        .identity = o.identity,
    });
    return .{ .ptr = l, .vtable = &vtable };
}

const chunk_vtable: fill_api.Link.VTable = .{ .begin = beginChunk, .finish = finishChunk };

fn beginChunk(ptr: *anyopaque, c: *const fill_api.Chunk) anyerror!void {
    return core(ptr).beginChunk(c);
}
fn finishChunk(ptr: *anyopaque) coll.Error!void {
    return core(ptr).finishChunk();
}

/// fill_api.OpenLink. Both ranks call it at the same point: each waits open_s at most for the other (Core.attach).
pub fn openChunks(link: api.Link, mem: fill_api.Fill) anyerror!fill_api.Link {
    if (link.vtable != &vtable) return error.BadSetting;
    try core(link.ptr).attach(mem.s);
    return .{ .ptr = link.ptr, .vtable = &chunk_vtable };
}

test "the interface's link carries a chunk and a state message after it, and closes" {
    const t = std.testing;
    const Rank = struct {
        fn run(rank: u32, port: u16, result: *anyerror!void) void {
            result.* = go(rank, port);
        }
        fn go(rank: u32, port: u16) !void {
            var mem = try api.Slab.map();
            defer mem.unmap();
            mem.init(rank, std.time.ns_per_s);
            const f: api.OpenLink = open;
            const l = try f(std.heap.page_allocator, std.testing.io, mem, &.{ .rank = rank, .ip = .{ 127, 0, 0, 1 }, .ip2 = .{ 127, 0, 0, 1 }, .port = port, .open_s = 10, .progress_ns = std.time.ns_per_s });
            defer l.close();
            try both(l, rank);
            const move: api.state.Move = .{ .slot = 3, .base = 8192, .from = 0, .to = 77 };
            if (rank == 0) return l.push(.{ .kind = .state }, std.mem.asBytes(&move));
            var got: api.state.Move = undefined;
            try l.pull(.{ .kind = .state }, std.mem.asBytes(&got));
            try t.expectEqual(move, got);
        }
        /// a chunk whose flags are all up before it begins
        fn both(l: api.Link, rank: u32) !void {
            var mem = try fill_api.Fill.map(rank);
            defer mem.unmap();
            mem.init(rank, std.time.ns_per_s);
            const f: fill_api.OpenLink = openChunks;
            const x = try f(l, mem);
            var c = try fill_api.slab.describe(0, 0, 0, 1024, 1000);
            c.epoch = 1;
            mem.publish(c);
            @memset(mem.bytesAt(&c, .xf, 1, 20), if (rank == 0) 7 else 0);
            for (0..c.parts) |p| for (0..21) |i| {
                if (rank == 0) mem.s.raise(fill_api.slab.flagAt(.xf, p, i), 1);
                if (rank == 1 and i < 20) mem.s.raise(fill_api.slab.flagAt(.own1, p, i), 1);
                if (rank == 1 and i < 2) mem.s.raise(fill_api.slab.flagAt(.eg1, p, i), 1);
            };
            if (rank == 0) mem.s.raise(fill_api.slab.flagAt(.back, 0, 0), 1);
            try x.begin(&c);
            try x.finish();
            try t.expect(std.mem.allEqual(u8, mem.bytesAt(&c, .xf, 1, 20), 7) and mem.s.isUp(fill_api.slab.flagAt(if (rank == 0) .own1 else .back, 0, 0), 1));
        }
    };
    const port: u16 = 21000 + @as(u16, @intCast(@mod(std.Io.Timestamp.now(t.io, .awake).nanoseconds, 3000)));
    var r: [2]anyerror!void = undefined;
    const th = try std.Thread.spawn(.{}, Rank.run, .{ 1, port, &r[1] });
    Rank.run(0, port, &r[0]);
    th.join();
    try r[0];
    try r[1];
}
