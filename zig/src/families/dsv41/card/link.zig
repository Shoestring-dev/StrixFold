//! api.Link over link_core.zig: the connection that carries a card round between the ranks.
const std = @import("std");
const api = @import("api.zig");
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

test "the interface's link carries a state message each way it is asked to, and closes" {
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
            const move: api.state.Move = .{ .slot = 3, .base = 8192, .from = 0, .to = 77 };
            if (rank == 0) return l.push(.{ .kind = .state }, std.mem.asBytes(&move));
            var got: api.state.Move = undefined;
            try l.pull(.{ .kind = .state }, std.mem.asBytes(&got));
            try t.expectEqual(move, got);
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
