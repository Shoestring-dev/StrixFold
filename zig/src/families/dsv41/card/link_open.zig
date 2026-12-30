//! The opening of the ranks' second connection: what each rank says first, and the sockets it says it on.
const std = @import("std");
const slab = @import("slab.zig");
const monotonicNs = @import("link_core.zig").monotonicNs;
const c = std.c;
const linux = std.os.linux;

/// What each rank sends first, always whole. It names no attempt: a peer that restarts during open costs open_s.
pub const Hello = extern struct {
    magic: u32 = slab.magic,
    version: u32 = hello_version,
    rank: u32,
    len: u32 = 0,
    text: [4080]u8 = @splat(0),
};
pub const hello_version: u32 = 2;

/// What each rank sends on cable 1 once every cable's hello was right and its threads run.
pub const Accepted = extern struct { magic: u32 = slab.magic, rank: u32, word: u64 = 0x6465747065636361 };

/// Where every message of every round shape lies: builds that lay the slab out differently differ here.
pub fn layoutHash() u64 {
    var h = std.hash.Wyhash.init(slab.version);
    for (1..slab.max_rows + 1) |rows| {
        const s = slab.split(rows);
        const d: slab.Desc = .{ .rows = @intCast(rows), .groups = s.groups, .start = s.start, .count = s.count, .head = 0, .streams = 1, .bucket = 0 };
        for ([_]*const fn (*const slab.Desc, usize) ?slab.Message{ slab.toRank1, slab.toRank0 }) |list| {
            var i: usize = 0;
            while (list(&d, i)) |m| : (i += 1) {
                h.update(std.mem.asBytes(&[_]u64{ @as(u32, @bitCast(m.site)), m.flag }));
                for (m.parts[0..m.n]) |p| h.update(std.mem.asBytes(&[_]u64{ p.off, p.len }));
            }
        }
    }
    return h.final();
}

fn find(text: []const u8, key: []const u8) ?[]const u8 {
    var it = std.mem.tokenizeScalar(u8, text, ' ');
    while (it.next()) |kv| if (std.mem.eql(u8, keyOf(kv), key)) return kv;
    return null;
}

fn keyOf(kv: []const u8) []const u8 {
    return kv[0 .. std.mem.indexOfScalar(u8, kv, '=') orelse kv.len];
}

/// Whether the texts are equal; if not, a line for every key that differs.
pub fn sameText(rank: u32, mine: []const u8, theirs: []const u8) bool {
    if (std.mem.eql(u8, mine, theirs)) return true;
    var it = std.mem.tokenizeScalar(u8, mine, ' ');
    while (it.next()) |kv| {
        const other = find(theirs, keyOf(kv)) orelse "nothing";
        if (!std.mem.eql(u8, kv, other)) std.log.warn("dsv41: card link refused: rank {d} has {s}, rank {d} has {s}", .{ rank, kv, 1 - rank, other });
    }
    it = std.mem.tokenizeScalar(u8, theirs, ' ');
    while (it.next()) |kv| if (find(mine, keyOf(kv)) == null) std.log.warn("dsv41: card link refused: rank {d} has nothing, rank {d} has {s}", .{ rank, 1 - rank, kv });
    return false;
}

/// Rank 0's listening sockets on `n` ports, all before the first accept: the peer connects without a retry.
pub fn listen(ip: [4]u8, port: u16, fds: []c.fd_t) !void {
    for (fds, 0..) |*fd, i| {
        errdefer for (fds[0..i]) |x| {
            _ = c.close(x);
        };
        fd.* = c.socket(c.AF.INET, c.SOCK.STREAM | c.SOCK.NONBLOCK, 0);
        if (fd.* < 0) return error.SocketFailed;
        errdefer _ = c.close(fd.*);
        const one: c_int = 1;
        _ = c.setsockopt(fd.*, c.SOL.SOCKET, c.SO.REUSEADDR, std.mem.asBytes(&one), @sizeOf(c_int));
        var a: c.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, port + @as(u16, @intCast(i))), .addr = @bitCast(ip) };
        if (c.bind(fd.*, @ptrCast(&a), @sizeOf(c.sockaddr.in)) != 0) return error.BindFailed;
        if (c.listen(fd.*, 1) != 0) return error.ListenFailed;
    }
}

/// Whether `events` (or an error) came to the socket before `end`.
fn ready(fd: c.fd_t, events: i16, end: u64) bool {
    while (true) {
        const now = monotonicNs();
        if (now >= end) return false;
        var p = [1]c.pollfd{.{ .fd = fd, .events = events, .revents = 0 }};
        if (c.poll(&p, 1, @intCast((end - now) / std.time.ns_per_ms + 1)) > 0) return true;
    }
}

/// A connection of a socket of listen(), before `end` (monotonicNs).
pub fn accept(fd: c.fd_t, end: u64) !c.fd_t {
    while (ready(fd, c.POLL.IN, end)) {
        const peer = c.accept(fd, null, null);
        if (peer >= 0) return peer;
        switch (c.errno(peer)) {
            .AGAIN, .INTR, .CONNABORTED => {}, // (it went away again: the next one)
            else => return error.AcceptFailed,
        }
    }
    return error.PeerNeverLinked;
}

/// Rank 1: connects before `end`, again while rank 0 does not listen yet.
pub fn connect(io: std.Io, ip: [4]u8, port: u16, end: u64) !c.fd_t {
    const a: c.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, port), .addr = @bitCast(ip) };
    while (true) {
        const fd = c.socket(c.AF.INET, c.SOCK.STREAM | c.SOCK.NONBLOCK, 0);
        if (fd < 0) return error.SocketFailed;
        const r = c.connect(fd, @ptrCast(&a), @sizeOf(c.sockaddr.in));
        if (r == 0) return fd;
        if (c.errno(r) == .INPROGRESS and ready(fd, c.POLL.OUT, end)) {
            var e: c_int = -1;
            var len: c.socklen_t = @sizeOf(c_int);
            if (c.getsockopt(fd, c.SOL.SOCKET, c.SO.ERROR, &e, &len) == 0 and e == 0) return fd;
        }
        _ = c.close(fd);
        const now = monotonicNs();
        if (now >= end) return error.ConnectFailed;
        std.Io.sleep(io, .fromNanoseconds(@min(end - now, 250 * std.time.ns_per_ms)), .awake) catch {};
    }
}

/// As the collectives' sockets (tcp_wire.zig): no delay, reads that poll the interface, a lost packet's timer of 8 ms.
pub fn tune(fd: c.fd_t) void {
    const O = struct { level: i32, name: u32, value: c_int, what: []const u8 };
    for ([_]O{
        .{ .level = c.IPPROTO.TCP, .name = linux.TCP.NODELAY, .value = 1, .what = "TCP_NODELAY" },
        .{ .level = c.SOL.SOCKET, .name = linux.SO.BUSY_POLL, .value = 50, .what = "SO_BUSY_POLL" },
        .{ .level = c.IPPROTO.TCP, .name = 45, .value = 8000, .what = "TCP_RTO_MIN_US" },
    }) |o| if (c.setsockopt(fd, o.level, o.name, std.mem.asBytes(&o.value), @sizeOf(c_int)) != 0)
        std.log.warn("dsv41: card link: {s} refused; the link will be slower", .{o.what});
}
