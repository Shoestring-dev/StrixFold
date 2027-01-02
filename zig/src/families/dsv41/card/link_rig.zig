//! What link_test.zig runs link_core.zig with: two ranks in one process, and a relay a cable that harms the bytes.
const std = @import("std");
const slab = @import("slab.zig");
const net = @import("../link.zig");
const core = @import("link_core.zig");
const play = @import("link_play.zig");
const Core = core.Core;
const c = std.c;
const t = std.testing;
pub const ms = std.time.ns_per_ms;
pub const home: [4]u8 = .{ 127, 0, 0, 1 };

var next_port: u16 = 0; // (four ports a pair)
/// Below 32768, where the kernel's own choices for outgoing connections begin: one of those would hold the port.
pub fn ports() u16 {
    if (next_port == 0) next_port = 20000 + @as(u16, @intCast(core.monotonicNs() / 1000 % 9000));
    for (0..1500) |_| { // (the suites run side by side, and others of them listen in this range)
        next_port = if (next_port < 32000) next_port + 8 else 20000;
        var ears: [4]c.fd_t = undefined;
        core.listen(home, next_port, &ears) catch continue;
        for (ears) |fd| _ = c.close(fd);
        return next_port;
    }
    @panic("no four free ports between 20000 and 32008");
}

/// Fewer cores than the two ranks' ten threads that wait.
pub fn few() bool {
    return (std.Thread.getCpuCount() catch 1) < 12;
}

/// One rank: its slab, its link, what it runs on them, and how that ended.
pub const Rank = struct {
    rank: u32,
    port: u16,
    cables: usize = 2,
    wait_ns: u64 = 2000 * ms,
    progress_ns: u64 = 1000 * ms,
    open_s: u32 = 5,
    identity: []const u8 = "build=1 plan=a",
    /// what to run; soak's arguments
    job: *const fn (*Rank, *Core, slab.Slab) anyerror!void = soak,
    epoch: u32 = 1,
    rounds: usize = 3,
    seed: u64 = 1,
    result: anyerror!void = error.NeverRan,
    opened: bool = false,
    open_ns: u64 = 0,
    /// after the job
    fault: ?slab.Fault = null,
    took_ns: u64 = 0,
    ended_at: u64 = 0,
    close_ns: u64 = 0,

    pub fn run(r: *Rank) void {
        r.result = r.go();
    }

    pub fn go(r: *Rank) !void {
        var mem = try slab.Slab.map();
        defer mem.unmap();
        mem.init(r.rank, r.wait_ns);
        const t_open = core.monotonicNs();
        defer if (!r.opened) {
            r.open_ns = core.monotonicNs() - t_open;
        };
        const l = try Core.open(std.heap.page_allocator, t.io, mem, .{ .rank = r.rank, .ip = home, .ip2 = if (r.cables == 2) home else null, .port = r.port, .open_s = r.open_s, .progress_ns = r.progress_ns, .identity = r.identity, .share = few() });
        r.opened = true;
        defer {
            const t0 = core.monotonicNs();
            l.close();
            r.close_ns = core.monotonicNs() - t0;
        }
        const t0 = core.monotonicNs();
        defer {
            r.ended_at = core.monotonicNs();
            r.took_ns = r.ended_at - t0;
            r.fault = mem.fault(.link);
        }
        return r.job(r, l, mem);
    }

    pub fn soak(r: *Rank, l: *Core, mem: slab.Slab) !void {
        return play.soak(r.rank, .{ .mem = mem, .link = l }, r.epoch, r.rounds, r.seed);
    }
};

pub fn pair(a: *Rank, b: *Rank) !void {
    const th = try std.Thread.spawn(.{}, Rank.run, .{b});
    a.run();
    th.join();
}

/// One cable: both of rank 1's sockets go through it to rank 0's.
pub const Relay = struct {
    port: u16 = 0, // rank 1's; rank 0 listens on `to`
    to: u16 = 0,
    /// at byte `at` of direction `way` (0: rank 0 to 1) of the sockets that carry it, hellos included
    act: enum { none, cut, stall, hush, flip, late } = .none,
    way: u1 = 0,
    at: u64 = 0,
    /// pieces of at most this many bytes, and a pause now and then
    piece: usize = 65536,
    pauses: bool = false,
    late_ns: u64 = 300 * ms,
    /// the relay's own end, whatever it waits for
    limit_ns: u64 = 60 * std.time.ns_per_s,
    acted: bool = false,
    acted_at: u64 = 0,
    err: ?anyerror = null,

    pub fn run(r: *Relay) void {
        r.go() catch |e| {
            r.err = e;
        };
    }

    pub fn go(r: *Relay) !void {
        var s: [4]net.Link = undefined; // to rank 0: 0, 1; from rank 1: 2, 3
        var ears: [2]c.fd_t = undefined;
        try core.listen(home, r.port, &ears);
        defer for (ears) |fd| {
            _ = c.close(fd);
        };
        for (0..2) |i| s[i] = try net.Link.connect(t.io, home, r.to + @as(u16, @intCast(i)), 5);
        for (0..2) |i| s[2 + i] = .{ .fd = try core.accept(ears[i], core.monotonicNs() + 5000 * ms) };
        defer for (&s) |*x| x.close();
        var prng = std.Random.DefaultPrng.init(r.at +% r.piece);
        const random = prng.random();
        var buf: [65536]u8 = undefined;
        var moved: [2]u64 = .{ 0, 0 }; // on the way's own socket
        var ended: [4]bool = @splat(false);
        const t0 = core.monotonicNs();
        while (core.monotonicNs() - t0 < r.limit_ns) {
            var p: [4]c.pollfd = undefined;
            for (&p, s) |*x, l| x.* = .{ .fd = l.fd, .events = c.POLL.IN, .revents = 0 };
            for (&p, ended) |*x, e| if (e) {
                x.fd = -1;
            };
            if (c.poll(&p, 4, 1000) <= 0) continue;
            for (p, 0..) |x, i| {
                if (x.revents == 0) continue;
                const n = c.recv(s[i].fd, &buf, 1 + random.uintLessThan(usize, r.piece), c.MSG.DONTWAIT);
                if (n < 0 and c.errno(n) == .AGAIN) continue;
                if (n <= 0) { // a rank is gone when both of its sockets have ended (the last bytes may be on the other)
                    ended[i] = true;
                    if (ended[i ^ 1]) return;
                    continue;
                }
                const len: usize = @intCast(n);
                const way: u1 = if (i < 2) 0 else 1;
                var out = len;
                if (i % 2 == way) {
                    if (r.act != .none and way == r.way and !r.acted and moved[way] + len > r.at) {
                        r.acted = true;
                        r.acted_at = core.monotonicNs();
                        const k: usize = @intCast(r.at - moved[way]);
                        switch (r.act) {
                            .flip => buf[k] ^= 0x40,
                            .late => core.sleepNs(r.late_ns),
                            else => out = k,
                        }
                    }
                    moved[way] += len;
                }
                var done: usize = 0;
                while (done < out) {
                    const to = s[(i + 2) % 4].fd;
                    const w = c.send(to, buf[done..].ptr, out - done, c.MSG.NOSIGNAL | c.MSG.DONTWAIT);
                    if (w < 0 and c.errno(w) == .AGAIN) {
                        if (core.monotonicNs() - t0 >= r.limit_ns) return error.RelayTooLong;
                        var q = [1]c.pollfd{.{ .fd = to, .events = c.POLL.OUT, .revents = 0 }};
                        _ = c.poll(&q, 1, 20);
                        continue;
                    }
                    if (w <= 0) return;
                    done += @intCast(w);
                }
                if (r.acted and r.act == .cut) return;
                if (r.acted and r.act == .hush and i % 2 == way and way == r.way) ended[i] = true;
                if (r.acted and r.act == .stall) { // silent, and open, until a rank gives up
                    var gone = false;
                    while (!gone and core.monotonicNs() - t0 < r.limit_ns) {
                        for (s) |l| gone = gone or l.peerGone();
                        // (a rank that shut down with bytes still queued shows as an error event only)
                        for (&p) |*q| q.* = .{ .fd = q.fd, .events = rdhup, .revents = 0 };
                        if (c.poll(&p, 4, 5) > 0) gone = true;
                    }
                    return;
                }
                if (r.pauses and random.uintLessThan(u32, 16) == 0) core.sleepNs(random.uintLessThan(u64, 300 * std.time.ns_per_us));
            }
        }
        return error.RelayTooLong;
    }
};
const rdhup: i16 = 0x2000; // POLLRDHUP

/// rank 1's cable k over relays[k]
pub fn through(relays: []Relay, a: *Rank, b: *Rank) !void {
    var th: [2]std.Thread = undefined;
    for (relays, 0..) |*r, k| {
        r.to = a.port + @as(u16, @intCast(2 * k));
        r.port = b.port + @as(u16, @intCast(2 * k));
        th[k] = try std.Thread.spawn(.{}, Relay.run, .{r});
    }
    a.cables = relays.len;
    b.cables = relays.len;
    try pair(a, b);
    for (th[0..relays.len]) |x| x.join();
}

/// Time limits count from the relay's act and leave room: with few cores both ranks' spinning threads share them.
pub fn show(k: usize, a: *const Rank, b: *const Rank, acted_at: u64) void {
    for ([_]*const Rank{ a, b }) |r| std.debug.print("case {d}, rank {d}: {any}, {any}, {d} ms, {d} ms after the relay's act, close {d} ms\n", .{ k, r.rank, r.result, r.fault, r.took_ns / ms, (r.ended_at -| acted_at) / ms, r.close_ns / ms });
}

/// Expected failures: their lines are not the test's result.
pub fn quiet() std.log.Level {
    const level = t.log_level;
    t.log_level = .err;
    return level;
}
