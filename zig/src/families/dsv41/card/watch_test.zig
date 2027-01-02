//! watch.zig in a forked child whose engine thread waits for a driver that never comes back.
const std = @import("std");
const cuda = @import("cuda");
const dsv41 = @import("dsv41");
const cardz = dsv41.card_cuda;
const slab = dsv41.card.slab;
const pair_exit = dsv41.pair_exit;
const abi = cuda.abi;
const t = std.testing;

const wait_ns = 200 * std.time.ns_per_ms;

fn Gone(comptime in: enum { round, launch, start, copy, close, slow, halt, none }) type {
    return struct {
        threadlocal var engine = false;
        fn ok(_: abi.Context) callconv(.c) abi.Result {
            if (in == .launch and !engine) return never(null);
            return 0;
        }
        fn never(_: abi.Stream) callconv(.c) abi.Result {
            if (in == .halt) halted();
            if (in == .slow) _ = std.c.nanosleep(&.{ .sec = 0, .nsec = wait_ns * 5 / 4 }, null); // both streams: past one limit
            while (in != .none and in != .halt and in != .slow) _ = std.c.nanosleep(&.{ .sec = 60, .nsec = 0 }, null);
            return 0;
        }
        /// The whole process stops for longer than the limit while the call is in hand; then the call comes back.
        fn halted() void {
            const me = std.c.getpid();
            if (std.c.fork() == 0) {
                _ = std.c.nanosleep(&.{ .sec = 1, .nsec = 0 }, null);
                _ = std.c.kill(me, std.c.SIG.CONT);
                std.c._exit(0);
            }
            _ = std.c.kill(me, std.c.SIG.STOP);
        }
        fn child() noreturn {
            run() catch std.c._exit(90);
            std.c._exit(if (in == .none or in == .halt or in == .slow) 0 else 91); // (it came back)
        }
        fn run() !void {
            var c: cardz.Impl = undefined;
            c.d.api.cuCtxSetCurrent = ok;
            c.d.api.cuStreamSynchronize = never;
            c.ctx = .{ .d = &c.d, .device = 0, .handle = null };
            c.mem = try slab.Slab.map();
            c.mem.init(0, wait_ns);
            for (&c.s.streams, 1..) |*s, i| s.* = .{ .d = &c.d, .handle = @ptrFromInt(i * 16) };
            c.broken = false;
            c.thread = null;
            c.job = null;
            c.turn = .init(0);
            c.busy = .init(0);
            c.ending = false;
            c.watch = .{};
            engine = true;
            try c.watch.start(t.io, wait_ns);
            switch (in) {
                .round, .slow, .halt => try c.card().finish(),
                .launch => { // the launch thread's own call; the engine comes to it after the iGPU's limit
                    c.busy.store(1, .monotonic);
                    c.turn.store(1, .release);
                    c.thread = try std.Thread.spawn(.{}, cardz.Impl.loop, .{&c});
                    _ = std.c.nanosleep(&.{ .sec = 0, .nsec = wait_ns }, null);
                    try c.card().finish();
                },
                .start => { // the driver's library never opens: nobody writes to this pipe
                    var dir = t.tmpDir(.{});
                    const lib = try std.fmt.allocPrintSentinel(t.allocator, ".zig-cache/tmp/{s}/lib", .{&dir.sub_path}, 0);
                    if (std.os.linux.mknodat(std.os.linux.AT.FDCWD, lib, std.os.linux.S.IFIFO | 0o600, 0) != 0) return error.NoPipe;
                    const o: dsv41.card.CardOptions = .{ .lib = lib, .weights = "", .key = &@as([40]u8, @splat('0')), .streams = 1, .pool = 2048, .context = 2048, .tables = "", .print = 0, .print1 = 0 };
                    _ = try cardz.openImpl(t.allocator, t.io, c.mem, &o, &.{ .images = undefined, .start_ns = wait_ns });
                },
                .copy => try c.copy(.{}),
                .close => c.card().close(),
                .none => for (0..40) |_| { // longer than the limit all together, no call as long
                    try c.card().finish();
                    _ = std.c.nanosleep(&.{ .sec = 0, .nsec = wait_ns / 10 }, null);
                },
            }
            c.watch.stop();
        }
    };
}

var line: [2]std.c.fd_t = undefined;

fn Loud(comptime leave: fn () noreturn) type {
    return struct {
        fn child() noreturn {
            if (std.c.dup2(line[1], 2) < 0) std.c._exit(92);
            leave();
        }
    };
}

test "a driver call that never comes back ends the rank with the failed pair's status and a line that names the wait" {
    if (std.c.pipe(&line) != 0) return error.PipeFailed;
    defer for (line) |fd| {
        _ = std.c.close(fd);
    };
    inline for (.{
        .{ .round, "a decode round, the first group's stream within 400 ms" },
        .{ .launch, "a decode round, its launches within 400 ms" },
        .{ .start, "the card's start within 600 ms" },
        .{ .copy, "a state's copy within 400 ms" },
        .{ .close, "the card's close, the first group's stream within 400 ms" },
    }) |v| {
        errdefer std.debug.print("{t}\n", .{v[0]});
        try t.expectEqual(@as(?u8, pair_exit.code), try pair_exit.statusUnderHeldFini(Loud(Gone(v[0]).child).child, 5000));
        var buf: [1024]u8 = undefined;
        const n = std.c.read(line[0], &buf, buf.len); // (the child has ended: its line is there)
        try t.expect(n > 0 and std.mem.indexOf(u8, buf[0..@intCast(n)], v[1]) != null);
    }
}

/// Standard error is a pipe that is full and never read.
fn fullPipe() noreturn {
    var fds: [2]std.c.fd_t = undefined;
    if (std.c.pipe(&fds) != 0 or std.c.fcntl(fds[1], std.c.F.SETFL, @as(c_int, @bitCast(std.c.O{ .ACCMODE = .WRONLY, .NONBLOCK = true }))) != 0) std.c._exit(93);
    const junk: [4096]u8 = @splat('x');
    while (std.c.write(fds[1], &junk, junk.len) > 0) {}
    if (std.c.fcntl(fds[1], std.c.F.SETFL, @as(c_int, 0)) != 0 or std.c.dup2(fds[1], 2) < 0) std.c._exit(93);
    Gone(.round).child();
}

test "a log line that cannot be written does not keep the process: the alarm set before it ends it" {
    try t.expectError(error.ChildSignalled, pair_exit.statusUnderHeldFini(fullPipe, 8000));
}

test "a call that comes back in time is left alone: many in a row, two slow ones, and one across a halt of the process" {
    inline for (.{ .none, .slow, .halt }) |in| {
        errdefer std.debug.print("{t}\n", .{in});
        try t.expectEqual(@as(?u8, 0), try pair_exit.statusUnderHeldFini(Gone(in).child, 20_000));
    }
}
