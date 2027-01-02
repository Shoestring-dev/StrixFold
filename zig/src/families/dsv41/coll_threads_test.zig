//! tcp_host's gathers without a GPU, with one thread a rank and with two: TCP loopback, a stand-in for the HIP calls.
const std = @import("std");
const gpu = @import("gpu");
const coll = @import("coll.zig");
const wire = @import("tcp_wire.zig");
const tcp_coll = @import("tcp_coll.zig");
const util = @import("wire_test_util.zig");

const testing = std.testing;
const c = std.c;
const ms = std.time.ns_per_ms;
const patience_ns = 30 * std.time.ns_per_s;

/// One rank's GPU: a queue a stream, run only as far as an asked-for event needs, so what nobody waits for stays open.
const FakeGpu = struct {
    driver: gpu.Driver = undefined,
    queues: [2]Queue = .{ .{}, .{} },
    events: [80]Event = @splat(.{}),
    made: usize = 0,
    /// gathers begun while the upload of the one before had not run yet
    open_uploads: usize = 0,
    bad: usize = 0,

    /// `recorded` counts the event's records queued, `reached` those the queue has run.
    const Event = struct { recorded: u32 = 0, reached: u32 = 0, queue: usize = 0 };
    const Mark = struct { event: usize, n: u32 };
    const Block = struct { buf: []u8, rank: usize, k: usize };
    const Op = union(enum) { copy: struct { dst: [*]u8, src: [*]const u8, n: usize }, record: Mark, wait: Mark, fill: Block, check: Block };
    const Queue = struct { ops: [512]Op = undefined, head: usize = 0, tail: usize = 0 };
    const A = gpu.abi;
    threadlocal var mine: *FakeGpu = undefined;

    const main_stream: A.Stream = @ptrFromInt(8);
    const copy_stream: A.Stream = @ptrFromInt(16);

    fn queueOf(s: A.Stream) usize {
        return @intFromPtr(s.?) / 8 - 1;
    }
    fn push(q: usize, op: Op) A.Result {
        const x = &mine.queues[q];
        std.debug.assert(x.tail - x.head < x.ops.len);
        x.ops[x.tail % x.ops.len] = op;
        x.tail += 1;
        return 0;
    }
    /// One step of queue `q`, or of the queue its wait is for; false when there is nothing to run.
    fn step(f: *FakeGpu, q: usize) bool {
        const x = &f.queues[q];
        if (x.head == x.tail) return false;
        switch (x.ops[x.head % x.ops.len]) {
            .copy => |y| @memmove(y.dst[0..y.n], y.src[0..y.n]),
            .record => |m| f.events[m.event].reached = m.n,
            .wait => |m| if (f.events[m.event].reached < m.n) return f.events[m.event].queue != q and f.step(f.events[m.event].queue),
            .fill => |b| Rank.fill(b.buf, b.rank, b.k),
            .check => |b| f.bad += Rank.wrong(b.buf, b.rank, b.k),
        }
        x.head += 1;
        return true;
    }
    fn ran(f: *const FakeGpu, e: A.Event) bool {
        const v = f.events[@intFromPtr(e.?) / 8];
        return v.reached == v.recorded;
    }
    fn drain(f: *FakeGpu) void {
        while (f.step(0) or f.step(1)) {}
    }

    const F = struct {
        fn copy(dst: ?*anyopaque, src: ?*anyopaque, n: usize, s: A.Stream) callconv(.c) A.Result {
            return push(queueOf(s), .{ .copy = .{ .dst = @ptrCast(dst.?), .src = @ptrCast(src.?), .n = n } });
        }
        fn malloc(p: *?*anyopaque, n: usize, _: c_uint) callconv(.c) A.Result {
            p.* = c.malloc(n);
            return 0;
        }
        fn free(p: ?*anyopaque) callconv(.c) A.Result {
            c.free(p);
            return 0;
        }
        fn streamCreate(s: *A.Stream, _: c_uint) callconv(.c) A.Result {
            s.* = copy_stream;
            return 0;
        }
        fn stream(_: A.Stream) callconv(.c) A.Result {
            mine.drain();
            return 0;
        }
        fn wait(s: A.Stream, e: A.Event, _: c_uint) callconv(.c) A.Result {
            const i = @intFromPtr(e.?) / 8;
            return push(queueOf(s), .{ .wait = .{ .event = i, .n = mine.events[i].recorded } });
        }
        fn eventCreate(e: *A.Event, _: c_uint) callconv(.c) A.Result {
            mine.made += 1;
            e.* = @ptrFromInt(mine.made * 8);
            return 0;
        }
        fn eventDestroy(_: A.Event) callconv(.c) A.Result {
            return 0;
        }
        fn record(e: A.Event, s: A.Stream) callconv(.c) A.Result {
            const i = @intFromPtr(e.?) / 8;
            const v = &mine.events[i];
            v.recorded += 1;
            v.queue = queueOf(s);
            return push(v.queue, .{ .record = .{ .event = i, .n = v.recorded } });
        }
        fn query(e: A.Event) callconv(.c) A.Result {
            const v = &mine.events[@intFromPtr(e.?) / 8];
            if (v.reached == v.recorded) return 0;
            _ = mine.step(v.queue);
            return A.error_not_ready;
        }
    };

    fn init(f: *FakeGpu) void {
        mine = f;
        const api = &f.driver.api;
        api.hipHostMalloc = F.malloc;
        api.hipHostFree = F.free;
        api.hipMemcpyDtoHAsync = F.copy;
        api.hipMemcpyHtoDAsync = F.copy;
        api.hipMemcpyDtoDAsync = F.copy;
        api.hipStreamCreateWithFlags = F.streamCreate;
        api.hipStreamDestroy = F.stream;
        api.hipStreamQuery = F.stream;
        api.hipStreamWaitEvent = F.wait;
        api.hipEventCreateWithFlags = F.eventCreate;
        api.hipEventDestroy = F.eventDestroy;
        api.hipEventRecord = F.record;
        api.hipEventQuery = F.query;
    }
};

const What = enum { whole, no_peer, peer_dies, cancelled };

const Rank = struct {
    rank: u32,
    port: u16,
    two: bool,
    what: What,
    err: ?anyerror = null,
    bad: usize = 0,
    /// halves the second thread moved and halves the engine took back
    shared: u64 = 0,
    open_uploads: usize = 0,
    ms: u64 = 0,
    close_ms: u64 = 0,
    ended: std.atomic.Value(bool) = .init(false),
    other: *Rank = undefined,

    // a follow-up's half, one whole block; full halves in 4 MiB pieces; the Engram sums; odd last pieces; a small one
    const sizes = [_]usize{ 272 * 20480, 20 << 20, 25 << 20, (4 << 20) - 16, (4 << 20) + 16, 673 * 20480, 300 << 10, (8 << 20) + 4, 6 << 20 };

    fn word(rank: usize, k: usize, i: usize) u32 {
        return @truncate((i +% 1) *% 0x9E3779B97F4A7C15 +% k *% 0x1234567 +% rank *% 0xABCDEF1 >> 7);
    }
    fn fill(buf: []u8, rank: usize, k: usize) void {
        for (std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(buf))), 0..) |*w, i| w.* = word(rank, k, i);
    }
    fn wrong(buf: []const u8, rank: usize, k: usize) usize {
        var n: usize = 0;
        for (std.mem.bytesAsSlice(u32, @as([]align(4) const u8, @alignCast(buf))), 0..) |w, i| n += @intFromBool(w != word(rank, k, i));
        return n;
    }

    fn run(r: *Rank) void {
        defer r.ended.store(true, .release);
        r.go() catch |e| {
            r.err = e;
        };
    }

    fn go(r: *Rank) !void {
        const a = std.heap.page_allocator;
        const f = try a.create(FakeGpu);
        defer a.destroy(f);
        f.* = .{};
        f.init();
        const s: tcp_coll.Settings = .{
            .data_port = r.port,
            .stripe = util.address(),
            .opt = .{ .busy_poll_us = 0, .rto_min_us = 0, .progress_ns = 1000 * ms, .arrival_ns = 1500 * ms },
            .two_threads = r.two,
            .second_cpu = -1,
        };
        const t = try tcp_coll.openHost(a, &f.driver, r.rank, .{ .epoch = @splat(9), .addrs = @splat(util.address()), .links = 2, .settings = s }, 0);
        const g = t.coll_();
        var closed = false;
        defer if (!closed) g.close();
        const stream: gpu.Stream = .{ .d = &f.driver, .handle = FakeGpu.main_stream };
        const max = 25 << 20;
        // two gathers' buffers, as a chunk's halves have
        const mem = try a.alignedAlloc(u8, .@"16", 6 * max);
        defer a.free(mem);
        // a peer that is connected and never enters a gather, until the other rank has given up
        if (r.what == .no_peer and r.rank == 1) {
            const t0 = wire.monotonicNs();
            while (!r.other.ended.load(.acquire) and wire.monotonicNs() - t0 < patience_ns) std.Thread.yield() catch {};
            return;
        }
        // during a run of gathers, from another thread: this rank's are cancelled, or the peer's sockets go
        var ender: ?std.Thread = null;
        defer if (ender) |x| x.join();
        const ends = r.what == .cancelled and r.rank == 0 or r.what == .peer_dies and r.rank == 1;
        const Ender = struct {
            fn run(x: coll.Coll, fds: [2]c.fd_t, what: What) void {
                if (what == .cancelled) return x.abort(.cancelled);
                for (fds) |fd| _ = c.shutdown(fd, std.os.linux.SHUT.RDWR);
            }
        };
        const gathers: usize = if (r.what == .whole) 2 * sizes.len else std.math.maxInt(usize);
        // zipped as fillSplit does: a gather begins once the one before has ended, its recv read only after its own end
        const t0 = wire.monotonicNs();
        const failed: ?anyerror = for (0..gathers) |k| {
            if (wire.monotonicNs() - t0 > patience_ns) break error.TestGathersNeverEnded;
            if (ends and k == 4) ender = std.Thread.spawn(.{}, Ender.run, .{ g, t.w.fds, r.what }) catch |e| break e;
            r.gather(f, t, stream, mem[(k % 2) * 3 * max ..][0 .. 3 * max], k) catch |e| break e;
        } else null;
        r.ms = (wire.monotonicNs() - t0) / ms;
        if (ender) |x| x.join();
        ender = null;
        if (failed == null) f.drain();
        r.bad = f.bad;
        r.open_uploads = f.open_uploads;
        if (t.w.second) |x| r.shared = x.moved.load(.acquire) + x.taken_back;
        const t1 = wire.monotonicNs();
        g.close();
        closed = true;
        r.close_ms = (wire.monotonicNs() - t1) / ms;
        if (failed) |e| return e;
    }

    /// Gather k in `half`: its data made, moved and read by work on the engine's stream, as the engine's kernels do.
    fn gather(r: *Rank, f: *FakeGpu, t: *tcp_coll.TcpColl, stream: gpu.Stream, half: []u8, k: usize) !void {
        const g = t.coll_();
        const n = sizes[k % sizes.len];
        const recv = half[half.len / 3 ..][0 .. 2 * n];
        const send = if (k % 3 == 0) recv[r.rank * n ..][0..n] else half[0..n]; // (in place, or not)
        _ = FakeGpu.push(0, .{ .fill = .{ .buf = send, .rank = r.rank, .k = k } });
        // nobody has asked for the last gather's upload: it still reads the memory this gather receives into
        f.open_uploads += @intFromBool(t.upload_pending and !f.ran(t.uploaded.handle));
        const p = try g.gatherBegin(.at(.prompt_attn, k % 40), @intFromPtr(send.ptr), @intFromPtr(recv.ptr), n, .u8, stream);
        try g.gatherEnd(p, stream);
        for (0..2) |rank| _ = FakeGpu.push(0, .{ .check = .{ .buf = recv[rank * n ..][0..n], .rank = rank, .k = k } });
    }
};

fn pair(what: What, two: [2]bool) ![2]Rank {
    const S = struct {
        var next: u16 = 0;
    };
    const port = 26000 + S.next;
    S.next += 2;
    var r = [2]Rank{ .{ .rank = 0, .port = port, .two = two[0], .what = what }, .{ .rank = 1, .port = port, .two = two[1], .what = what } };
    r[0].other = &r[1];
    r[1].other = &r[0];
    const t = try std.Thread.spawn(.{}, Rank.run, .{&r[1]});
    r[0].run();
    t.join();
    return r;
}

test "a prompt's gathers with one thread and with two: every byte of both halves, in place and not, uploads still open" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var dog: util.Watchdog = .{ .name = "gathers, one thread and two" };
    try dog.start();
    defer dog.stop();
    // (one rank alone with two: the bytes on the cables are the same; only the handshake refuses it)
    for ([_][2]bool{ .{ false, false }, .{ true, true }, .{ true, false } }) |two| {
        const r = try pair(.whole, two);
        for (r, two) |x, on| {
            try testing.expectEqual(@as(?anyerror, null), x.err);
            try testing.expectEqual(@as(usize, 0), x.bad);
            try testing.expectEqual(2 * Rank.sizes.len - 1, x.open_uploads); // (every gather but the first)
            // pieces of 4 MiB and more: 1 + 5 + 6 + 0 + 1 + 3 + 0 + 2 + 1, twice
            try testing.expectEqual(@as(u64, if (on) 38 else 0), x.shared);
        }
    }
}

test "a gather whose peer never comes, dies or that is cancelled ends in time, with one thread and with two" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var dog: util.Watchdog = .{ .name = "gathers that fail" };
    try dog.start();
    defer dog.stop();
    for ([_]bool{ false, true }) |two| {
        for ([_]struct { What, anyerror }{ .{ .no_peer, error.Timeout }, .{ .peer_dies, error.PeerLost }, .{ .cancelled, error.Aborted } }) |x| {
            const r = try pair(x[0], .{ two, two });
            try testing.expectEqual(@as(?anyerror, x[1]), r[0].err);
            try testing.expect(x[0] == .no_peer or r[1].err != null and r[1].err.? != error.TestGathersNeverEnded);
            for (r) |k| try testing.expect(k.ms < 15_000 and k.close_ms < 5_000 and k.bad == 0);
            if (x[0] != .no_peer) try testing.expect((r[0].shared > 0) == two);
        }
    }
}
