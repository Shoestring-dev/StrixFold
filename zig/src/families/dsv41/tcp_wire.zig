//! The TP2 collectives' data path over the USB4 links (tools/dsv41-hip/COLLECTIVES-DESIGN.md section 3): one TCP
//! socket per cable between the two ranks, a 48-byte header before every payload, and a nonblocking exchange that
//! spins on send/recv without poll() or sleeps. With SO_BUSY_POLL set, each recv on an empty queue runs the
//! thunderbolt_net NAPI poll in the calling thread; waiting for the receive interrupt instead costs ~128 us per
//! direction on these links (a 120 KiB request/response: 95-102 us spinning, 340-390 us waiting in poll()).
//! GPU-free: tcp_coll.zig stages device memory through it.
//!
//! The contract (coll.zig): both ranks call exchange with the same site and byte count in the same order; the headers
//! carry the session epoch, a sequence number, the site and the size, and any difference fails the call with
//! Mismatch. The first failure poisons the wire for good (later calls return it at once) and shuts the sockets down so
//! the peer's call fails promptly too. Deadlines: a call waits up to `arrival_ns` for the peer's first byte, then fails
//! with Timeout when no byte has moved in either direction for `progress_ns`; a closed peer fails it at once.
const std = @import("std");
const builtin = @import("builtin");
const Trace = @import("prefill_trace.zig").Trace;
const c = std.c;
const linux = std.os.linux;

extern "c" fn recvmsg(sockfd: c.fd_t, msg: *linux.msghdr, flags: u32) isize;

pub const magic: u32 = 0x31434654; // "TFC1"
pub const version: u16 = 1;
pub const max_links = 2;
/// Linux's TCP_RTO_MIN_US socket option (include/uapi/linux/tcp.h); kernels without it refuse it, which is reported.
const TCP_RTO_MIN_US: u32 = 45;

pub const Header = extern struct {
    magic: u32,
    version: u16,
    flags: u16,
    epoch: [16]u8,
    seq: u64,
    /// the whole payload of this call (before it is split over the links)
    bytes: u64,
    /// coll.Site: phase << 16 | layer
    site: u32,
    rank: u16,
    /// this link's part of the payload, and the number of parts
    part: u8,
    parts: u8,

    comptime {
        std.debug.assert(@sizeOf(Header) == 48);
    }
};

pub const Error = error{ PeerLost, Timeout, Mismatch, Aborted, SocketFailed };

pub const Options = struct {
    /// once the peer's bytes of a call flow, no byte moved in either direction for this long: Timeout
    progress_ns: u64 = 2 * std.time.ns_per_s,
    /// the peer's first byte of a call missing this long after the call began: Timeout (never less than progress_ns)
    arrival_ns: u64 = 0,
    /// SO_BUSY_POLL microseconds; 50 is the most an unprivileged socket may set here (net.core.busy_read)
    busy_poll_us: c_int = 50,
    /// TCP_RTO_MIN_US per socket (the kernel default floor is 200 ms; HZ=250 makes 8 ms the smallest it takes); 0 keeps
    /// the default
    rto_min_us: c_int = 8000,
    /// payloads of at least this many bytes are split evenly over every link
    stripe_min: usize = 4 << 20,
    /// connect retries for this long while the peer starts listening
    connect_ns: u64 = 300 * std.time.ns_per_s,
};

const State = enum(u32) { ok = 0, peer_lost, timeout, mismatch, aborted, socket_failed, closed };

fn stateError(s: State) Error {
    return switch (s) {
        .ok => unreachable,
        .peer_lost => error.PeerLost,
        .timeout => error.Timeout,
        .mismatch => error.Mismatch,
        .aborted, .closed => error.Aborted,
        .socket_failed => error.SocketFailed,
    };
}

fn errorState(e: Error) State {
    return switch (e) {
        error.PeerLost => .peer_lost,
        error.Timeout => .timeout,
        error.Mismatch => .mismatch,
        error.Aborted => .aborted,
        error.SocketFailed => .socket_failed,
    };
}

/// Wire.peer_wait_ns of a call that ended before the peer's first byte arrived.
pub const never_arrived = std.math.maxInt(u64);

pub fn monotonicNs() u64 {
    var ts: c.timespec = undefined;
    _ = c.clock_gettime(c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

pub const Wire = struct {
    fds: [max_links]c.fd_t = .{ -1, -1 },
    links: usize = 0,
    rank: u16,
    epoch: [16]u8,
    opt: Options,
    seq: u64 = 0,
    state: std.atomic.Value(u32) = .init(0),
    /// threads inside exchange or fail: raised before the state is read, read by close after it set the state (seq_cst)
    busy: std.atomic.Value(u32) = .init(0),
    /// the first failure's description, for the log: read through reason()
    why: [96]u8 = @splat(0),
    /// set once `why` is whole: the state is already set while it is being written
    why_set: std.atomic.Value(u32) = .init(0),
    /// how long the last call waited for the peer's first byte (never_arrived: it did not come); caller's thread only
    peer_wait_ns: u64 = 0,
    trace: ?*Trace = null,
    trace_seq: u64 = 0,
    trace_part: u32 = 0,
    /// the second thread of striped calls (null, the default: the caller's thread moves every part)
    second: ?*Second = null,

    /// Rank 0: listen on each address (one per link, its USB4 address), take one connection on each, and check its
    /// hello (magic, version, rank, epoch, link index). Rank 1: connect to each, retrying while rank 0 starts.
    pub fn open(rank: u16, addrs: []const [4]u8, port: u16, epoch: [16]u8, opt: Options) Error!Wire {
        if (addrs.len == 0 or addrs.len > max_links) return error.SocketFailed;
        var w: Wire = .{ .rank = rank, .epoch = epoch, .opt = opt };
        errdefer w.closeFds();
        for (addrs, 0..) |ip, i| {
            const fd = if (rank == 0) try listenOne(ip, port + @as(u16, @intCast(i))) else try connectOne(ip, port + @as(u16, @intCast(i)), opt.connect_ns);
            w.fds[i] = fd;
            w.links = i + 1;
            tune(fd, opt);
            try w.hello(i);
        }
        return w;
    }

    /// Two wires over already-connected sockets (tests; socketpair or loopback).
    pub fn fromFds(rank: u16, fds: []const c.fd_t, epoch: [16]u8, opt: Options) Wire {
        var w: Wire = .{ .rank = rank, .epoch = epoch, .opt = opt };
        for (fds, 0..) |fd, i| {
            w.fds[i] = fd;
            tune(fd, opt);
        }
        w.links = fds.len;
        return w;
    }

    fn hello(w: *Wire, link: usize) Error!void {
        const mine = Header{ .magic = magic, .version = version, .flags = 0, .epoch = w.epoch, .seq = 0, .bytes = 0, .site = 0, .rank = w.rank, .part = @intCast(link), .parts = @intCast(w.links) };
        var theirs: Header = undefined;
        try sendAll(w.fds[link], std.mem.asBytes(&mine));
        try recvAll(w.fds[link], std.mem.asBytes(&theirs));
        if (theirs.magic != magic or theirs.version != version or !std.mem.eql(u8, &theirs.epoch, &w.epoch) or
            theirs.rank != 1 - w.rank or theirs.part != link) return error.Mismatch;
    }

    fn closeFds(w: *Wire) void {
        for (w.fds[0..w.links]) |*fd| {
            if (fd.* >= 0) _ = c.close(fd.*);
            fd.* = -1;
        }
    }

    /// The first failure, if any.
    pub fn status(w: *const Wire) ?Error {
        const s: State = @fromBackingInt(@intCast(w.state.load(.seq_cst))); // (a plain load on x86, as acquire is)
        return if (s == .ok) null else stateError(s);
    }

    /// The first failure's description; empty without one, and while another thread is still writing it. Any thread.
    pub fn reason(w: *const Wire) []const u8 {
        return if (w.why_set.load(.acquire) != 0) std.mem.sliceTo(&w.why, 0) else "";
    }

    /// Fails the call in flight and every later one with Aborted (unless already failed) and shuts the sockets down,
    /// so the peer's call fails with PeerLost. Idempotent; any thread.
    pub fn abort(w: *Wire) void {
        w.fail(error.Aborted, "aborted");
    }

    fn fail(w: *Wire, e: Error, why: []const u8) void {
        _ = w.busy.fetchAdd(1, .seq_cst);
        defer _ = w.busy.fetchSub(1, .release);
        if (w.state.cmpxchgStrong(0, @backingInt(errorState(e)), .seq_cst, .seq_cst) == null) {
            const n = @min(why.len, w.why.len - 1);
            @memcpy(w.why[0..n], why[0..n]);
            w.why_set.store(1, .release);
            for (w.fds[0..w.links]) |fd| {
                if (fd < 0) continue;
                holdAt(.failure_shutdown);
                _ = c.shutdown(fd, linux.SHUT.RDWR);
            }
        }
    }

    /// Aborts a call in flight and every later one; the sockets stay open until close.
    pub fn shutdown(w: *Wire) void {
        _ = w.state.cmpxchgStrong(0, @backingInt(State.closed), .seq_cst, .seq_cst);
        for (w.fds[0..w.links]) |fd| {
            if (fd >= 0) _ = c.shutdown(fd, linux.SHUT.RDWR);
        }
    }

    /// Aborts a call in flight, waits up to `ns` for exchange and fail to leave, and closes the sockets if they did.
    pub fn close(w: *Wire, ns: u64) void {
        w.shutdown();
        const t0 = monotonicNs();
        if (w.busy.load(.seq_cst) != 0) holdAt(.close_waits);
        while (w.busy.load(.seq_cst) != 0 and monotonicNs() - t0 < ns) std.atomic.spinLoopHint();
        if (w.busy.load(.seq_cst) == 0) w.closeFds();
    }

    /// Sends `out` and receives the peer's equally long payload into `in`, both at once. The payload is split over the
    /// links when it is at least opt.stripe_min bytes and there is more than one link.
    pub fn exchange(w: *Wire, site: u32, out: []const u8, in: []u8) Error!void {
        w.peer_wait_ns = never_arrived;
        _ = w.busy.fetchAdd(1, .seq_cst); // before the state is read (busy)
        defer _ = w.busy.fetchSub(1, .acq_rel);
        if (w.status()) |e| return e;
        holdAt(.exchange_entered);
        if (out.len != in.len) return w.failed(error.Mismatch, "local send and receive sizes differ");
        w.seq += 1;
        const parts: usize = if (w.links > 1 and out.len >= w.opt.stripe_min) w.links else 1;
        var io: [max_links]Part = undefined;
        const chunk = (out.len + parts - 1) / parts;
        for (0..parts) |i| {
            const lo = @min(out.len, i * chunk);
            const hi = @min(out.len, lo + chunk);
            io[i] = .{
                .fd = w.fds[i],
                .hdr_out = .{ .magic = magic, .version = version, .flags = 0, .epoch = w.epoch, .seq = w.seq, .bytes = out.len, .site = site, .rank = w.rank, .part = @intCast(i), .parts = @intCast(parts) },
                .out = out[lo..hi],
                .in = in[lo..hi],
            };
        }
        if (parts == 2) if (w.second) |second| return w.exchangeSplit(second, &io);
        return w.run(io[0..parts]);
    }

    /// The same call with the second thread on the second part.
    fn exchangeSplit(w: *Wire, second: *Second, io: *[max_links]Part) Error!void {
        const t0 = monotonicNs();
        var call: Call = .{ .t0 = t0, .last = .init(t0) };
        defer w.peer_wait_ns = call.arrived.load(.monotonic);
        const r = second.share(w, &call, io);
        // logged here, once the failure is out and no other thread is in the call: a log line may block
        r catch for (io, call.differs) |*p, differs| if (differs) logMismatch(w, p);
        return r;
    }

    /// The clocks of a call that two threads share.
    const Call = struct {
        t0: u64,
        /// when any byte last moved
        last: std.atomic.Value(u64),
        /// how long after t0 the peer's first byte came
        arrived: std.atomic.Value(u64) = .init(never_arrived),
        /// parts whose header is not the one expected
        differs: [max_links]bool = @splat(false),

        /// Bytes moved at `now`. Never back: the other thread's time may be the newer one.
        fn movedAt(call: *Call, now: u64) void {
            _ = call.last.fetchMax(now, .monotonic);
        }
    };

    fn failed(w: *Wire, e: Error, why: []const u8) Error {
        w.fail(e, why);
        return w.status() orelse e;
    }

    const Part = struct {
        fd: c.fd_t,
        hdr_out: Header,
        hdr_in: Header = undefined,
        out: []const u8,
        in: []u8,
        sent: usize = 0, // header + payload bytes sent
        got: usize = 0, // header + payload bytes received
        checked: bool = false,

        fn total(p: *const Part) usize {
            return @sizeOf(Header) + p.out.len;
        }
    };

    fn run(w: *Wire, parts: []Part) Error!void {
        const t0 = monotonicNs();
        var last = t0;
        var idle: u32 = 0;
        while (true) {
            var moved = false;
            var all = true;
            for (parts) |*p| {
                if (p.sent < p.total()) {
                    all = false;
                    switch (sendPart(p)) {
                        .moved => moved = true,
                        .again => {},
                        .closed => return w.failed(error.PeerLost, "peer closed while sending"),
                        .err => return w.failed(error.SocketFailed, "send failed"),
                    }
                }
                if (p.got < p.total()) {
                    all = false;
                    switch (recvPart(p)) {
                        .moved => {
                            moved = true;
                            // marked here: a small call can end in the pass its first byte arrives
                            if (w.peer_wait_ns == never_arrived) {
                                w.peer_wait_ns = monotonicNs() - t0;
                                if (w.trace) |tr| tr.record(.tcp_peer_seen, w.trace_seq, p.hdr_out.site, p.hdr_out.bytes, w.trace_part);
                            }
                        },
                        .again => {},
                        .closed => return w.failed(error.PeerLost, "peer closed while receiving"),
                        .err => return w.failed(error.SocketFailed, "receive failed"),
                    }
                    if (!p.checked and p.got >= @sizeOf(Header)) {
                        if (!w.headerMatches(p)) {
                            logMismatch(w, p);
                            return w.failed(error.Mismatch, "peer header differs (sequence, site, size or epoch)");
                        }
                        p.checked = true;
                    }
                }
            }
            if (all) return;
            if (w.state.load(.monotonic) != 0) return w.status().?;
            if (moved) {
                idle = 0;
                last = monotonicNs();
                continue;
            }
            idle +%= 1;
            if (idle % 1024 != 0) continue;
            const now = monotonicNs();
            if (w.peer_wait_ns == never_arrived) {
                // the peer has not entered this call: our stalled sends and empty receives are not judged yet
                if (now - t0 > @max(w.opt.arrival_ns, w.opt.progress_ns))
                    return w.failed(error.Timeout, "the peer did not arrive within the limit");
            } else if (now - last > w.opt.progress_ns) {
                return w.failed(error.Timeout, "no progress within the deadline");
            }
        }
    }

    /// `run` for one part of a call that two threads share: the call's clocks, a mismatch is logged by exchangeSplit.
    fn runSplit(w: *Wire, call: *Call, p: *Part) Error!void {
        var idle: u32 = 0;
        var late = false; // a limit has passed: one more look at the sockets and the clocks before the call fails
        while (true) {
            var moved = false;
            if (p.sent < p.total()) switch (sendPart(p)) {
                .moved => {
                    moved = true;
                    call.movedAt(monotonicNs());
                },
                .again => {},
                .closed => return w.failed(error.PeerLost, "peer closed while sending"),
                .err => return w.failed(error.SocketFailed, "send failed"),
            };
            if (p.got < p.total()) {
                switch (recvPart(p)) {
                    .moved => {
                        moved = true;
                        const now = monotonicNs();
                        // before the arrival is published: who sees it judges progress from here
                        call.movedAt(now);
                        if (call.arrived.load(.monotonic) == never_arrived) {
                            const first = call.arrived.cmpxchgStrong(never_arrived, now - call.t0, .release, .monotonic) == null;
                            holdAt(.peer_arrived);
                            if (first) if (w.trace) |tr| tr.record(.tcp_peer_seen, w.trace_seq, p.hdr_out.site, p.hdr_out.bytes, w.trace_part);
                        }
                    },
                    .again => {},
                    .closed => return w.failed(error.PeerLost, "peer closed while receiving"),
                    .err => return w.failed(error.SocketFailed, "receive failed"),
                }
                if (!p.checked and p.got >= @sizeOf(Header)) {
                    if (!w.headerMatches(p)) {
                        call.differs[p.hdr_out.part] = true;
                        return w.failed(error.Mismatch, "peer header differs (sequence, site, size or epoch)");
                    }
                    p.checked = true;
                }
            }
            if (p.sent == p.total() and p.got == p.total()) return;
            if (w.state.load(.monotonic) != 0) return w.status().?;
            if (moved) {
                idle = 0;
                late = false;
                continue;
            }
            idle +%= 1;
            if (idle % 1024 != 0) continue;
            const here = call.arrived.load(.acquire) != never_arrived;
            const since = if (here) call.last.load(.monotonic) else call.t0;
            const limit = if (here) w.opt.progress_ns else @max(w.opt.arrival_ns, w.opt.progress_ns);
            if (monotonicNs() -| since <= limit) {
                late = false;
            } else if (!late) {
                late = true;
                holdAt(.limit_passed);
            } else return w.failed(error.Timeout, if (here) "no progress within the deadline" else "the peer did not arrive within the limit");
        }
    }

    /// Both headers of an exchange that differ, one line (no payload): where the ranks' sequences parted. Site is
    /// coll.Phase's number / layer.
    fn logMismatch(w: *const Wire, p: *const Part) void {
        const h = p.hdr_in;
        const m = p.hdr_out;
        const other = h.magic != magic or h.version != version or !std.mem.eql(u8, &h.epoch, &w.epoch);
        std.log.warn("collectives: rank {d} wire header mismatch: this rank's seq {d} site {d}/{d} bytes {d} part {d}/{d}, the peer's (rank {d}) seq {d} site {d}/{d} bytes {d} part {d}/{d}{s}", .{
            w.rank,                                                 m.seq, m.site >> 16, m.site & 0xffff, m.bytes, m.part, m.parts,
            h.rank,                                                 h.seq, h.site >> 16, h.site & 0xffff, h.bytes, h.part, h.parts,
            if (other) "; magic, version or epoch differs" else "",
        });
    }

    fn headerMatches(w: *const Wire, p: *const Part) bool {
        const h = p.hdr_in;
        const m = p.hdr_out;
        return h.magic == magic and h.version == version and std.mem.eql(u8, &h.epoch, &w.epoch) and h.seq == m.seq and
            h.bytes == m.bytes and h.site == m.site and h.rank == 1 - w.rank and h.part == m.part and h.parts == m.parts and
            h.flags == 0;
    }
};

/// Moves the second link's part of a wire's striped calls while the caller moves the first's: the same bytes.
pub const Second = struct {
    gpa: std.mem.Allocator,
    /// who may still touch this memory: owner, gathers that hold it, its thread (thread_share); the last frees it
    users: std.atomic.Value(u32) = .init(1 + thread_share),
    /// the core asked for (< 0: none of its own), and what its thread got (no_core: not pinned)
    cpu: i32,
    core: std.atomic.Value(i32) = .init(not_yet),
    state: std.atomic.Value(u32) = .init(free),
    bell: std.atomic.Value(u32) = .init(0),
    asleep: std.atomic.Value(u32) = .init(0),
    watching: std.atomic.Value(u32) = .init(0),
    stopping: std.atomic.Value(u32) = .init(0),
    w: *Wire = undefined,
    call: *Wire.Call = undefined,
    part: *Wire.Part = undefined,
    failure: ?Error = null,
    /// parts its thread moved (that thread counts them), and parts the caller took back (the caller does)
    moved: std.atomic.Value(u64) = .init(0),
    taken_back: u64 = 0,

    const thread_share = 1 << 16;
    const free = 0;
    const posted = 1;
    const taken = 2;
    const done = 3;
    pub const no_core = -1;
    const not_yet = -2;

    /// `gpa` must be safe for any thread: whoever leaves last frees with it.
    pub fn open(gpa: std.mem.Allocator, cpu: i32) !*Second {
        const s = try gpa.create(Second);
        errdefer gpa.destroy(s);
        s.* = .{ .gpa = gpa, .cpu = cpu };
        (try std.Thread.spawn(.{}, loop, .{s})).detach(); // (nothing joins it: close waits for its share, up to a limit)
        return s;
    }

    /// The core its thread runs on, once it has tried (at most `ns` from now); no_core: not pinned, or not known yet.
    pub fn pinned(s: *Second, ns: u64) i32 {
        const t0 = monotonicNs();
        while (s.core.load(.acquire) == not_yet and monotonicNs() - t0 < ns) std.Thread.yield() catch {};
        return @max(no_core, s.core.load(.acquire));
    }

    /// Ends the thread, gives up the owner's share. False: the thread has not left after `ns`, so its wire must stay.
    pub fn close(s: *Second, ns: u64) bool {
        s.stopping.store(1, .seq_cst);
        s.ring();
        const t0 = monotonicNs();
        while (s.users.load(.acquire) >= thread_share and monotonicNs() - t0 < ns) std.Thread.yield() catch {};
        const left = s.users.load(.acquire) < thread_share;
        s.drop(1);
        return left;
    }

    /// For a gather with striped calls: the thread wakes and spins until release, and this memory stays until then.
    pub fn hold(s: *Second) void {
        _ = s.users.fetchAdd(1, .monotonic);
        s.watching.store(1, .seq_cst);
        s.ring();
    }

    pub fn release(s: *Second) void {
        s.watching.store(0, .release);
        s.drop(1);
    }

    fn drop(s: *Second, share_: u32) void {
        if (s.users.fetchSub(share_, .acq_rel) == share_) s.gpa.destroy(s);
    }

    fn ring(s: *Second) void {
        _ = s.bell.fetchAdd(1, .seq_cst);
        if (s.asleep.load(.seq_cst) != 0) _ = linux.futex_3arg(&s.bell.raw, .{ .cmd = .WAKE, .private = true }, 1);
    }

    fn share(s: *Second, w: *Wire, call: *Wire.Call, parts: *[max_links]Wire.Part) Error!void {
        s.w = w;
        s.call = call;
        s.part = &parts[1];
        s.state.store(posted, .seq_cst);
        s.ring();
        holdAt(.half_posted);
        const mine = w.runSplit(call, &parts[0]);
        // a part it has not taken yet is the caller's again: no call waits for a sleeping thread
        if (s.state.cmpxchgStrong(posted, free, .acquire, .acquire) == null) {
            s.taken_back += 1;
            try mine;
            return w.runSplit(call, &parts[1]);
        }
        // it took it: parts and call are on this stack, so wait for it; its run ends by the call's own limits
        while (s.state.load(.acquire) != done) std.atomic.spinLoopHint();
        s.state.store(free, .release);
        try mine;
        if (s.failure) |e| return e;
    }

    /// The thread. It logs nothing: a blocked stderr must not keep a part from its caller.
    fn loop(s: *Second) void {
        defer s.drop(thread_share);
        s.core.store(if (s.cpu >= 0 and pin(@intCast(s.cpu))) s.cpu else no_core, .release);
        while (true) {
            const bell = s.bell.load(.seq_cst); // before what it announces is read
            if (s.state.load(.seq_cst) == posted and s.state.cmpxchgStrong(posted, taken, .acquire, .monotonic) == null) {
                holdAt(.second_took);
                s.failure = if (s.w.runSplit(s.call, s.part)) |_| null else |e| e;
                _ = s.moved.fetchAdd(1, .monotonic);
                s.state.store(done, .release);
                continue;
            }
            if (s.stopping.load(.seq_cst) != 0) return;
            if (s.watching.load(.seq_cst) != 0) {
                std.atomic.spinLoopHint();
                continue;
            }
            s.asleep.store(1, .seq_cst);
            _ = linux.futex_4arg(&s.bell.raw, .{ .cmd = .WAIT, .private = true }, bell, null);
            s.asleep.store(0, .seq_cst);
        }
    }

    fn pin(cpu: usize) bool {
        const bits = @bitSizeOf(usize);
        var set: linux.cpu_set_t = @splat(0);
        if (cpu / bits >= set.len) return false;
        set[cpu / bits] = @as(usize, 1) << @intCast(cpu % bits);
        return if (linux.sched_setaffinity(0, &set)) |_| true else |_| false;
    }
};

const Step = enum { moved, again, closed, err };

/// Tests only: a place where a thread can be held (Hold); nothing in any other build.
inline fn holdAt(comptime p: Place) void {
    if (builtin.is_test) Hold.pass(p);
}
const Place = enum { exchange_entered, failure_shutdown, close_waits, half_posted, second_took, peer_arrived, limit_passed };

fn sendPart(p: *Wire.Part) Step {
    const hdr = std.mem.asBytes(&p.hdr_out);
    var iov: [2]std.posix.iovec_const = undefined;
    var n_iov: usize = 0;
    if (p.sent < hdr.len) {
        iov[0] = .{ .base = hdr.ptr + p.sent, .len = hdr.len - p.sent };
        iov[1] = .{ .base = p.out.ptr, .len = p.out.len };
        n_iov = if (p.out.len > 0) 2 else 1;
    } else {
        const off = p.sent - hdr.len;
        iov[0] = .{ .base = p.out.ptr + off, .len = p.out.len - off };
        n_iov = 1;
    }
    const msg: c.msghdr_const = .{ .name = null, .namelen = 0, .iov = &iov, .iovlen = n_iov, .control = null, .controllen = 0, .flags = 0 };
    const r = c.sendmsg(p.fd, &msg, linux.MSG.DONTWAIT | linux.MSG.NOSIGNAL);
    if (r > 0) {
        p.sent += @intCast(r);
        return .moved;
    }
    return switch (c.errno(r)) {
        .AGAIN, .INTR => .again,
        .PIPE, .CONNRESET => .closed,
        else => .err,
    };
}

fn recvPart(p: *Wire.Part) Step {
    const hdr = std.mem.asBytes(&p.hdr_in);
    var iov: [2]std.posix.iovec = undefined;
    var n_iov: usize = 0;
    if (p.got < hdr.len) {
        iov[0] = .{ .base = hdr.ptr + p.got, .len = hdr.len - p.got };
        iov[1] = .{ .base = p.in.ptr, .len = p.in.len };
        n_iov = if (p.in.len > 0) 2 else 1;
    } else {
        const off = p.got - hdr.len;
        iov[0] = .{ .base = p.in.ptr + off, .len = p.in.len - off };
        n_iov = 1;
    }
    var msg: linux.msghdr = .{ .name = null, .namelen = 0, .iov = &iov, .iovlen = n_iov, .control = null, .controllen = 0, .flags = 0 };
    const r = recvmsg(p.fd, &msg, linux.MSG.DONTWAIT);
    if (r > 0) {
        p.got += @intCast(r);
        return .moved;
    }
    if (r == 0) return .closed;
    return switch (c.errno(r)) {
        .AGAIN, .INTR => .again,
        .CONNRESET => .closed,
        else => .err,
    };
}

/// TCP_NODELAY, SO_BUSY_POLL and the RTO floor; a refused option is reported, not fatal (the exchange still works,
/// only slower or with the kernel's 200 ms RTO floor).
fn tune(fd: c.fd_t, opt: Options) void {
    const one: c_int = 1;
    _ = c.setsockopt(fd, c.IPPROTO.TCP, linux.TCP.NODELAY, std.mem.asBytes(&one), @sizeOf(c_int));
    if (opt.busy_poll_us > 0 and c.setsockopt(fd, c.SOL.SOCKET, linux.SO.BUSY_POLL, std.mem.asBytes(&opt.busy_poll_us), @sizeOf(c_int)) != 0)
        std.log.warn("tcp_wire: SO_BUSY_POLL={d} refused; receives will wait for interrupts", .{opt.busy_poll_us});
    if (opt.rto_min_us > 0 and c.setsockopt(fd, c.IPPROTO.TCP, TCP_RTO_MIN_US, std.mem.asBytes(&opt.rto_min_us), @sizeOf(c_int)) != 0)
        std.log.warn("tcp_wire: TCP_RTO_MIN_US={d} refused; retransmission timeouts keep the kernel floor", .{opt.rto_min_us});
}

fn sockaddr(ip: [4]u8, port: u16) c.sockaddr.in {
    return .{ .port = std.mem.nativeToBig(u16, port), .addr = @bitCast(ip) };
}

fn listenOne(ip: [4]u8, port: u16) Error!c.fd_t {
    const fd = c.socket(c.AF.INET, c.SOCK.STREAM, 0);
    if (fd < 0) return error.SocketFailed;
    defer _ = c.close(fd);
    const one: c_int = 1;
    _ = c.setsockopt(fd, c.SOL.SOCKET, c.SO.REUSEADDR, std.mem.asBytes(&one), @sizeOf(c_int));
    var a = sockaddr(ip, port);
    if (c.bind(fd, @ptrCast(&a), @sizeOf(c.sockaddr.in)) != 0) return error.SocketFailed;
    if (c.listen(fd, 1) != 0) return error.SocketFailed;
    const peer = c.accept(fd, null, null);
    if (peer < 0) return error.SocketFailed;
    return peer;
}

fn connectOne(ip: [4]u8, port: u16, ns: u64) Error!c.fd_t {
    const t0 = monotonicNs();
    while (true) {
        const fd = c.socket(c.AF.INET, c.SOCK.STREAM, 0);
        if (fd < 0) return error.SocketFailed;
        var a = sockaddr(ip, port);
        if (c.connect(fd, @ptrCast(&a), @sizeOf(c.sockaddr.in)) == 0) return fd;
        _ = c.close(fd);
        if (monotonicNs() - t0 > ns) return error.SocketFailed;
        var d: c.timespec = .{ .sec = 0, .nsec = 100 * std.time.ns_per_ms };
        _ = c.nanosleep(&d, null);
    }
}

/// Blocking full send and receive for the hellos (before the wire is in use).
fn sendAll(fd: c.fd_t, buf: []const u8) Error!void {
    var done: usize = 0;
    while (done < buf.len) {
        const n = c.send(fd, buf.ptr + done, buf.len - done, linux.MSG.NOSIGNAL);
        if (n <= 0) {
            if (n < 0 and c.errno(n) == .INTR) continue;
            return error.PeerLost;
        }
        done += @intCast(n);
    }
}

fn recvAll(fd: c.fd_t, buf: []u8) Error!void {
    var done: usize = 0;
    while (done < buf.len) {
        const n = c.recv(fd, buf.ptr + done, buf.len - done, 0);
        if (n <= 0) {
            if (n < 0 and c.errno(n) == .INTR) continue;
            return error.PeerLost;
        }
        done += @intCast(n);
    }
}

// ---------------------------------------------------------------------------------------------------------------- tests

const testing = std.testing;
const util = @import("wire_test_util.zig");

fn pairs(n: usize) ![2][max_links]c.fd_t {
    var a: [max_links]c.fd_t = .{ -1, -1 };
    var b: [max_links]c.fd_t = .{ -1, -1 };
    for (0..n) |i| {
        var sv: [2]c.fd_t = undefined;
        if (c.socketpair(c.AF.UNIX, c.SOCK.STREAM, 0, &sv) != 0) return error.SocketFailed;
        a[i] = sv[0];
        b[i] = sv[1];
    }
    return .{ a, b };
}

fn fill(buf: []u8, seed: u64) void {
    var x = seed *% 0x9E3779B97F4A7C15 +% 1;
    for (buf) |*b| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        b.* = @truncate(x);
    }
}

const Peer = struct {
    w: *Wire,
    sizes: []const usize,
    sites: []const u32,
    result: ?Error = null,
    bad: usize = 0,

    fn run(p: *Peer) void {
        const a = std.heap.page_allocator;
        const out = a.alloc(u8, 3 << 20) catch return;
        defer a.free(out);
        const in = a.alloc(u8, 3 << 20) catch return;
        defer a.free(in);
        const want = a.alloc(u8, 3 << 20) catch return;
        defer a.free(want);
        for (p.sizes, p.sites, 0..) |n, s, k| {
            fill(out[0..n], k * 2 + p.w.rank);
            p.w.exchange(s, out[0..n], in[0..n]) catch |e| {
                p.result = e;
                return;
            };
            fill(want[0..n], k * 2 + (1 - p.w.rank));
            if (!std.mem.eql(u8, want[0..n], in[0..n])) p.bad += 1;
        }
    }
};

const test_epoch: [16]u8 = @splat(7);
const test_opt: Options = .{ .busy_poll_us = 0, .rto_min_us = 0, .progress_ns = 300 * std.time.ns_per_ms, .stripe_min = 1 << 20 };

fn runPair(links: usize, sizes0: []const usize, sites0: []const u32, sizes1: []const usize, sites1: []const u32) ![2]Peer {
    const fds = try pairs(links);
    var w0 = Wire.fromFds(0, fds[0][0..links], test_epoch, test_opt);
    var w1 = Wire.fromFds(1, fds[1][0..links], test_epoch, test_opt);
    defer w0.close(std.time.ns_per_s);
    defer w1.close(std.time.ns_per_s);
    var p0: Peer = .{ .w = &w0, .sizes = sizes0, .sites = sites0 };
    var p1: Peer = .{ .w = &w1, .sizes = sizes1, .sites = sites1 };
    const t = try std.Thread.spawn(.{}, Peer.run, .{&p1});
    p0.run();
    t.join();
    return .{ p0, p1 };
}

test "payloads cross in both directions, one link and striped over two" {
    const sizes = [_]usize{ 0, 40, 20480, 122880, 1048576, 3 << 20, 7 };
    const sites = [_]u32{ 1, 2, 3, 4, 5, 6, 7 };
    for ([_]usize{ 1, 2 }) |links| {
        const r = try runPair(links, &sizes, &sites, &sizes, &sites);
        try testing.expectEqual(@as(?Error, null), r[0].result);
        try testing.expectEqual(@as(?Error, null), r[1].result);
        try testing.expectEqual(@as(usize, 0), r[0].bad + r[1].bad);
    }
}

test "a different site, size or order fails both ranks with Mismatch" {
    const r = try runPair(1, &.{ 64, 64 }, &.{ 1, 2 }, &.{ 64, 64 }, &.{ 1, 3 });
    try testing.expectEqual(@as(?Error, error.Mismatch), r[0].result);
    try testing.expect(r[1].result != null);
    const r2 = try runPair(1, &.{128}, &.{1}, &.{256}, &.{1});
    try testing.expect(r2[0].result != null and r2[1].result != null);
}

test "a silent peer times out, a closed peer is lost, and the failure sticks" {
    const fds = try pairs(1);
    var w0 = Wire.fromFds(0, fds[0][0..1], test_epoch, test_opt);
    var buf: [16]u8 = @splat(1);
    var in: [16]u8 = undefined;
    const t0 = monotonicNs();
    try testing.expectError(error.Timeout, w0.exchange(1, &buf, &in));
    const took = monotonicNs() - t0;
    try testing.expect(took >= 250 * std.time.ns_per_ms and took < 3 * std.time.ns_per_s);
    try testing.expectError(error.Timeout, w0.exchange(1, &buf, &in));
    w0.close(std.time.ns_per_s);

    const fds2 = try pairs(1);
    var w1 = Wire.fromFds(0, fds2[0][0..1], test_epoch, test_opt);
    defer w1.close(std.time.ns_per_s);
    _ = c.close(fds2[1][0]);
    try testing.expectError(error.PeerLost, w1.exchange(1, &buf, &in));
}

test "abort from another thread ends a waiting call; the peer then loses its link" {
    const fds = try pairs(1);
    var w0 = Wire.fromFds(0, fds[0][0..1], test_epoch, .{ .busy_poll_us = 0, .rto_min_us = 0, .progress_ns = 10 * std.time.ns_per_s });
    var w1 = Wire.fromFds(1, fds[1][0..1], test_epoch, test_opt);
    defer w0.close(std.time.ns_per_s);
    defer w1.close(std.time.ns_per_s);
    const Aborter = struct {
        fn run(w: *Wire) void {
            var d: c.timespec = .{ .sec = 0, .nsec = 50 * std.time.ns_per_ms };
            _ = c.nanosleep(&d, null);
            w.abort();
        }
    };
    const t = try std.Thread.spawn(.{}, Aborter.run, .{&w0});
    var buf: [16]u8 = @splat(1);
    var in: [16]u8 = undefined;
    const t0 = monotonicNs();
    try testing.expectError(error.Aborted, w0.exchange(1, &buf, &in));
    try testing.expect(monotonicNs() - t0 < 2 * std.time.ns_per_s);
    t.join();
    try testing.expectError(error.PeerLost, w1.exchange(1, &buf, &in));
}

/// Tests only: this thread stops at `place` until told to go on (at most limit_ns: a broken test ends, and says so).
const Hold = struct {
    place: Place,
    reached: std.atomic.Value(bool) = .init(false),
    go: std.atomic.Value(bool) = .init(false),
    timed_out: bool = false,

    const limit_ns = 10 * std.time.ns_per_s;
    threadlocal var mine: ?*Hold = null;

    fn pass(p: Place) void {
        const h = mine orelse return;
        if (h.place != p) return;
        mine = null;
        h.reached.store(true, .release);
        h.timed_out = !await(&h.go);
    }

    /// Whether `flag` was raised within limit_ns.
    fn await(flag: *std.atomic.Value(bool)) bool {
        const t0 = monotonicNs();
        while (!flag.load(.acquire)) {
            if (monotonicNs() - t0 > limit_ns) return false;
            std.atomic.spinLoopHint();
        }
        return true;
    }
};

/// close against a thread held at `place` inside `call`: it must say it waits, and the socket stay open until then.
fn closeAgainst(place: Place, comptime call: fn (*Wire) void) !void {
    const fds = try pairs(1);
    defer _ = c.close(fds[1][0]);
    const fd = fds[0][0];
    var w = Wire.fromFds(0, fds[0][0..1], test_epoch, test_opt);
    var user: Hold = .{ .place = place };
    var closer: Hold = .{ .place = .close_waits };
    const T = struct {
        fn use(x: *Wire, h: *Hold) void {
            Hold.mine = h;
            call(x);
        }
        fn close(x: *Wire, h: *Hold) void {
            Hold.mine = h;
            x.close(2 * Hold.limit_ns);
        }
    };
    {
        const t = try std.Thread.spawn(.{}, T.use, .{ &w, &user });
        defer t.join();
        defer user.go.store(true, .release);
        try testing.expect(Hold.await(&user.reached));
        const x = try std.Thread.spawn(.{}, T.close, .{ &w, &closer });
        defer x.join();
        defer closer.go.store(true, .release);
        // (after this the socket goes only when the held thread has left)
        try testing.expect(Hold.await(&closer.reached));
        try testing.expect(c.fcntl(fd, c.F.GETFD) >= 0);
        closer.go.store(true, .release);
        var d: c.timespec = .{ .sec = 0, .nsec = 20 * std.time.ns_per_ms };
        _ = c.nanosleep(&d, null);
        try testing.expect(c.fcntl(fd, c.F.GETFD) >= 0);
        user.go.store(true, .release); // before the closer is joined
    }
    try testing.expect(!user.timed_out and !closer.timed_out);
    try testing.expectEqual(@as(c.fd_t, -1), w.fds[0]);
}

test "shutdown ends a call and keeps the sockets; close after it gives them up" {
    const fds = try pairs(1);
    defer _ = c.close(fds[1][0]);
    var w = Wire.fromFds(0, fds[0][0..1], test_epoch, test_opt);
    w.shutdown();
    var buf: [16]u8 = @splat(1);
    var in: [16]u8 = undefined;
    try testing.expectError(error.Aborted, w.exchange(1, &buf, &in));
    try testing.expectEqual(fds[0][0], w.fds[0]);
    try testing.expect(c.fcntl(fds[0][0], c.F.GETFD) >= 0);
    w.close(std.time.ns_per_s);
    try testing.expectEqual(@as(c.fd_t, -1), w.fds[0]);
}

test "close waits for a failure still shutting the sockets down" {
    try closeAgainst(.failure_shutdown, Wire.abort);
}

test "close waits for an exchange that has just entered" {
    try closeAgainst(.exchange_entered, struct {
        fn call(w: *Wire) void {
            var buf: [16]u8 = @splat(1);
            var in: [16]u8 = undefined;
            w.exchange(1, &buf, &in) catch {};
        }
    }.call);
}

test "a failure's description is empty until it is whole" {
    var w: Wire = .{ .rank = 0, .epoch = @splat(0), .opt = .{} };
    try std.testing.expectEqualStrings("", w.reason());
    // another thread's failure between its state and its text
    w.state.store(@backingInt(State.aborted), .release);
    @memcpy(w.why[0..3], "abo");
    try std.testing.expectEqual(@as(?Error, error.Aborted), w.status());
    try std.testing.expectEqualStrings("", w.reason());
    var v: Wire = .{ .rank = 0, .epoch = @splat(0), .opt = .{} };
    v.abort();
    v.fail(error.Timeout, "a later failure");
    try std.testing.expectEqualStrings("aborted", v.reason());
}

test "a peer from another session is refused" {
    const fds = try pairs(1);
    var w0 = Wire.fromFds(0, fds[0][0..1], test_epoch, test_opt);
    var w1 = Wire.fromFds(1, fds[1][0..1], @as([16]u8, @splat(9)), test_opt);
    defer w0.close(std.time.ns_per_s);
    defer w1.close(std.time.ns_per_s);
    var p0: Peer = .{ .w = &w0, .sizes = &.{32}, .sites = &.{1} };
    var p1: Peer = .{ .w = &w1, .sizes = &.{32}, .sites = &.{1} };
    const t = try std.Thread.spawn(.{}, Peer.run, .{&p1});
    p0.run();
    t.join();
    try testing.expectEqual(@as(?Error, error.Mismatch), p0.result);
    try testing.expectEqual(@as(?Error, error.Mismatch), p1.result);
}

/// Two ranks' wires over two TCP loopback connections each (one a cable).
fn loopback(port: u16, opt: Options) ![2]Wire {
    const ips: [2][4]u8 = @splat(util.address());
    const Far = struct {
        fn run(to: *const [2][4]u8, p: u16, o: Options, w: *Error!Wire) void {
            w.* = Wire.open(1, to, p, test_epoch, o);
        }
    };
    var far: Error!Wire = error.SocketFailed;
    const t = try std.Thread.spawn(.{}, Far.run, .{ &ips, port, opt, &far });
    const near = Wire.open(0, &ips, port, test_epoch, opt);
    t.join();
    return .{ try near, try far };
}

fn testPort() u16 {
    const S = struct {
        var next: std.atomic.Value(u16) = .init(0);
    };
    return 27000 + S.next.fetchAdd(2, .monotonic);
}

test "a second thread on either rank, both or none: the same payloads, small, striped and odd" {
    var dog: util.Watchdog = .{ .name = "second thread payloads" };
    try dog.start();
    defer dog.stop();
    var sizes: [160]usize = undefined;
    var sites: [160]u32 = undefined;
    var x: u64 = 0x2545F4914F6CDD1D;
    for (&sizes, &sites, 0..) |*n, *s, i| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        n.* = switch (i % 8) {
            0 => 1 << 20, // the smallest striped call, and one byte either side
            1 => (1 << 20) - 1,
            2 => (1 << 20) + 1,
            3 => x % 4096,
            else => x % (3 << 20),
        };
        s.* = @truncate(i);
    }
    for (0..4) |who| {
        var w = try loopback(testPort(), test_opt);
        defer for (&w) |*k| k.close(std.time.ns_per_s);
        defer for (&w) |*k| if (k.second) |s| std.debug.assert(s.close(Hold.limit_ns));
        for (&w, 0..) |*k, r| if (who >> @intCast(r) & 1 != 0) {
            k.second = try Second.open(testing.allocator, -1);
        };
        // (rank 1's sleeps between calls: each one rings it awake)
        if (w[0].second) |s| s.hold();
        defer if (w[0].second) |s| s.release();
        var p0: Peer = .{ .w = &w[0], .sizes = &sizes, .sites = &sites };
        var p1: Peer = .{ .w = &w[1], .sizes = &sizes, .sites = &sites };
        const t = try std.Thread.spawn(.{}, Peer.run, .{&p1});
        p0.run();
        t.join();
        try testing.expectEqual(@as(?Error, null), p0.result);
        try testing.expectEqual(@as(?Error, null), p1.result);
        try testing.expectEqual(@as(usize, 0), p0.bad + p1.bad);
        var striped: u64 = 0;
        for (sizes) |n| striped += @intFromBool(n >= test_opt.stripe_min);
        for (w) |k| if (k.second) |s| try testing.expectEqual(striped, s.moved.load(.acquire) + s.taken_back);
    }
}

test "with a second thread an older time does not move a call's last progress back" {
    var call: Wire.Call = .{ .t0 = 1, .last = .init(1) };
    call.movedAt(9);
    call.movedAt(5);
    try testing.expectEqual(@as(u64, 9), call.last.load(.monotonic));
}

test "a second thread that never runs: the caller moves its part too" {
    var dog: util.Watchdog = .{ .name = "second thread never runs" };
    try dog.start();
    defer dog.stop();
    var w = try loopback(testPort(), test_opt);
    defer for (&w) |*k| k.close(std.time.ns_per_s);
    var never: Second = .{ .gpa = testing.allocator, .cpu = -1 };
    w[0].second = &never;
    const sizes = [_]usize{ 1 << 20, 3 << 20, 5 };
    var p0: Peer = .{ .w = &w[0], .sizes = &sizes, .sites = &.{ 1, 2, 3 } };
    var p1: Peer = .{ .w = &w[1], .sizes = &sizes, .sites = &.{ 1, 2, 3 } };
    const t = try std.Thread.spawn(.{}, Peer.run, .{&p1});
    p0.run();
    t.join();
    try testing.expect(p0.result == null and p1.result == null and p0.bad + p1.bad == 0);
    try testing.expectEqual(@as(u64, 2), never.taken_back);
    try testing.expectEqual(@as(u64, 0), never.moved.load(.acquire));
}

test "a limit that has passed is looked at twice: bytes that came meanwhile keep the call alive" {
    var dog: util.Watchdog = .{ .name = "limit looked at twice" };
    try dog.start();
    defer dog.stop();
    var opt = test_opt;
    opt.progress_ns = 100 * std.time.ns_per_ms;
    var w = try loopback(testPort(), opt);
    defer for (&w) |*k| k.close(std.time.ns_per_s);
    var buf: [4][4096]u8 = .{ @splat(1), @splat(2), @splat(0), @splat(0) };
    var io: [2]Wire.Part = undefined; // each rank's first part of a call
    for (&io, 0..) |*p, r| p.* = .{
        .fd = w[r].fds[0],
        .hdr_out = .{ .magic = magic, .version = version, .flags = 0, .epoch = w[r].epoch, .seq = 1, .bytes = 8192, .site = 1, .rank = @intCast(r), .part = 0, .parts = 2 },
        .out = &buf[r],
        .in = &buf[2 + r],
    };
    var hold: Hold = .{ .place = .limit_passed };
    const T = struct {
        fn run(x: *Wire, p: *Wire.Part, h: *Hold, e: *?Error) void {
            Hold.mine = h;
            const t0 = monotonicNs();
            var call: Wire.Call = .{ .t0 = t0, .last = .init(t0) };
            e.* = if (x.runSplit(&call, p)) |_| null else |err| err;
        }
    };
    var e: ?Error = null;
    const hdr = std.mem.asBytes(&io[1].hdr_out);
    try testing.expectEqual(@as(isize, hdr.len), c.send(io[1].fd, hdr.ptr, hdr.len, linux.MSG.NOSIGNAL));
    io[1].sent = hdr.len;
    {
        const t = try std.Thread.spawn(.{}, T.run, .{ &w[0], &io[0], &hold, &e });
        defer t.join();
        defer hold.go.store(true, .release);
        try testing.expect(Hold.await(&hold.reached));
        try testing.expectEqual(Step.moved, sendPart(&io[1]));
    }
    try testing.expect(!hold.timed_out);
    try testing.expectEqual(@as(?Error, null), e);
    try testing.expect(std.mem.eql(u8, &buf[2], &buf[1]));
}

fn heldLoop(s: *Second, h: *Hold) void {
    Hold.mine = h;
    s.loop();
}

/// A second thread that is held at its place `h`, for tests that need it in the middle of a part.
fn heldSecond(h: *Hold) !*Second {
    const s = try testing.allocator.create(Second);
    errdefer testing.allocator.destroy(s);
    s.* = .{ .gpa = testing.allocator, .cpu = -1 };
    (try std.Thread.spawn(.{}, heldLoop, .{ s, h })).detach();
    return s;
}

/// Waits for `v` to become `want`, at most Hold.limit_ns.
fn becomes(v: *std.atomic.Value(u32), want: u32) bool {
    const t0 = monotonicNs();
    while (v.load(.acquire) != want) {
        if (monotonicNs() - t0 > Hold.limit_ns) return false;
        std.atomic.spinLoopHint();
    }
    return true;
}

test "the second thread moves the second cable's half itself, every byte of it" {
    var dog: util.Watchdog = .{ .name = "second thread owns a half" };
    try dog.start();
    defer dog.stop();
    var w = try loopback(testPort(), test_opt);
    defer for (&w) |*k| k.close(std.time.ns_per_s);
    const s = try Second.open(testing.allocator, -1);
    defer std.debug.assert(s.close(Hold.limit_ns));
    w[0].second = s;
    const sizes = [_]usize{(3 << 20) - 5};
    var p0: Peer = .{ .w = &w[0], .sizes = &sizes, .sites = &.{1} };
    var p1: Peer = .{ .w = &w[1], .sizes = &sizes, .sites = &.{1} };
    // the caller has posted the half and moves nothing of its own until the thread has taken it
    var caller: Hold = .{ .place = .half_posted };
    const T = struct {
        fn run(p: *Peer, h: *Hold) void {
            Hold.mine = h;
            p.run();
        }
    };
    {
        const t0 = try std.Thread.spawn(.{}, T.run, .{ &p0, &caller });
        defer t0.join();
        const t1 = try std.Thread.spawn(.{}, Peer.run, .{&p1});
        defer t1.join();
        defer caller.go.store(true, .release);
        try testing.expect(Hold.await(&caller.reached));
        const t = monotonicNs();
        while (s.state.load(.acquire) == Second.posted and monotonicNs() - t < Hold.limit_ns) std.atomic.spinLoopHint();
        try testing.expect(s.state.load(.acquire) != Second.posted);
    }
    try testing.expect(!caller.timed_out);
    try testing.expect(p0.result == null and p1.result == null and p0.bad + p1.bad == 0);
    try testing.expectEqual(@as(u64, 1), s.moved.load(.acquire));
    try testing.expectEqual(@as(u64, 0), s.taken_back);
}

test "its memory outlives a gather that still holds it after the wire and the thread have closed" {
    var dog: util.Watchdog = .{ .name = "second thread outlives" };
    try dog.start();
    defer dog.stop();
    var w = try loopback(testPort(), test_opt);
    defer w[1].close(std.time.ns_per_s);
    const s = try Second.open(testing.allocator, -1);
    w[0].second = s;
    const Gather = struct {
        w: *Wire,
        s: *Second,
        exchanged: std.atomic.Value(bool) = .init(false),
        go: std.atomic.Value(bool) = .init(false),
        ok: bool = false,

        fn run(g: *@This()) void {
            const sizes = [_]usize{1 << 20};
            var p: Peer = .{ .w = g.w, .sizes = &sizes, .sites = &.{1} };
            g.s.hold();
            defer g.s.release();
            p.run();
            g.exchanged.store(true, .release);
            g.ok = Hold.await(&g.go) and p.result == null and p.bad == 0;
        }
    };
    var g: Gather = .{ .w = &w[0], .s = s };
    var p1: Peer = .{ .w = &w[1], .sizes = &.{1 << 20}, .sites = &.{1} };
    {
        const t = try std.Thread.spawn(.{}, Gather.run, .{&g});
        defer t.join();
        const t1 = try std.Thread.spawn(.{}, Peer.run, .{&p1});
        defer t1.join();
        defer g.go.store(true, .release);
        try testing.expect(Hold.await(&g.exchanged));
        w[0].close(std.time.ns_per_s);
        try testing.expect(s.close(Hold.limit_ns)); // the owner and the thread are gone, the gather is not
        try testing.expectEqual(@as(u32, 1), s.users.load(.acquire));
    }
    try testing.expect(g.ok); // (that its release then freed it: the testing allocator would report a leak)
}

test "closing a second thread that is stuck in a part ends in time, and says the wire must stay" {
    var dog: util.Watchdog = .{ .name = "second thread stuck" };
    try dog.start();
    defer dog.stop();
    var w = try loopback(testPort(), test_opt);
    defer for (&w) |*k| k.close(std.time.ns_per_s);
    var stuck: Hold = .{ .place = .second_took };
    const s = try heldSecond(&stuck);
    s.hold();
    defer s.release();
    w[0].second = s;
    var p0: Peer = .{ .w = &w[0], .sizes = &.{1 << 20}, .sites = &.{1} };
    {
        const t = try std.Thread.spawn(.{}, Peer.run, .{&p0});
        defer t.join();
        defer stuck.go.store(true, .release);
        try testing.expect(Hold.await(&stuck.reached));
        w[0].abort();
        try testing.expect(!s.close(20 * std.time.ns_per_ms));
    }
    try testing.expectEqual(@as(?Error, error.Aborted), p0.result);
    try testing.expect(becomes(&s.users, 1) and !stuck.timed_out);
}

test "a core that does not exist is reported as not taken" {
    const s = try Second.open(testing.allocator, 100_000);
    defer std.debug.assert(s.close(Hold.limit_ns));
    try testing.expectEqual(@as(i32, Second.no_core), s.pinned(Hold.limit_ns));
}

const Fault = enum { silent, one_cable, lost_cable, other_site, abort };

/// One striped call of rank 0 with a second thread, against a peer that `fault`s: its error, and how long it took.
fn withFault(fault: Fault) !struct { e: ?Error, peer: ?Error, ms: u64, after: ?Error } {
    const n = 2 << 20;
    const a = testing.allocator;
    const bufs = try a.alloc(u8, 4 * n);
    defer a.free(bufs);
    @memset(bufs, 3);
    var opt = test_opt;
    opt.arrival_ns = 5 * std.time.ns_per_s;
    if (fault == .silent) opt.arrival_ns = 400 * std.time.ns_per_ms;
    var w = try loopback(testPort(), opt);
    defer for (&w) |*k| k.close(std.time.ns_per_s);
    const s = try Second.open(testing.allocator, -1);
    defer std.debug.assert(s.close(Hold.limit_ns));
    s.hold();
    defer s.release();
    w[0].second = s;
    const Other = struct {
        fn run(x: *[2]Wire, second: *Second, f: Fault, out: []const u8, in: []u8, e: *?Error) void {
            switch (f) {
                .silent => {},
                .abort => {
                    // (once the call is under way; the peer sends nothing, so it cannot end before)
                    const t = monotonicNs();
                    while (second.state.load(.acquire) == Second.free and monotonicNs() - t < Hold.limit_ns) std.atomic.spinLoopHint();
                    x[0].abort();
                },
                .lost_cable => _ = c.shutdown(x[1].fds[1], linux.SHUT.RDWR),
                // the first cable's part whole, the second's never
                .one_cable => {
                    const h: Header = .{ .magic = magic, .version = version, .flags = 0, .epoch = test_epoch, .seq = 1, .bytes = out.len, .site = 1, .rank = 1, .part = 0, .parts = 2 };
                    sendAll(x[1].fds[0], std.mem.asBytes(&h)) catch {};
                    var sent: usize = 0;
                    var got: usize = 0;
                    const t0 = monotonicNs();
                    while ((sent < out.len / 2 or got < out.len / 2 + @sizeOf(Header)) and monotonicNs() - t0 < 2 * std.time.ns_per_s) {
                        const r = c.send(x[1].fds[0], out.ptr + sent, out.len / 2 - sent, linux.MSG.DONTWAIT | linux.MSG.NOSIGNAL);
                        if (r > 0) sent += @intCast(r);
                        const q = c.recv(x[1].fds[0], in.ptr, in.len, linux.MSG.DONTWAIT);
                        if (q > 0) got += @intCast(q);
                    }
                },
                .other_site => x[1].exchange(2, out, in) catch |err| {
                    e.* = err;
                },
            }
        }
    };
    var peer: ?Error = null;
    const t = try std.Thread.spawn(.{}, Other.run, .{ &w, s, fault, @as([]const u8, bufs[2 * n .. 3 * n]), bufs[3 * n ..], &peer });
    const t0 = monotonicNs();
    const e: ?Error = if (w[0].exchange(1, bufs[0..n], bufs[n .. 2 * n])) |_| null else |x| x;
    const ms = (monotonicNs() - t0) / std.time.ns_per_ms;
    t.join();
    try testing.expectEqual(Second.free, s.state.load(.acquire)); // its part is back
    return .{ .e = e, .peer = peer, .ms = ms, .after = if (w[0].exchange(1, bufs[0..n], bufs[n .. 2 * n])) |_| null else |x| x };
}

test "a striped call on two threads fails as one does: silent peer, one dead cable, another site, abort" {
    var dog: util.Watchdog = .{ .name = "second thread faults" };
    try dog.start();
    defer dog.stop();
    const silent = try withFault(.silent);
    try testing.expectEqual(@as(?Error, error.Timeout), silent.e);
    try testing.expect(silent.ms >= 350 and silent.ms < 3000);
    // one cable's part arrived: the other's has the progress deadline, not the arrival's 5 s
    const one = try withFault(.one_cable);
    try testing.expectEqual(@as(?Error, error.Timeout), one.e);
    try testing.expect(one.ms >= 250 and one.ms < 3000);
    const lost = try withFault(.lost_cable);
    try testing.expectEqual(@as(?Error, error.PeerLost), lost.e);
    try testing.expect(lost.ms < 3000);
    const site = try withFault(.other_site);
    try testing.expect(site.e != null and site.peer != null);
    try testing.expect(site.e.? == error.Mismatch or site.peer.? == error.Mismatch);
    const gone = try withFault(.abort);
    try testing.expectEqual(@as(?Error, error.Aborted), gone.e);
    try testing.expect(gone.ms < 3000);
    // and it sticks
    for ([_]?Error{ silent.after, one.after, lost.after, site.after, gone.after }) |x| try testing.expect(x != null);
}

test "an aborted call returns only once the second thread has let go of its part" {
    var dog: util.Watchdog = .{ .name = "second thread aborted call" };
    try dog.start();
    defer dog.stop();
    var w = try loopback(testPort(), test_opt);
    defer for (&w) |*k| k.close(std.time.ns_per_s);
    var hold: Hold = .{ .place = .second_took };
    const T = struct {
        fn call(x: *Wire, buf: []u8, returned: *std.atomic.Value(bool), e: *?Error) void {
            e.* = if (x.exchange(1, buf[0 .. buf.len / 2], buf[buf.len / 2 ..])) |_| null else |err| err;
            returned.store(true, .release);
        }
    };
    const s = try heldSecond(&hold);
    defer std.debug.assert(s.close(Hold.limit_ns));
    s.hold();
    defer s.release();
    w[0].second = s;
    const buf = try testing.allocator.alloc(u8, 4 << 20);
    defer testing.allocator.free(buf);
    @memset(buf, 1);
    var returned: std.atomic.Value(bool) = .init(false);
    var e: ?Error = null;
    const t = try std.Thread.spawn(.{}, T.call, .{ &w[0], buf, &returned, &e });
    {
        defer t.join();
        defer hold.go.store(true, .release);
        try testing.expect(Hold.await(&hold.reached));
        w[0].abort(); // the caller's own part ends at once
        var d: c.timespec = .{ .sec = 0, .nsec = 50 * std.time.ns_per_ms };
        _ = c.nanosleep(&d, null);
        try testing.expect(!returned.load(.acquire));
    }
    try testing.expect(!hold.timed_out);
    try testing.expectEqual(@as(?Error, error.Aborted), e);
}

test "a peer that comes late on the second cable first: the first cable's thread does not call it a stall" {
    var dog: util.Watchdog = .{ .name = "late on the second cable" };
    try dog.start();
    defer dog.stop();
    var opt = test_opt;
    opt.progress_ns = 300 * std.time.ns_per_ms;
    opt.arrival_ns = 5 * std.time.ns_per_s;
    var w = try loopback(testPort(), opt);
    defer for (&w) |*k| k.close(std.time.ns_per_s);
    var hold: Hold = .{ .place = .peer_arrived };
    const T = struct {
        fn call(x: *Wire, out: []const u8, in: []u8, e: *?Error) void {
            e.* = if (x.exchange(1, out, in)) |_| null else |err| err;
        }
    };
    const s = try heldSecond(&hold);
    defer std.debug.assert(s.close(Hold.limit_ns));
    s.hold();
    defer s.release();
    w[0].second = s;
    const n = opt.stripe_min;
    const buf = try testing.allocator.alloc(u8, 4 * n);
    defer testing.allocator.free(buf);
    @memset(buf[0..n], 1);
    @memset(buf[n .. 2 * n], 2);
    var io: [2]Wire.Part = undefined; // the peer's call, a cable at a time
    for (&io, 0..) |*p, i| p.* = .{
        .fd = w[1].fds[i],
        .hdr_out = .{ .magic = magic, .version = version, .flags = 0, .epoch = w[1].epoch, .seq = 1, .bytes = n, .site = 1, .rank = 1, .part = @intCast(i), .parts = 2 },
        .out = buf[n + i * n / 2 ..][0 .. n / 2],
        .in = buf[3 * n + i * n / 2 ..][0 .. n / 2],
    };
    w[1].seq = 1;
    var e: ?Error = null;
    const t = try std.Thread.spawn(.{}, T.call, .{ &w[0], buf[0..n], buf[2 * n .. 3 * n], &e });
    var peer: ?Error = null;
    {
        defer t.join();
        defer hold.go.store(true, .release);
        var d: c.timespec = .{ .sec = 0, .nsec = 600 * std.time.ns_per_ms }; // past progress_ns, within arrival_ns
        _ = c.nanosleep(&d, null);
        const t0 = monotonicNs();
        while (io[1].sent < io[1].total() and monotonicNs() - t0 < Hold.limit_ns) if (sendPart(&io[1]) != .moved) std.atomic.spinLoopHint();
        try testing.expectEqual(io[1].total(), io[1].sent);
        try testing.expect(Hold.await(&hold.reached));
        d.nsec = 50 * std.time.ns_per_ms; // the first cable's thread looks at the clocks meanwhile
        _ = c.nanosleep(&d, null);
        hold.go.store(true, .release);
        peer = if (w[1].run(&io)) |_| null else |err| err;
    }
    try testing.expect(!hold.timed_out);
    try testing.expectEqual(@as(?Error, null), e);
    try testing.expectEqual(@as(?Error, null), peer);
    try testing.expect(std.mem.eql(u8, buf[2 * n .. 3 * n], buf[n .. 2 * n]) and std.mem.eql(u8, buf[3 * n ..], buf[0..n]));
}
