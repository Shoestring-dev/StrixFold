//! The limit on calls into the card's driver: one that never comes back ends the process, for nothing can cancel it.
const std = @import("std");
const slab = @import("slab.zig");
const coll = @import("../coll.zig");
const pair_exit = @import("../pair_exit.zig");
const Io = std.Io;

/// Watches the engine's thread, which alone arms it, a call at a time. What a lost call may still write is never freed.
pub const Watch = struct {
    limit_ns: u64 = 0,
    /// Odd while a call is watched. Every arm and disarm adds one, so a value names one call; `lost`: that one is.
    turn: std.atomic.Value(u64) = .init(0),
    /// The call's limit, written before `turn` says so.
    call_ns: std.atomic.Value(u64) = .init(0),
    /// The call's name, written before `turn` says so too, read once it is lost.
    what: []const u8 = "",
    part: []const u8 = "",
    mem: slab.Slab = undefined,
    /// Arms the engine's thread is inside of: the outermost one counts (the start's, around its checks).
    depth: u32 = 0,
    io: Io = undefined,
    ending: Io.Event = .unset,
    thread: ?std.Thread = null,

    const lost = std.math.maxInt(u64);
    const looks = 8;

    /// wait_ns: the slab's. A lost call ends the rank at 2.25 of it, later without a free core or with a full log pipe.
    pub fn start(w: *Watch, io: Io, wait_ns: u64) !void {
        w.io = io;
        w.limit_ns = 2 * wait_ns;
        w.thread = try std.Thread.spawn(.{}, run, .{w});
    }

    pub fn stop(w: *Watch) void {
        w.ending.set(w.io);
        if (w.thread) |t| t.join();
        w.thread = null;
    }

    /// mem: whose waiters hear of it. part: which of the calls that `next` tells apart, or empty.
    pub fn arm(w: *Watch, mem: slab.Slab, what: []const u8, part: []const u8) void {
        w.armFor(w.limit_ns, mem, what, part);
    }

    pub fn armFor(w: *Watch, limit_ns: u64, mem: slab.Slab, what: []const u8, part: []const u8) void {
        w.depth += 1;
        if (w.depth > 1) return;
        w.mem = mem;
        w.what = what;
        w.begin(limit_ns, part);
    }

    /// The call before came back; the next one has the whole limit again.
    pub fn next(w: *Watch, part: []const u8) void {
        if (w.depth != 1) return;
        w.end();
        w.begin(w.call_ns.raw, part);
    }

    /// Returns only if the call is not lost: once it is, `mem` must stay until the process has ended.
    pub fn disarm(w: *Watch) void {
        w.depth -= 1;
        if (w.depth == 0) w.end();
    }

    fn begin(w: *Watch, limit_ns: u64, part: []const u8) void {
        w.part = part;
        w.call_ns.store(limit_ns, .monotonic);
        _ = w.turn.fetchAdd(1, .release);
    }

    fn end(w: *Watch) void {
        const t = w.turn.load(.monotonic);
        if (t != lost and w.turn.cmpxchgStrong(t, t + 1, .acq_rel, .monotonic) == null) return;
        while (true) _ = std.c.nanosleep(&.{ .sec = 60, .nsec = 0 }, null);
    }

    fn run(w: *Watch) void {
        const step = w.limit_ns / looks;
        var call: Call = .{};
        while (true) {
            if (w.ending.waitTimeout(w.io, .{ .duration = .{ .raw = .fromNanoseconds(step), .clock = .awake } })) |_| return else |_| {}
            const t = w.turn.load(.acquire);
            // (another call's limit, read beside its start, does no harm: claim refuses t then)
            if (!call.late(t, coll.Timer.nowNs(), w.call_ns.load(.monotonic), step)) continue;
            if (w.claim(t)) w.exit();
        }
    }

    /// Whether call `t` is still in hand; then it is lost, and its disarm does not return.
    fn claim(w: *Watch, t: u64) bool {
        return w.turn.cmpxchgStrong(t, lost, .acq_rel, .monotonic) == null;
    }

    fn exit(w: *Watch) noreturn {
        w.mem.fail(.host, .{ .why = .timeout });
        pair_exit.backstop();
        const sep: []const u8 = if (w.part.len > 0) ", " else "";
        std.log.err("dsv41: rank 0: NVIDIA's driver did not come back from {s}{s}{s} within {d} ms: the call cannot be cancelled, the rank ends", .{ w.what, sep, w.part, w.call_ns.raw / std.time.ns_per_ms });
        pair_exit.now();
    }
};

/// The call seen last. Late takes the time and the looks, none of them long after the one before (a halted process).
const Call = struct {
    turn: u64 = 0,
    seen: u32 = 0,
    since: u64 = 0,
    looked: u64 = 0,

    fn late(c: *Call, turn: u64, now: u64, limit_ns: u64, step_ns: u64) bool {
        const gap = now -| c.looked;
        c.looked = now;
        if (turn % 2 == 0 or turn != c.turn or gap > 2 * step_ns) {
            c.turn = turn;
            c.seen = 0;
            c.since = now;
            return false;
        }
        c.seen += 1;
        return c.seen >= Watch.looks and now -| c.since >= limit_ns;
    }
};

test "a call is late after the limit and as many looks, both; a new call begins again" {
    const t = std.testing;
    var c: Call = .{};
    for (0..100) |k| try t.expect(!c.late(6, k * 10, 80, 10)); // none in hand
    for (0..8) |k| try t.expect(!c.late(7, 1000 + 10 * k, 80, 10));
    try t.expect(c.late(7, 1080, 80, 10));
    try t.expect(!c.late(9, 1090, 80, 10)); // the next call, armed between two looks
    for (0..50) |_| try t.expect(!c.late(9, 1100, 80, 10)); // wake-ups before their time
    for (0..6) |k| try t.expect(!c.late(9, 1110 + 10 * k, 80, 10));
    try t.expect(c.late(9, 1170, 80, 10));
    // a longer limit takes more looks
    for (0..30) |k| try t.expect(!c.late(11, 2000 + 10 * k, 300, 10));
    try t.expect(c.late(11, 2300, 300, 10));
}

test "after a pause of the process a call has the whole limit again to say that it came back" {
    const t = std.testing;
    var c: Call = .{};
    for (0..8) |k| try t.expect(!c.late(7, 1000 + 10 * k, 80, 10)); // the first sight and seven looks
    try t.expect(!c.late(7, 5000, 80, 10)); // the pause; the call has come back, not disarmed yet
    for (1..8) |k| try t.expect(!c.late(7, 5000 + 10 * k, 80, 10));
    var same = c;
    try t.expect(!c.late(8, 5080, 80, 10)); // disarmed
    try t.expect(same.late(7, 5080, 80, 10)); // or lost after all
}

test "a call that came back, or the next one, is not taken for the one that was late" {
    const t = std.testing;
    var w: Watch = .{ .limit_ns = 80 };
    w.arm(undefined, "a", "1");
    const late = w.turn.load(.acquire);
    w.next("2");
    try t.expect(!w.claim(late) and w.turn.load(.acquire) == late + 2 and w.part[0] == '2');
    w.disarm();
    try t.expect(!w.claim(late + 2));
    // a call inside another one's arm: the outer one's name and limit
    w.armFor(500, undefined, "b", "");
    w.arm(undefined, "c", "3");
    w.next("4");
    w.disarm();
    try t.expect(w.turn.load(.acquire) == late + 4 and w.call_ns.raw == 500 and w.what[0] == 'b' and w.part.len == 0);
    try t.expect(w.claim(late + 4));
}
