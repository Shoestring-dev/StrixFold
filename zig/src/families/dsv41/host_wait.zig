//! How the engine's host threads wait in a prompt pass, and why it differs from a decode round.
//!
//! A decode round is ~15 ms and its four gathers and the calls around them sit on the round's critical path, so the
//! threads that serve them spin (see tcp_wire.zig's header: busy-polling a USB4 receive beats the interrupt path by
//! ~128 us a direction). A prompt pass is ~21 s at 36K rows and measured ~90% GPU-busy with the collectives 8-11% of
//! it: the waiting done in it is overhead, not a critical path. With both boxes at the APU's package power limit for
//! the whole prefill (~144 W socket, GPU only ~47 W at 2,630 of 2,900 MHz, the CPU's three cores at 96-100% at 5 GHz),
//! those spins take the power the prefill's GPU clock needs; the SMU clocking those cores down in the last seconds of a
//! prefill (2.3-3.4 GHz, CPU 6-10 W) lifted the GPU to ~55 W and 2,700-2,750 MHz on its own.
//!
//! So a prompt-phase wait spins briefly (Settings.spin_ns, 20 us) and then parks, woken by the side that advances what
//! it waits on (Gate). The cost is the wake, measured by the tests below on the boxes: a parked waiter's hand-off wakes
//! it in 4-23 us (p50 4-15 us over 32 wakes, a build box, not the idle pair), well inside the 20-50 us a prompt-phase
//! gather may lose; a 20 us nanosleep overshoots by ~51 us, so a GPU event's poll period is really ~70 us (an event
//! the pipelined copies have not reached yet is then seen up to that late; one they finished before the exchange that
//! hides it costs nothing). A 36K prefill has ~800 gathers. The old spinning stays selectable with
//! TF_COLL_PROMPT_WAIT=spin, and every decode-phase wait keeps it (callers decide by coll.Site: coll.promptPhase).
//!
//! This file is host scheduling only: it moves no byte, changes no order, and no arithmetic depends on it.
const std = @import("std");

/// TF_COLL_PROMPT_WAIT: block (default) parks a prompt-phase waiter after its brief spin; spin keeps the old spinning.
pub const Mode = enum { block, spin };

pub const Settings = struct {
    mode: Mode = .block,
    /// How long a waiter spins before it parks: a hand-off that lands inside it costs no wake (the test below measures
    /// a parked waiter's wake instead: 4-23 us).
    spin_ns: u64 = 20 * std.time.ns_per_us,
    /// A GPU event's poll: after the brief spin, one sleep of this long per check. A 20 us nanosleep really sleeps
    /// ~70 us on these boxes (the timer's wake latency, measured by the last test), so a shorter step gains nothing.
    poll_ns: u64 = 20 * std.time.ns_per_us,
};

/// The mode an environment value names (null: the default, block); BadSetting for anything else.
pub fn parseMode(text: ?[]const u8) error{BadSetting}!Mode {
    const s = text orelse return .block;
    if (std.mem.eql(u8, s, "block")) return .block;
    if (std.mem.eql(u8, s, "spin")) return .spin;
    return error.BadSetting;
}

/// The settings from the environment (TF_COLL_PROMPT_WAIT); one error line and BadSetting when it names no mode.
pub fn settingsFromEnv() error{BadSetting}!Settings {
    var s: Settings = .{};
    if (std.c.getenv("TF_COLL_PROMPT_WAIT")) |v| {
        s.mode = parseMode(std.mem.span(v)) catch {
            std.log.err("collectives: TF_COLL_PROMPT_WAIT={s}: block or spin (unset: block)", .{std.mem.span(v)});
            return error.BadSetting;
        };
    }
    return s;
}

/// A generation count with a place to park on it: the side that advances what the waiters look at bumps it and wakes
/// them (wake), and a waiter that finds nothing to do spins `spin_ns` and then blocks until a bump (wait).
///
/// The protocol has no lost wakeups: every change a waiter looks for comes before a wake() (the mutex orders the two),
/// the waiter reads the count before it looks, and a bump between its look and its park is either visible in the count
/// (so it does not park) or its broadcast comes after the waiter is in the wait. A parker is woken by abort, failure
/// and stop as well, since those call wake too.
pub const Gate = struct {
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    seq: std.atomic.Value(u32) = .init(0),

    /// Bumps the count and wakes every waiter (and any thread about to park). The caller changes what the waiters look
    /// at first. Idempotent and cheap when nobody waits: the broadcast is then one futex wake.
    pub fn wake(g: *Gate, io: std.Io) void {
        g.mutex.lockUncancelable(io);
        defer g.mutex.unlock(io);
        _ = g.seq.fetchAdd(1, .release);
        g.cond.broadcast(io);
    }

    /// Waits for `seq` to leave `seen`: a spin of at most `spin_ns` (0: none), then a park until a wake. Returns the
    /// count it saw; the caller re-checks its own words (and must park again if they still say wait).
    pub fn wait(g: *Gate, io: std.Io, seen: u32, spin_ns: u64) u32 {
        if (spin_ns > 0) {
            const t0 = monotonicNs();
            var polls: u32 = 0;
            while (true) {
                const now = g.seq.load(.acquire);
                if (now != seen) return now;
                polls +%= 1;
                if (polls % 64 == 0 and monotonicNs() -% t0 >= spin_ns) break;
                std.atomic.spinLoopHint();
            }
        }
        g.mutex.lockUncancelable(io);
        defer g.mutex.unlock(io);
        while (true) {
            const now = g.seq.load(.acquire);
            if (now != seen) return now;
            g.cond.waitUncancelable(io, &g.mutex);
        }
    }
};

/// CLOCK_MONOTONIC in nanoseconds (tcp_wire's, without the import cycle).
pub fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// Sleeps `ns` (a GPU event poll's step).
pub fn sleepNs(ns: u64) void {
    var ts: std.c.timespec = .{ .sec = @intCast(ns / std.time.ns_per_s), .nsec = @intCast(ns % std.time.ns_per_s) };
    _ = std.c.nanosleep(&ts, null);
}

/// Names the calling thread: /proc/<pid>/task/<tid>/comm and top's thread list. PR_SET_NAME is what pthread_setname_np
/// does on Linux, and it names only the calling thread (15 bytes).
pub fn nameThread(name: []const u8) void {
    const PR_SET_NAME = 15;
    var buf: [16]u8 = @splat(0);
    const n = @min(name.len, buf.len - 1);
    @memcpy(buf[0..n], name[0..n]);
    _ = std.os.linux.syscall5(.prctl, PR_SET_NAME, @intFromPtr(&buf), 0, 0, 0);
}

// ---------------------------------------------------------------------------------------------------------------- tests

const testing = std.testing;
const builtin = @import("builtin");

test "TF_COLL_PROMPT_WAIT names block (the default) or spin" {
    try testing.expectEqual(Mode.block, try parseMode(null));
    try testing.expectEqual(Mode.block, try parseMode("block"));
    try testing.expectEqual(Mode.spin, try parseMode("spin"));
    for ([_][]const u8{ "", "0", "Block", "sleep", "spin ", "blocked" }) |bad|
        try testing.expectError(error.BadSetting, parseMode(bad));
    const d: Settings = .{};
    try testing.expectEqual(Mode.block, d.mode);
    try testing.expect(d.spin_ns > 0 and d.poll_ns > 0);
}

/// p50/p99/max of `samples` (sorted in place).
fn summary(samples: []u64) [3]u64 {
    std.mem.sort(u64, samples, {}, std.sort.asc(u64));
    if (samples.len == 0) return .{ 0, 0, 0 };
    return .{ samples[samples.len / 2], samples[@min(samples.len - 1, samples.len * 99 / 100)], samples[samples.len - 1] };
}

test "a parked waiter wakes on the hand-off within tens of microseconds" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const W = struct {
        g: *Gate,
        stop: std.atomic.Value(bool) = .init(false),
        ready: std.atomic.Value(bool) = .init(false),
        woke_at: std.atomic.Value(u64) = .init(0),

        fn run(w: *@This()) void {
            var seen = w.g.seq.load(.acquire);
            w.ready.store(true, .release);
            while (!w.stop.load(.acquire)) {
                seen = w.g.wait(std.testing.io, seen, 20 * std.time.ns_per_us);
                w.woke_at.store(monotonicNs(), .release);
            }
        }
    };
    var g: Gate = .{};
    var w: W = .{ .g = &g };
    const th = try std.Thread.spawn(.{}, W.run, .{&w});
    defer {
        w.stop.store(true, .release);
        g.wake(std.testing.io);
        th.join();
    }
    while (!w.ready.load(.acquire)) std.atomic.spinLoopHint();
    sleepNs(2 * std.time.ns_per_ms); // past its 20 us spin: parked

    var lat: [32]u64 = undefined;
    for (&lat) |*x| {
        w.woke_at.store(0, .release);
        const t0 = monotonicNs();
        g.wake(std.testing.io);
        while (w.woke_at.load(.acquire) == 0) std.atomic.spinLoopHint();
        x.* = monotonicNs() - t0;
        sleepNs(1 * std.time.ns_per_ms); // let it park again
    }
    const s = summary(&lat);
    std.debug.print("collectives: a parked waiter's hand-off wake: p50 {d} us, p99 {d} us, max {d} us\n", .{ s[0] / 1000, s[1] / 1000, s[2] / 1000 });
    try testing.expect(s[0] < 500 * std.time.ns_per_us);
    try testing.expect(s[2] < 10 * std.time.ns_per_ms);
}

test "no lost wakeups: a hand-off landing between the waiter's check and its park is not missed" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const total: u64 = 50_000;
    const Box = struct {
        g: Gate = .{},
        produced: std.atomic.Value(u64) = .init(0),
        taken: std.atomic.Value(u64) = .init(0),
        done: std.atomic.Value(bool) = .init(false),

        fn produce(b: *@This()) void {
            for (0..total) |_| {
                _ = b.produced.fetchAdd(1, .release);
                b.g.wake(std.testing.io);
            }
        }
        /// Parks at once (spin_ns 0) every time it finds nothing: the check-then-park window opens on every hand-off.
        fn consume(b: *@This()) void {
            var seen = b.g.seq.load(.acquire);
            while (true) {
                const p = b.produced.load(.acquire);
                if (b.taken.load(.acquire) == p) {
                    if (p == total) break;
                    seen = b.g.wait(std.testing.io, seen, 0);
                    continue;
                }
                b.taken.store(p, .release);
            }
            b.done.store(true, .release);
        }
    };
    var b: Box = .{};
    const producer = try std.Thread.spawn(.{}, Box.produce, .{&b});
    const consumer = try std.Thread.spawn(.{}, Box.consume, .{&b});
    producer.join();
    // a lost wakeup would leave the consumer parked: wait for it, and if it never finishes, wake it to end the test
    var spins: u32 = 0;
    while (!b.done.load(.acquire) and spins < 10_000) : (spins += 1) sleepNs(1 * std.time.ns_per_ms);
    const stalled = !b.done.load(.acquire);
    if (stalled) {
        for (0..32) |_| {
            b.g.wake(std.testing.io);
            sleepNs(1 * std.time.ns_per_ms);
        }
    }
    consumer.join();
    try testing.expect(!stalled);
    try testing.expectEqual(total, b.taken.load(.acquire));
}

test "a stop wakes a parked waiter at once and it joins" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    var g: Gate = .{};
    const W = struct {
        g: *Gate,
        stop: std.atomic.Value(bool) = .init(false),
        ready: std.atomic.Value(bool) = .init(false),
        exited: std.atomic.Value(bool) = .init(false),
        fn run(w: *@This()) void {
            var seen = w.g.seq.load(.acquire);
            w.ready.store(true, .release);
            while (!w.stop.load(.acquire)) seen = w.g.wait(std.testing.io, seen, 20 * std.time.ns_per_us);
            w.exited.store(true, .release);
        }
    };
    var w: W = .{ .g = &g };
    const th = try std.Thread.spawn(.{}, W.run, .{&w});
    while (!w.ready.load(.acquire)) std.atomic.spinLoopHint();
    sleepNs(1 * std.time.ns_per_ms);
    const t0 = monotonicNs();
    w.stop.store(true, .release);
    g.wake(std.testing.io);
    th.join();
    const took = monotonicNs() - t0;
    try testing.expect(w.exited.load(.acquire));
    try testing.expect(took < 5 * std.time.ns_per_ms);
}

test "the GPU event poll's sleep step measures its own wake latency" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const step: u64 = 20 * std.time.ns_per_us;
    var lat: [64]u64 = undefined;
    for (&lat) |*x| {
        const t0 = monotonicNs();
        sleepNs(step);
        x.* = monotonicNs() - t0 -| step;
    }
    const s = summary(&lat);
    std.debug.print("collectives: a {d} us poll sleep overshoots by p50 {d} us, p99 {d} us, max {d} us\n", .{ step / 1000, s[0] / 1000, s[1] / 1000, s[2] / 1000 });
    try testing.expect(s[0] < 500 * std.time.ns_per_us);
    try testing.expect(s[2] < 10 * std.time.ns_per_ms);
}
