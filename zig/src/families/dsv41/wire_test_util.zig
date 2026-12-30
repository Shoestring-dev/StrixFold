//! Tests only: what the tests of two ranks over loopback share.
const std = @import("std");
const c = std.c;

/// This process's own loopback address, so test programs that run at once never want the same port.
pub fn address() [4]u8 {
    const pid: u32 = @intCast(std.os.linux.getpid());
    return .{ 127, @intCast(64 + (pid >> 16) % 64), @truncate(pid >> 8), @truncate(pid) };
}

/// Ends the whole test program if a test hangs, whatever it hangs in: the failure is then a named abort, not a wait.
pub const Watchdog = struct {
    name: []const u8,
    over: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,

    const limit_s = 60;

    pub fn start(w: *Watchdog) !void {
        w.thread = try std.Thread.spawn(.{}, watch, .{w});
    }

    pub fn stop(w: *Watchdog) void {
        w.over.store(true, .release);
        if (w.thread) |t| t.join();
    }

    fn watch(w: *Watchdog) void {
        for (0..limit_s * 100) |_| {
            if (w.over.load(.acquire)) return;
            const d: c.timespec = .{ .sec = 0, .nsec = 10 * std.time.ns_per_ms };
            _ = c.nanosleep(&d, null);
        }
        std.debug.print("test watchdog: '{s}' did not end within {d} s\n", .{ w.name, limit_s });
        c.abort();
    }
};
