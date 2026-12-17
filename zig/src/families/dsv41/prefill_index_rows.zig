//! Experimental TP2 query-row partitioning. Each row keeps the original score/top-k arithmetic.
const std = @import("std");

pub const default_min_keys: usize = 8192;
pub const min_keys = default_min_keys;
pub const min_rows = 256;

pub fn parseMinKeys(value: ?[]const u8) error{BadSetting}!usize {
    const v = value orelse return default_min_keys;
    if (v.len == 0) return default_min_keys;
    const n = std.fmt.parseInt(usize, v, 10) catch return error.BadSetting;
    if (n < 512) return error.BadSetting;
    return n;
}

pub const Mode = enum {
    off,
    split,
    check,

    pub fn parse(value: ?[]const u8) error{BadSetting}!Mode {
        const v = value orelse return .off;
        if (v.len == 0 or std.mem.eql(u8, v, "0")) return .off;
        if (std.mem.eql(u8, v, "1")) return .split;
        if (std.mem.eql(u8, v, "check")) return .check;
        return error.BadSetting;
    }

    pub fn suffix(mode: Mode) []const u8 {
        return switch (mode) {
            .off => "",
            .split => " prefill_index_rows=1",
            .check => " prefill_index_rows=check",
        };
    }
};

pub const Plan = struct {
    first: usize,
    end: usize,
    wire_rows: usize,
    recv_rows: usize,

    pub fn init(rows: usize, capacity: usize, rank: usize) error{BadIndexRows}!Plan {
        if (rows == 0 or rank >= 2 or rows > capacity) return error.BadIndexRows;
        const half = rows / 2 + rows % 2;
        const recv_rows = std.math.mul(usize, half, 2) catch return error.BadIndexRows;
        if (recv_rows > capacity) return error.BadIndexRows;
        const first = rank * half;
        return .{ .first = first, .end = @min(rows, first + half), .wire_rows = half, .recv_rows = recv_rows };
    }
};

/// Begin async index exchange on slot 1 so wire transfer hides behind wkv+wq_b+rope before sparseAttn.
pub fn beginAsync(comm: anytype, previous: anytype, site: anytype, send: u64, recv: u64, count: usize, stream: anytype) @TypeOf(comm.gatherBegin(site, send, recv, count, .i64, stream)) {
    if (previous) |p| if (p.*) |old| {
        if (!comm.canQueue(old, site.phase, send, recv, count, .i64, stream)) {
            try comm.gatherEnd(old, stream);
            p.* = null;
        }
    };
    return try comm.gatherBegin(site, send, recv, count, .i64, stream);
}

pub fn endAsync(comm: anytype, pending: anytype, stream: anytype) !void {
    errdefer comm.abort(.device_fault);
    try comm.gatherEnd(pending, stream);
}

/// Finish the preceding ZIP gather before acquiring an index ticket. At most two tickets exist;
/// the attention producer ticket is acquired only after this exchange has finished.
pub fn exchange(comm: anytype, previous: anytype, site: anytype, send: u64, recv: u64, count: usize, stream: anytype) !void {
    if (previous) |p| if (p.*) |old| {
        try comm.gatherEnd(old, stream);
        p.* = null;
    };
    const pending = try comm.gatherBegin(site, send, recv, count, .i64, stream);
    errdefer comm.abort(.device_fault);
    try comm.gatherEnd(pending, stream);
}

test "index row mode is opt-in and has distinct cache/handshake identities" {
    try std.testing.expectEqual(Mode.off, try Mode.parse(null));
    try std.testing.expectEqual(Mode.off, try Mode.parse(""));
    try std.testing.expectEqual(Mode.off, try Mode.parse("0"));
    try std.testing.expectEqual(Mode.split, try Mode.parse("1"));
    try std.testing.expectEqual(Mode.check, try Mode.parse("check"));
    for ([_][]const u8{ "on", "2", "Check", "1 " }) |s| try std.testing.expectError(error.BadSetting, Mode.parse(s));
    try std.testing.expectEqualStrings("", Mode.off.suffix());
    try std.testing.expect(!std.mem.eql(u8, Mode.split.suffix(), Mode.check.suffix()));
}

test "uneven row ownership reconstructs original causal selections with padding only after the last row" {
    // Each global row has a different causal bound. A misplaced rank-1 offset corrupts its selections.
    for ([_]usize{ 1, 2, 3, 16, 255, 256, 257, 1023, 1024, 2047, 2048 }) |rows| {
        const capacity = rows + rows % 2;
        const a = try Plan.init(rows, capacity, 0);
        const b = try Plan.init(rows, capacity, 1);
        try std.testing.expectEqual(a.end, b.first);
        try std.testing.expectEqual(rows, b.end);
        var reconstructed: [2048][4]i64 = @splat(@splat(-1));
        for ([_]Plan{ a, b }) |plan| {
            for (plan.first..plan.end) |row| {
                for (0..4) |k| reconstructed[row][k] = if (row >= k) @intCast(row - k) else -1;
            }
        }
        for (reconstructed[0..rows], 0..) |got, row| {
            for (got, 0..) |idx, k| try std.testing.expectEqual(if (row >= k) @as(i64, @intCast(row - k)) else -1, idx);
        }
    }
    try std.testing.expectError(error.BadIndexRows, Plan.init(257, 257, 0));
    try std.testing.expectError(error.BadIndexRows, Plan.init(0, 2048, 0));
    try std.testing.expectError(error.BadIndexRows, Plan.init(2049, 2048, 1));
    try std.testing.expectError(error.BadIndexRows, Plan.init(2048, 2048, 2));
}

test "index exchange drains ZIP ownership before reserving a ticket and aborts failed consumers" {
    const Fake = struct {
        queued: usize = 1,
        events: [4]u8 = @splat(0),
        n: usize = 0,
        fail: bool = false,
        aborted: bool = false,

        pub fn gatherEnd(f: *@This(), id: u64, _: void) !void {
            if (id == 2 and f.fail) return error.TestTransferFailed;
            try std.testing.expectEqual(@as(usize, 1), f.queued);
            f.queued -= 1;
            f.events[f.n] = @intCast(id);
            f.n += 1;
        }
        pub fn gatherBegin(f: *@This(), _: void, send: u64, recv: u64, count: usize, _: enum { i64 }, _: void) !u64 {
            try std.testing.expectEqual(@as(usize, 0), f.queued);
            try std.testing.expectEqual(@as(u64, 0x1000 + 1024 * 512 * 8), send);
            try std.testing.expectEqual(@as(u64, 0x1000), recv);
            try std.testing.expectEqual(@as(usize, 1024 * 512), count);
            f.events[f.n] = 3;
            f.n += 1;
            f.queued = 1;
            return 2;
        }
        pub fn abort(f: *@This(), _: enum { device_fault }) void {
            f.aborted = true;
        }
    };
    var f: Fake = .{};
    var old: ?u64 = 1;
    try exchange(&f, @as(?*?u64, &old), {}, 0x1000 + 1024 * 512 * 8, 0x1000, 1024 * 512, {});
    try std.testing.expect(old == null);
    try std.testing.expectEqualSlices(u8, &.{ 1, 3, 2 }, f.events[0..f.n]);
    try std.testing.expectEqual(@as(usize, 0), f.queued);
    f = .{ .fail = true };
    old = 1;
    try std.testing.expectError(error.TestTransferFailed, exchange(&f, @as(?*?u64, &old), {}, 0x1000 + 1024 * 512 * 8, 0x1000, 1024 * 512, {}));
    try std.testing.expect(old == null and f.aborted);
}
