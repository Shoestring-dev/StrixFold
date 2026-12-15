//! Experimental TP2 MoE router row split: ranks compute disjoint halves and exchange packed (pick, wts) on slot QP.
const std = @import("std");

pub const min_rows: usize = 256;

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
            .split => " prefill_router_split=1",
            .check => " prefill_router_split=check",
        };
    }
};

pub const Plan = struct {
    first: usize,
    end: usize,
    wire_rows: usize,
    peer_first: usize,
    peer_rows: usize,

    pub fn init(rows: usize, rank: usize) error{BadRouterSplit}!Plan {
        if (rows < min_rows or rank >= 2) return error.BadRouterSplit;
        const half = rows / 2 + rows % 2;
        const first = rank * half;
        const end = @min(rows, first + half);
        const peer = 1 - rank;
        const peer_first = peer * half;
        const peer_end = @min(rows, peer_first + half);
        return .{
            .first = first,
            .end = end,
            .wire_rows = half,
            .peer_first = peer_first,
            .peer_rows = peer_end - peer_first,
        };
    }

    /// Bytes per rank for packed [pick (i32), wts (f32)] of wire_rows x slots.
    pub fn wireBytes(p: Plan, slots: usize) usize {
        return p.wire_rows * slots * 8;
    }
};

test "router split mode is opt-in and produces distinct handshake identities" {
    try std.testing.expectEqual(Mode.off, try Mode.parse(null));
    try std.testing.expectEqual(Mode.off, try Mode.parse(""));
    try std.testing.expectEqual(Mode.off, try Mode.parse("0"));
    try std.testing.expectEqual(Mode.split, try Mode.parse("1"));
    try std.testing.expectEqual(Mode.check, try Mode.parse("check"));
    for ([_][]const u8{ "on", "2", "Check", "1 " }) |s| try std.testing.expectError(error.BadSetting, Mode.parse(s));
    try std.testing.expectEqualStrings("", Mode.off.suffix());
    try std.testing.expect(!std.mem.eql(u8, Mode.split.suffix(), Mode.check.suffix()));
}

test "router split covers every row exactly once for even and odd prompt chunks" {
    for ([_]usize{ 256, 257, 511, 512, 1023, 1024, 2047, 2048 }) |rows| {
        const a = try Plan.init(rows, 0);
        const b = try Plan.init(rows, 1);
        try std.testing.expectEqual(a.wire_rows, b.wire_rows);
        try std.testing.expectEqual(a.end, b.first);
        try std.testing.expectEqual(rows, b.end);
        try std.testing.expectEqual(b.first, a.peer_first);
        try std.testing.expectEqual(b.end - b.first, a.peer_rows);
        try std.testing.expectEqual(a.first, b.peer_first);
        try std.testing.expectEqual(a.end - a.first, b.peer_rows);
        try std.testing.expectEqual(a.wire_rows * 7 * 8, a.wireBytes(7));
    }
    try std.testing.expectError(error.BadRouterSplit, Plan.init(255, 0));
    try std.testing.expectError(error.BadRouterSplit, Plan.init(2048, 2));
}
