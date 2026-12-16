//! Optional host-submission traffic accounting; graph replays are not additional host submissions.
const std = @import("std");
const coll = @import("coll.zig");

pub const Traffic = struct {
    pub const Path = enum { rdma, tcp_fallback, bulk_dma, bulk_dmabuf };
    pub const Sums = struct { calls: u64 = 0, bytes: u64 = 0, max_bytes: u64 = 0 };
    const phases = @typeInfo(coll.Phase).@"enum";
    sums: [phases.field_names.len][@typeInfo(Path).@"enum".field_names.len]Sums = @splat(@splat(.{})),

    pub fn record(t: *Traffic, phase: coll.Phase, path: Path, bytes: usize) void {
        if (bytes == 0) return;
        inline for (phases.field_values, 0..) |value, i| {
            if (@backingInt(phase) == value) {
                const s = &t.sums[i][@backingInt(path)];
                s.calls += 1;
                s.bytes += bytes;
                s.max_bytes = @max(s.max_bytes, bytes);
                return;
            }
        }
    }

    pub fn log(t: *const Traffic, rank: u32) void {
        inline for (phases.field_names, 0..) |name, i| {
            inline for (std.enums.values(Path)) |path| {
                const s = t.sums[i][@backingInt(path)];
                if (s.calls > 0) std.log.info(
                    "collectives: rank {d} traffic_submitted phase={s} path={s} calls={d} bytes={d} max_bytes={d}",
                    .{ rank, name, @tagName(path), s.calls, s.bytes, s.max_bytes },
                );
            }
        }
    }
};

test "traffic distinguishes fallback payloads and sparse test phase without truncating totals" {
    var t: Traffic = .{};
    t.record(.prompt_attn, .rdma, 20 << 20);
    t.record(.prompt_attn, .tcp_fallback, 40 << 20);
    t.record(.prompt_attn, .tcp_fallback, 20 << 20);
    t.record(.test_only, .rdma, 5 << 30);
    t.record(.prompt_attn, .rdma, 0);
    inline for (@typeInfo(coll.Phase).@"enum".field_values, 0..) |value, i| {
        if (value == @backingInt(coll.Phase.prompt_attn)) {
            try std.testing.expectEqualDeep(Traffic.Sums{ .calls = 1, .bytes = 20 << 20, .max_bytes = 20 << 20 }, t.sums[i][0]);
            try std.testing.expectEqualDeep(Traffic.Sums{ .calls = 2, .bytes = 60 << 20, .max_bytes = 40 << 20 }, t.sums[i][1]);
        }
        if (value == @backingInt(coll.Phase.test_only))
            try std.testing.expectEqual(@as(u64, 5 << 30), t.sums[i][0].bytes);
    }
}
