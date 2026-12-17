//! Validated bulk transport options; legacy behavior is the default.
const std = @import("std");
const queue_mod = @import("rdma_bulk_queue.zig");

pub const Mode = enum { legacy, rdma_dma, rdma_dmabuf };
pub const Progress = enum { @"inline", worker };
pub const ProducerFence = enum { event, host_signal };
pub const Settings = struct {
    mode: Mode = .legacy,
    chunk: usize = 4 << 20,
    window: usize = 4,
    inflight: usize = 1,
    schedule: queue_mod.Schedule = .round_robin,
    signal_every: usize = 1,
    progress: Progress = .@"inline",
    cpu: i32 = 7,
    producer_poll_us: usize = 0,
    producer_poll_min_rows: usize = 0,
    producer_fence: ProducerFence = .event,
    producer_tiles: usize = 1,
    pub fn fromEnv() !Settings {
        var s: Settings = .{};
        if (std.c.getenv("TF_COLL_BULK")) |v| s.mode = std.meta.stringToEnum(Mode, std.mem.span(v)) orelse return error.BadSetting;
        if (std.c.getenv("TF_COLL_BULK_CHUNK_MIB")) |v| {
            const n = try std.fmt.parseInt(usize, std.mem.span(v), 10);
            if (n < 1 or n > 64) return error.BadSetting;
            s.chunk = n << 20;
        }
        if (std.c.getenv("TF_COLL_BULK_WINDOW")) |v| s.window = try std.fmt.parseInt(usize, std.mem.span(v), 10);
        if (s.window < 1 or s.window > 8) return error.BadSetting;
        if (std.c.getenv("TF_COLL_BULK_PROGRESS")) |v| s.progress = std.meta.stringToEnum(Progress, std.mem.span(v)) orelse return error.BadSetting;
        if (std.c.getenv("TF_COLL_BULK_CPU")) |v| s.cpu = try std.fmt.parseInt(i32, std.mem.span(v), 10);
        if (std.c.getenv("TF_COLL_BULK_SIGNAL_EVERY")) |v| s.signal_every = try std.fmt.parseInt(usize, std.mem.span(v), 10);
        if (std.c.getenv("TF_COLL_BULK_INFLIGHT")) |v| s.inflight = try std.fmt.parseInt(usize, std.mem.span(v), 10);
        if (std.c.getenv("TF_COLL_BULK_SCHED")) |v| s.schedule = std.meta.stringToEnum(queue_mod.Schedule, std.mem.span(v)) orelse return error.BadSetting;
        if (std.c.getenv("TF_COLL_BULK_PRODUCER_POLL_US")) |v| s.producer_poll_us = try std.fmt.parseInt(usize, std.mem.span(v), 10);
        if (std.c.getenv("TF_COLL_BULK_PRODUCER_POLL_MIN_ROWS")) |v| s.producer_poll_min_rows = try std.fmt.parseInt(usize, std.mem.span(v), 10);
        if (std.c.getenv("TF_COLL_BULK_PRODUCER_FENCE")) |v| s.producer_fence = std.meta.stringToEnum(ProducerFence, std.mem.span(v)) orelse return error.BadSetting;
        if (std.c.getenv("TF_COLL_BULK_PRODUCER_TILES")) |v| s.producer_tiles = try std.fmt.parseInt(usize, std.mem.span(v), 10);
        try s.validate();
        return s;
    }
    pub fn pollForRows(s: Settings, rows: usize, override: ?usize) usize {
        return if (s.producer_poll_min_rows != 0 and rows < s.producer_poll_min_rows) 0 else override orelse s.producer_poll_us;
    }
    pub fn validate(s: Settings) !void {
        if (s.producer_poll_min_rows > 8192 or (s.producer_poll_min_rows != 0 and (s.producer_poll_us == 0 or s.progress != .worker))) return error.BadSetting;
        if (s.producer_tiles != 1 and s.producer_tiles != 2 and s.producer_tiles != 4) return error.BadSetting;
        if (s.producer_tiles != 1 and (s.mode != .rdma_dmabuf or s.progress != .worker or s.inflight < 2)) return error.BadSetting;
        if (s.producer_fence != .event and (s.mode != .rdma_dmabuf or s.progress != .worker or s.inflight < 2)) return error.BadSetting;
        if (s.producer_poll_us > 100 or (s.producer_poll_us != 0 and s.progress != .worker)) return error.BadSetting;
        if (s.schedule != .round_robin and s.inflight < 2) return error.BadSetting;
        if (s.inflight < 1 or s.inflight > queue_mod.max_slots) return error.BadSetting;
        if (s.inflight >= 2 and (s.mode != .rdma_dmabuf or s.progress != .worker)) return error.BadSetting;
        if (s.signal_every != 1 and s.signal_every != 4 and s.signal_every != 8) return error.BadSetting;
        if (s.mode == .legacy and s.signal_every != 1) return error.BadSetting;
        if (s.cpu < 0 or s.cpu >= @bitSizeOf(std.os.linux.cpu_set_t)) return error.BadSetting;
        if (s.progress == .worker and s.mode != .rdma_dmabuf) return error.BadSetting;
    }
};

pub fn signalSeen(value: u64, expected: u64) !bool {
    if (expected == 0 or value > expected) return error.Mismatch;
    return value == expected;
}

test "coherent completion markers retain full generation and reject future writes" {
    const generation = (@as(u64, 1) << 40) + 19;
    try std.testing.expect(!try signalSeen(0, generation));
    try std.testing.expect(!try signalSeen(generation - 1, generation));
    try std.testing.expect(try signalSeen(generation, generation));
    try std.testing.expectError(error.Mismatch, signalSeen(generation + 1, generation));
    try std.testing.expectError(error.Mismatch, signalSeen(0, 0));
    try (Settings{ .mode = .rdma_dmabuf, .progress = .worker, .inflight = 2, .producer_fence = .host_signal }).validate();
    try std.testing.expectError(error.BadSetting, (Settings{ .producer_fence = .host_signal }).validate());
}

test "bulk worker settings require direct memory and a bounded CPU affinity" {
    try (Settings{}).validate();
    try (Settings{ .mode = .rdma_dmabuf, .progress = .worker }).validate();
    try std.testing.expectError(error.BadSetting, (Settings{ .progress = .worker }).validate());
    try std.testing.expectError(error.BadSetting, (Settings{ .mode = .rdma_dma, .progress = .worker }).validate());
    try std.testing.expectError(error.BadSetting, (Settings{ .cpu = -1 }).validate());
    try std.testing.expectError(error.BadSetting, (Settings{ .cpu = @bitSizeOf(std.os.linux.cpu_set_t) }).validate());
}

test "two pending bulk gathers require direct worker and reject unsupported settings" {
    try (Settings{ .mode = .rdma_dmabuf, .progress = .worker, .inflight = 2, .signal_every = 8 }).validate();
    try std.testing.expectError(error.BadSetting, (Settings{ .mode = .rdma_dmabuf, .inflight = 2 }).validate());
    try std.testing.expectError(error.BadSetting, (Settings{ .mode = .rdma_dma, .progress = .worker, .inflight = 2 }).validate());
    try (Settings{ .mode = .rdma_dmabuf, .progress = .worker, .inflight = 3, .producer_tiles = 2 }).validate();
    try std.testing.expectError(error.BadSetting, (Settings{ .inflight = 3 }).validate());
    try std.testing.expectError(error.BadSetting, (Settings{ .mode = .rdma_dmabuf, .progress = .worker, .inflight = 4 }).validate());
    try std.testing.expectError(error.BadSetting, (Settings{ .mode = .rdma_dmabuf, .signal_every = 2 }).validate());
}

test "oldest-first scheduling is isolated to the two-ticket direct worker" {
    try (Settings{ .mode = .rdma_dmabuf, .progress = .worker, .inflight = 2, .schedule = .oldest_first }).validate();
    try std.testing.expectError(error.BadSetting, (Settings{ .mode = .rdma_dmabuf, .progress = .worker, .schedule = .oldest_first }).validate());
}

test "producer pacing is bounded and only available to direct workers" {
    try (Settings{ .mode = .rdma_dmabuf, .progress = .worker, .producer_poll_us = 25 }).validate();
    try std.testing.expectError(error.BadSetting, (Settings{ .producer_poll_us = 25 }).validate());
    try std.testing.expectError(error.BadSetting, (Settings{ .mode = .rdma_dmabuf, .progress = .worker, .producer_poll_us = 101 }).validate());
}

test "partial producers are bounded to direct two-ticket workers" {
    try (Settings{ .mode = .rdma_dmabuf, .progress = .worker, .inflight = 2, .producer_tiles = 4, .producer_fence = .host_signal }).validate();
    try std.testing.expectError(error.BadSetting, (Settings{ .producer_tiles = 2 }).validate());
    try std.testing.expectError(error.BadSetting, (Settings{ .producer_tiles = 3 }).validate());
}

pub fn parseProducerPoll(text: []const u8) !usize {
    const value = try std.fmt.parseInt(usize, std.mem.trim(u8, text, " \r\n"), 10);
    if (value > 100) return error.BadSetting;
    return value;
}

test "private producer cadence controls preserve zero and reject unbounded waits" {
    try std.testing.expectEqual(@as(usize, 0), try parseProducerPoll("00"));
    try std.testing.expectEqual(@as(usize, 10), try parseProducerPoll("10"));
    try std.testing.expectEqual(@as(usize, 25), try parseProducerPoll("25"));
    try std.testing.expectError(error.BadSetting, parseProducerPoll("101"));
    try std.testing.expectError(error.InvalidCharacter, parseProducerPoll("a"));
}

test "adaptive producer cadence busy polls small chunks and honors explicit baseline controls" {
    const s: Settings = .{ .mode = .rdma_dmabuf, .progress = .worker, .producer_poll_us = 25, .producer_poll_min_rows = 2048 };
    try s.validate();
    try std.testing.expectEqual(@as(usize, 0), s.pollForRows(512, null));
    try std.testing.expectEqual(@as(usize, 0), s.pollForRows(2047, 25));
    try std.testing.expectEqual(@as(usize, 25), s.pollForRows(2048, null));
    try std.testing.expectEqual(@as(usize, 25), s.pollForRows(4096, 25));
    try std.testing.expectEqual(@as(usize, 0), s.pollForRows(4096, 0));
    try std.testing.expectEqual(@as(usize, 10), s.pollForRows(4096, 10));
    try std.testing.expectEqual(@as(usize, 0), (Settings{}).pollForRows(4096, null));
    try std.testing.expectEqual(@as(usize, 25), (Settings{}).pollForRows(512, 25));
    try std.testing.expectError(error.BadSetting, (Settings{ .producer_poll_min_rows = 2048 }).validate());
    try std.testing.expectError(error.BadSetting, (Settings{ .mode = .rdma_dmabuf, .progress = .worker, .producer_poll_us = 25, .producer_poll_min_rows = 8193 }).validate());
}
