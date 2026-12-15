//! Optional coherent completion markers. Producer system-release events remain recorded before each marker.
const std = @import("std");
const gpu = @import("gpu");
const options = @import("rdma_bulk_settings.zig");
const clock = @import("tcp_wire.zig").monotonicNs;
const max_slots = @import("rdma_bulk_queue.zig").max_slots;
const SignalK = gpu.Kernel("coll.bulk_signal", extern struct { ready: u64, sequence: u64 });

pub const Markers = struct {
    buffer: gpu.HostBuffer,
    kernel: SignalK,
    device: u64,
    offset: usize,
    streams: [max_slots]?gpu.Stream = @splat(null),
    queries: u64 = 0,
    next_health_ns: u64 = 0,

    pub fn init(d: *const gpu.Driver, kit: *const gpu.Kit) !Markers {
        var buffer = try gpu.HostBuffer.allocFlags(d, (max_slots * 4 + 1) * 64, .{ .mapped = true, .coherent = true });
        errdefer buffer.free();
        @memset(buffer.bytes, 0);
        const address = @intFromPtr(buffer.bytes.ptr);
        return .{ .buffer = buffer, .kernel = try SignalK.bind(kit, &.{}), .device = try buffer.device(), .offset = std.mem.alignForward(usize, address, 64) - address };
    }

    pub fn record(m: *Markers, index: usize, sequence: u64, stream: gpu.Stream) !void {
        m.streams[index / 4] = stream; // also retained if launch fails before the command is published
        try m.kernel.launch(stream, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 } }, .{ .ready = m.device + m.offset + index * 64, .sequence = sequence });
    }

    pub fn done(m: *Markers, index: usize, sequence: u64, producer: gpu.Event, health_queries: *u64) !bool {
        m.queries += 1;
        const now = clock();
        if (now >= m.next_health_ns) {
            m.next_health_ns = now + std.time.ns_per_ms;
            health_queries.* += 1;
            _ = try producer.done();
        }
        const word: *align(64) u64 = @ptrCast(@alignCast(m.buffer.bytes.ptr + m.offset + index * 64));
        return options.signalSeen(@atomicLoad(u64, word, .acquire), sequence);
    }

    pub fn close(m: *Markers) void {
        var drained = true;
        for (m.streams) |optional| if (optional) |stream| {
            stream.synchronizeFor(2 * std.time.ns_per_s) catch {
                drained = false;
            };
        };
        if (drained) m.buffer.free() else std.log.err("bulk_rdma retains coherent marker allocation after failed GPU drain", .{});
    }
};
