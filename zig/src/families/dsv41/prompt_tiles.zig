//! Optional prefix producers on the existing ZIP buffers. Original scheduling is the fallback.
const std = @import("std");
const coll = @import("coll.zig");
const prompt = @import("prompt.zig");
const rowEnds = @import("rdma_bulk_tiles.zig").rowEnds;
pub const Unpack = struct { src: u64, dst: u64, count: usize };

pub fn flushUnpack(e: *const prompt.Engine, unpack: *?Unpack) !void {
    if (unpack.*) |u| {
        try e.ops.toF32(e.s, u.src, u.dst, u.count);
        unpack.* = null;
    }
}

const Plan = struct {
    pending: coll.Coll.Pending,
    count: usize,
    ends: [4]usize,
    bf16: bool,
    send_bf16: u64,
    recv_bf16: u64,
    dst_f32: u64,
    total_count: usize,
};

fn selectedTiles(e: *const prompt.Engine) !usize {
    const maximum = e.comm.producerTiles();
    if (maximum == 1) return 1;
    const path = std.c.getenv("TF_DS_PREFILL_PRODUCER_TILES_FILE") orelse return maximum;
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .NONBLOCK = true });
    if (fd < 0) return error.BadProducerTileControl;
    defer _ = std.c.close(fd);
    var value: [2]u8 = undefined;
    if (std.c.pread(fd, &value, value.len, 0) != 1) return error.BadProducerTileControl;
    const n: usize = switch (value[0]) {
        '1' => 1,
        '2' => 2,
        '4' => 4,
        else => return error.BadProducerTileControl,
    };
    if (n > maximum) return error.BadProducerTileControl;
    return n;
}

fn begin(e: *const prompt.Engine, ch: *prompt.Chunk, previous: ?coll.Coll.Pending, site: coll.Site, send_f32: u64, recv_f32: u64) !?Plan {
    const requested = try selectedTiles(e);
    if (requested == 1 or e.world != 2 or prompt.two2d(e) != null) return null;
    const rows = rowEnds(ch.n, requested);
    if (rows.count == 1) return null;
    const count = ch.n * e.c.hidden;
    const bf16 = e.coll_bf16 and ch.g_bf16 != 0;
    const elem_bytes: usize = if (bf16) 2 else 4;
    const dtype: coll.DType = if (bf16) .bf16 else .f32;
    const wire_send = if (bf16) ch.g_bf16 + @as(u64, e.comm.rank) * count * 2 else send_f32;
    const wire_recv = if (bf16) ch.g_bf16 else recv_f32;
    if (previous) |p| if (!e.comm.canQueue(p, site.phase, wire_send, wire_recv, count, dtype, e.s)) return null;
    var ends: [4]usize = undefined;
    for (rows.ends[0..rows.count], 0..) |end, i| ends[i] = end * e.c.hidden * elem_bytes;
    const pending = try e.comm.gatherPrepare(site, wire_send, wire_recv, count * elem_bytes, ends[0..rows.count], e.s) orelse return null;
    return .{
        .pending = pending,
        .count = rows.count,
        .ends = rows.ends,
        .bf16 = bf16,
        .send_bf16 = wire_send,
        .recv_bf16 = wire_recv,
        .dst_f32 = recv_f32,
        .total_count = e.world * count,
    };
}
fn finish(e: *const prompt.Engine, previous: *?coll.Coll.Pending, previous_unpack: *?Unpack, plan: Plan) !void {
    // Match Zip.next: queue this producer before waiting for the preceding disjoint gather.
    if (previous.*) |p| try e.comm.gatherEnd(p, e.s);
    try flushUnpack(e, previous_unpack);
    previous.* = plan.pending;
    if (plan.bf16) {
        previous_unpack.* = .{ .src = plan.recv_bf16, .dst = plan.dst_f32, .count = plan.total_count };
    }
}
fn replacePending(comm: anytype, previous: anytype, site: coll.Site, send: u64, recv: u64, count: usize, stream: anytype) !void {
    if (previous.*) |old| if (comm.canQueue(old, site.phase, send, recv, count, .f32, stream)) {
        const next_pending = try comm.gatherBegin(site, send, recv, count, .f32, stream);
        try comm.gatherEnd(old, stream);
        previous.* = next_pending;
        return;
    };
    if (previous.*) |old| {
        try comm.gatherEnd(old, stream);
        previous.* = null;
    }
    previous.* = try comm.gatherBegin(site, send, recv, count, .f32, stream);
}

fn replacePendingHidden(e: *const prompt.Engine, ch: *const prompt.Chunk, previous: *?coll.Coll.Pending, previous_unpack: *?Unpack, site: coll.Site, src: u64, dst: u64) !void {
    const count = ch.n * e.c.hidden;
    if (e.coll_bf16 and ch.g_bf16 != 0) {
        const send = ch.g_bf16 + @as(u64, e.comm.rank) * count * 2;
        try e.ops.toBf16(e.s, src, send, count);
        if (previous.*) |old| if (e.comm.canQueue(old, site.phase, send, ch.g_bf16, count, .bf16, e.s)) {
            const next_pending = try e.comm.gatherBegin(site, send, ch.g_bf16, count, .bf16, e.s);
            try e.comm.gatherEnd(old, e.s);
            try flushUnpack(e, previous_unpack);
            previous.* = next_pending;
            previous_unpack.* = .{ .src = ch.g_bf16, .dst = dst, .count = e.world * count };
            return;
        };
        if (previous.*) |old| {
            try e.comm.gatherEnd(old, e.s);
            previous.* = null;
        }
        try flushUnpack(e, previous_unpack);
        previous.* = try e.comm.gatherBegin(site, send, ch.g_bf16, count, .bf16, e.s);
        previous_unpack.* = .{ .src = ch.g_bf16, .dst = dst, .count = e.world * count };
        return;
    }
    try replacePending(e.comm, previous, site, src, dst, count, e.s);
}

pub fn attention(e: *const prompt.Engine, ch: *prompt.Chunk, cs: *const prompt.Caches, sh: *prompt.Shared, li: usize, ring: u64, previous: *?coll.Coll.Pending, previous_unpack: *?Unpack) !bool {
    if (e.w.layers[li].wo_b_edit != null) return false;
    errdefer e.comm.abort(.device_fault);
    const split_index = (try prompt.indexRowPlan(e, ch, li)) != null;
    if (split_index) {
        try prompt.attentionPreparePending(e, ch, cs, sh, li, ring, 0, false, previous);
        if (previous.* == null) try flushUnpack(e, previous_unpack);
    }
    const attn_out = ch.attnOut(e);
    const plan = try begin(e, ch, previous.*, .at(.prompt_attn, li), attn_out, ch.ga) orelse {
        if (!split_index) return false;
        try prompt.attentionOutputRange(e, ch, li, 0, ch.n);
        try replacePendingHidden(e, ch, previous, previous_unpack, .at(.prompt_attn, li), attn_out, ch.ga);
        return true;
    };
    if (!split_index) try prompt.attentionPrepare(e, ch, cs, sh, li, ring, 0, false);
    var first: usize = 0;
    for (plan.ends[0..plan.count], 0..) |end, tile| {
        const rows = end - first;
        try prompt.attentionOutputRange(e, ch, li, first, rows);
        if (plan.bf16) {
            try e.ops.toBf16(e.s, attn_out + first * e.c.hidden * 4, plan.send_bf16 + first * e.c.hidden * 2, rows * e.c.hidden);
        }
        try e.comm.gatherPublish(plan.pending, tile);
        first = end;
    }
    try finish(e, previous, previous_unpack, plan);
    return true;
}
pub fn moe(e: *const prompt.Engine, ch: *prompt.Chunk, li: usize, previous: *?coll.Coll.Pending, previous_unpack: *?Unpack) !bool {
    if (e.comm.producerTiles() == 1) return false;
    const kernels = prompt.moeTilePlan(e, ch, li) orelse return false;
    const moe_out = ch.moeOut(e);
    const plan = try begin(e, ch, previous.*, .at(.prompt_moe, li), moe_out, ch.gm) orelse return false;
    errdefer e.comm.abort(.device_fault);
    try prompt.moeTilePrepare(e, ch, li, kernels);
    var first: usize = 0;
    for (plan.ends[0..plan.count], 0..) |end, tile| {
        const rows = end - first;
        try prompt.moeTileOutput(e, kernels, first, rows);
        if (plan.bf16) {
            try e.ops.toBf16(e.s, moe_out + first * e.c.hidden * 4, plan.send_bf16 + first * e.c.hidden * 2, rows * e.c.hidden);
        }
        try e.comm.gatherPublish(plan.pending, tile);
        first = end;
    }
    try finish(e, previous, previous_unpack, plan);
    return true;
}

test "replacePending drains previous gather in both overlapped and serial fallback paths" {
    const FakeComm = struct {
        can_queue: bool,
        next_ticket: u64 = 2,
        in_flight: usize = 1,
        max_in_flight: usize = 1,
        ended_first: u64 = 0,
        ended_count: usize = 0,

        pub fn canQueue(self: *const @This(), _: u64, _: coll.Phase, _: u64, _: u64, _: usize, _: coll.DType, _: void) bool {
            return self.can_queue;
        }
        pub fn gatherBegin(self: *@This(), _: coll.Site, _: u64, _: u64, _: usize, _: coll.DType, _: void) !u64 {
            self.in_flight += 1;
            self.max_in_flight = @max(self.max_in_flight, self.in_flight);
            if (self.in_flight > 2) return error.CapacityExceeded;
            const t = self.next_ticket;
            self.next_ticket += 1;
            return t;
        }
        pub fn gatherEnd(self: *@This(), ticket: u64, _: void) !void {
            self.in_flight -= 1;
            if (self.ended_first == 0) self.ended_first = ticket;
            self.ended_count += 1;
        }
    };

    // Overlapped path (e.g. tail half 256..511 rows after async prompt_index left previous pending):
    var overlap: FakeComm = .{ .can_queue = true };
    var prev_o: ?u64 = 1;
    try replacePending(&overlap, &prev_o, .at(.prompt_attn, 2), 0x1000, 0x2000, 256 * 5120, {});
    try std.testing.expectEqual(@as(?u64, 2), prev_o);
    try std.testing.expectEqual(@as(usize, 1), overlap.in_flight);
    try std.testing.expectEqual(@as(usize, 2), overlap.max_in_flight);
    try std.testing.expectEqual(@as(u64, 1), overlap.ended_first);

    // Serial path (when previous cannot overlap with next):
    var serial: FakeComm = .{ .can_queue = false };
    var prev_s: ?u64 = 1;
    try replacePending(&serial, &prev_s, .at(.prompt_attn, 2), 0x1000, 0x2000, 256 * 5120, {});
    try std.testing.expectEqual(@as(?u64, 2), prev_s);
    try std.testing.expectEqual(@as(usize, 1), serial.in_flight);
    try std.testing.expectEqual(@as(usize, 1), serial.max_in_flight);
    try std.testing.expectEqual(@as(u64, 1), serial.ended_first);
}
