//! Optional prefix producers on the existing ZIP buffers. Original scheduling is the fallback.
const std = @import("std");
const coll = @import("coll.zig");
const prompt = @import("prompt.zig");
const rowEnds = @import("rdma_bulk_tiles.zig").rowEnds;
const Plan = struct { pending: coll.Coll.Pending, count: usize, ends: [4]usize };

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

fn begin(e: *const prompt.Engine, ch: *prompt.Chunk, previous: ?coll.Coll.Pending, site: coll.Site, send: u64, recv: u64) !?Plan {
    // Prefix kernels produce f32. The optional bf16-wire path must convert before its gather instead.
    if (e.coll_bf16) return null;
    const requested = try selectedTiles(e);
    if (requested == 1 or e.world != 2 or prompt.two2d(e) != null) return null;
    const rows = rowEnds(ch.n, requested);
    if (rows.count == 1) return null;
    const count = ch.n * e.c.hidden;
    if (previous) |p| if (!e.comm.canQueue(p, send, recv, count, .f32, e.s)) return null;
    var ends: [4]usize = undefined;
    for (rows.ends[0..rows.count], 0..) |end, i| ends[i] = end * e.c.hidden * 4;
    const pending = try e.comm.gatherPrepare(site, send, recv, count * 4, ends[0..rows.count], e.s) orelse return null;
    return .{ .pending = pending, .count = rows.count, .ends = rows.ends };
}
fn finish(e: *const prompt.Engine, previous: *?coll.Coll.Pending, plan: Plan) !void {
    // Match Zip.next: queue this producer before waiting for the preceding disjoint gather.
    if (previous.*) |p| try e.comm.gatherEnd(p, e.s);
    previous.* = plan.pending;
}
pub fn attention(e: *const prompt.Engine, ch: *prompt.Chunk, cs: *const prompt.Caches, sh: *prompt.Shared, li: usize, ring: u64, previous: *?coll.Coll.Pending) !bool {
    if (e.w.layers[li].wo_b_edit != null) return false;
    errdefer e.comm.abort(.device_fault);
    const split_index = (try prompt.indexRowPlan(e, ch, li)) != null;
    if (split_index) try prompt.attentionPreparePending(e, ch, cs, sh, li, ring, 0, false, previous);
    const plan = try begin(e, ch, previous.*, .at(.prompt_attn, li), ch.attnOut(e), ch.ga) orelse {
        if (!split_index) return false;
        try prompt.attentionOutputRange(e, ch, li, 0, ch.n);
        previous.* = try e.comm.gatherBegin(.at(.prompt_attn, li), ch.attnOut(e), ch.ga, ch.n * e.c.hidden, .f32, e.s);
        return true;
    };
    if (!split_index) try prompt.attentionPrepare(e, ch, cs, sh, li, ring, 0, false);
    var first: usize = 0;
    for (plan.ends[0..plan.count], 0..) |end, tile| {
        try prompt.attentionOutputRange(e, ch, li, first, end - first);
        try e.comm.gatherPublish(plan.pending, tile);
        first = end;
    }
    try finish(e, previous, plan);
    return true;
}
pub fn moe(e: *const prompt.Engine, ch: *prompt.Chunk, li: usize, previous: *?coll.Coll.Pending) !bool {
    if (e.comm.producerTiles() == 1) return false;
    const kernels = prompt.moeTilePlan(e, ch, li) orelse return false;
    const plan = try begin(e, ch, previous.*, .at(.prompt_moe, li), ch.moeOut(e), ch.gm) orelse return false;
    errdefer e.comm.abort(.device_fault);
    try prompt.moeTilePrepare(e, ch, li, kernels);
    var first: usize = 0;
    for (plan.ends[0..plan.count], 0..) |end, tile| {
        try prompt.moeTileOutput(e, kernels, first, end - first);
        try e.comm.gatherPublish(plan.pending, tile);
        first = end;
    }
    try finish(e, previous, plan);
    return true;
}
