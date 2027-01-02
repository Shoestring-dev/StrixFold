//! The iGPU's side of a prompt chunk on the card, either rank: a launch each for card_fill.hip's take, give and back.

// WHEN: after Fill.publish of chunk `c`, all on one stream. Before it a kernel would find the last chunk's flags up.

// WAITS: a take holds the whole iGPU while it waits, so what ends its wait may need no kernel of this iGPU.

const std = @import("std");
const gpu = @import("gpu");
const api = @import("fill_api.zig");
const slab = api.slab;
const Kernels = api.igpu.Kernels;

comptime {
    @import("api.zig").same(@This(), api.igpu);
}

/// The kernels' parameter lists, in card_fill.hip's order.
pub const params = struct {
    pub const Take = extern struct { slab: u64, part: u32, layer: u32, first: u32, x: u64 };
    pub const Give = extern struct { slab: u64, part: u32, layer: u32, first: u32, off: u32, flag: u32, own: u64 };
    pub const Back = extern struct { slab: u64, h: u64, pre: u64 };
};

/// card_fill.hip's kernels from the kit, their parameters checked against the code object's.
pub fn load(kit: *const gpu.Kit) !Kernels {
    return .{
        .take = (try gpu.Kernel("card.fill_take", params.Take).bind(kit, &.{})).f,
        .give = (try gpu.Kernel("card.fill_give", params.Give).bind(kit, &.{})).f,
        .back = (try gpu.Kernel("card.fill_back", params.Back).bind(kit, &.{})).f,
    };
}

/// A block a row.
fn launch(s: gpu.Stream, f: gpu.Function, rows: usize, p: anytype) !void {
    var a: gpu.Args = .{};
    inline for (@typeInfo(@TypeOf(p)).@"struct".field_names) |name| a.add(@field(p, name));
    try gpu.launch.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
}

/// api.igpu.take: x bf16 [n, 5120].
pub fn take(k: *const Kernels, s: gpu.Stream, hip: u64, c: *const slab.Chunk, part: usize, layer: usize, x: u64) anyerror!void {
    if (part >= c.parts or layer > slab.layers) return error.BadPart;
    const r = c.part(part);
    try launch(s, k.take, r.n, params.Take{ .slab = hip, .part = @intCast(part), .layer = @intCast(layer), .first = @intCast(r.first), .x = x });
}

/// api.igpu.give: own fp32 [n, 5120].
pub fn give(k: *const Kernels, s: gpu.Stream, hip: u64, c: *const slab.Chunk, rank: u32, part: usize, layer: usize, own: u64) anyerror!void {
    if (part >= c.parts or layer >= slab.layers or rank > 1) return error.BadPart;
    const r = c.part(part);
    const to: slab.Region, const off: u32 = if (rank == 0) .{ .own0, slab.own0_off } else .{ .own1, slab.own1_off };
    try launch(s, k.give, r.n, params.Give{ .slab = hip, .part = @intCast(part), .layer = @intCast(layer), .first = @intCast(r.first), .off = off, .flag = @intCast(to.flagsOff()), .own = own });
}

/// api.igpu.back: h bf16 [back_count, 4, 5120], pre fp32 [back_count, 4].
pub fn back(k: *const Kernels, s: gpu.Stream, hip: u64, c: *const slab.Chunk, h: u64, pre: u64) anyerror!void {
    if (c.back_count == 0 or c.back_count > slab.back_rows) return error.BadPart;
    try launch(s, k.back, c.back_count, params.Back{ .slab = hip, .h = h, .pre = pre });
}
