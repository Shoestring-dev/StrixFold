//! What the card's weight file holds: every tensor's name, dtype, shape and sources in the two rank caches.
const std = @import("std");
const config = @import("../config.zig");
const plan = @import("../plan.zig");
const DType = @import("../rank_cache.zig").DType;

/// The dimensions the layout depends on.
pub const Dims = struct {
    layers: usize,
    hidden: usize,
    vocab: usize,
    heads: usize,
    head_dim: usize,
    q_lora: usize,
    o_lora: usize,
    o_groups: usize,
    experts: usize,
    expert_width: usize,
    index_heads: usize,
    index_head_dim: usize,
    hc: usize,
    engram_in: usize,
    ratios: [config.max_layers]u8,
    kv_sources: config.Ids,
    index_sources: config.Ids,
    engram_layers: config.Ids,

    pub fn of(c: config.Config) Dims {
        return .{
            .layers = c.layers,
            .hidden = c.hidden,
            .vocab = c.vocab,
            .heads = c.heads,
            .head_dim = c.head_dim,
            .q_lora = c.q_lora,
            .o_lora = c.o_lora,
            .o_groups = c.o_groups,
            .experts = c.experts,
            .expert_width = c.expert_width * c.shared_experts,
            .index_heads = c.index_heads,
            .index_head_dim = c.index_head_dim,
            .hc = c.hc,
            .engram_in = (c.engram_ngram - 1) * c.engram_heads * c.engram_head_dim,
            .ratios = c.ratios,
            .kv_sources = c.kv_sources,
            .index_sources = c.index_sources,
            .engram_layers = c.engram_layers,
        };
    }

    /// DeepSeek-V4.1-Flash, the one model the card's kernels are built for.
    pub const flash: Dims = .{
        .layers = 40,
        .hidden = 5120,
        .vocab = 129280,
        .heads = 64,
        .head_dim = 512,
        .q_lora = 1280,
        .o_lora = 1024,
        .o_groups = 8,
        .experts = 384,
        .expert_width = 2304,
        .index_heads = 32,
        .index_head_dim = 128,
        .hc = 4,
        .engram_in = 6144,
        .ratios = blk: {
            var r: [config.max_layers]u8 = @splat(0);
            for (2..20) |l| r[l] = 2;
            for (20..40) |l| r[l] = 1;
            break :blk r;
        },
        .kv_sources = ids(&.{ 2, 8, 14, 20 }),
        .index_sources = ids(&.{ 2, 8, 14, 20, 24, 28, 32, 36 }),
        .engram_layers = ids(&.{ 1, 14 }),
    };
};

pub fn ids(comptime list: []const u16) config.Ids {
    var out: config.Ids = .{ .len = list.len };
    for (list, 0..) |x, i| out.items[i] = x;
    return out;
}

/// A tensor that is not part of a linear. `norm` belongs to no layer; the rest are a layer's.
pub const Role = enum(u8) {
    attn_norm,
    hc_attn_fn,
    hc_attn_scale,
    hc_attn_base,
    ffn_norm,
    hc_ffn_fn,
    hc_ffn_scale,
    hc_ffn_base,
    q_norm,
    kv_norm,
    sink,
    gate_w,
    gate_b,
    /// Every wo_a slice's suh, joined: fp16 [heads * head_dim].
    wo_a_suh,
    comp_norm,
    idx_k_norm,
    /// fp16 [index heads, hidden].
    idx_proj_h,
    /// q_weight * k_weight, fp32 [hc, hidden].
    engram_qk,
    norm,
};

/// An EXL3 linear. `head` belongs to no layer; the rest are a layer's.
pub const Proj = enum(u8) {
    wq_a,
    wkv,
    comp_wkv,
    comp_wgate,
    wq_b,
    idx_wq_b,
    idx_wk,
    wo_a_0,
    wo_a_1,
    wo_a_2,
    wo_a_3,
    wo_a_4,
    wo_a_5,
    wo_a_6,
    wo_a_7,
    wo_b,
    shared_w1,
    shared_w3,
    shared_w2,
    engram_wkv,
    head,

    /// The slice of group `g`.
    pub fn woA(g: usize) Proj {
        return @fromBackingInt(@intCast(@backingInt(Proj.wo_a_0) + g));
    }

    pub fn slice(p: Proj) ?usize {
        const i = @backingInt(p);
        const first = @backingInt(Proj.wo_a_0);
        return if (i >= first and i <= @backingInt(Proj.wo_a_7)) i - first else null;
    }
};

const n_roles = std.enums.values(Role).len;
pub const n_slots = n_roles + 3 * std.enums.values(Proj).len;
pub const Part = enum { T, suh, svh };

pub fn partSlot(p: Proj, part: Part) u8 {
    return @intCast(n_roles + 3 * @as(usize, @backingInt(p)) + @backingInt(part));
}

/// A rank-cache tensor a card tensor is made from. A trellis' last dimension (16 x bits) is 0 until the cache is read.
pub const Source = struct {
    rank: u1,
    key: []const u8,
    dtype: DType,
    dims: u8,
    shape: [4]usize,
    offset: u64 = 0,
    bytes: u64 = 0,
};

/// How the sources become the tensor: joined; as strips, halves joined on rows (k) or columns (n); to fp16; multiplied.
const Op = enum { join, strips, strips_k, strips_n, half, product };

/// One tensor of the card file: what it is and what it is made from.
pub const Spec = struct {
    name: []const u8,
    layer: ?u16,
    slot: u8,
    dtype: DType,
    dims: u8,
    shape: [4]usize,
    op: Op,
    src: []Source,
    /// Rank 1's copy of a scale both halves share: it must equal src[0].
    twin: ?*Source = null,

    pub fn bytes(s: *const Spec) u64 {
        var n: u64 = s.dtype.size();
        for (s.shape[0..s.dims]) |d| n *= d;
        return n;
    }

    pub fn trellis(s: *const Spec) bool {
        return s.op == .strips or s.op == .strips_k or s.op == .strips_n;
    }
};

pub const Layout = struct {
    a: std.mem.Allocator,
    d: Dims,
    out: std.ArrayList(Spec) = .empty,

    pub fn shape4(dims: []const usize) [4]usize {
        var out: [4]usize = @splat(1);
        @memcpy(out[0..dims.len], dims);
        return out;
    }

    fn name(b: *Layout, layer: ?usize, comptime fmt: []const u8, args: anytype) ![]const u8 {
        const tail = try std.fmt.allocPrint(b.a, fmt, args);
        return if (layer) |l| std.fmt.allocPrint(b.a, "layers.{d}.{s}", .{ l, tail }) else tail;
    }

    fn source(b: *Layout, rank: u1, tensor: []const u8, dtype: DType, dims: []const usize) !Source {
        var buf: [256]u8 = undefined;
        const key = try plan.plainKey(&buf, tensor, if (dtype == .bf16) null else dtype);
        return .{ .rank = rank, .key = try b.a.dupe(u8, key), .dtype = dtype, .dims = @intCast(dims.len), .shape = shape4(dims) };
    }

    fn add(b: *Layout, layer: ?usize, slot: u8, called: []const u8, dtype: DType, dims: []const usize, op: Op, src: []const Source, twin: ?Source) !void {
        const t: ?*Source = if (twin) |x| blk: {
            const p = try b.a.create(Source);
            p.* = x;
            break :blk p;
        } else null;
        try b.out.append(b.a, .{
            .name = called,
            .layer = if (layer) |l| @intCast(l) else null,
            .slot = slot,
            .dtype = dtype,
            .dims = @intCast(dims.len),
            .shape = shape4(dims),
            .op = op,
            .src = try b.a.dupe(Source, src),
            .twin = t,
        });
    }

    /// A tensor both ranks hold whole, as rank 0 stores it.
    fn plain(b: *Layout, layer: ?usize, role: Role, tensor: []const u8, dtype: DType, dims: []const usize) !void {
        const n = try b.name(layer, "{s}", .{tensor});
        try b.add(layer, @backingInt(role), n, dtype, dims, .join, &.{try b.source(0, n, dtype, dims)}, null);
    }

    const Split = enum { none, k, n };

    fn part(b: *Layout, rank: u1, prefix: []const u8, k: usize, n: usize, split: Split, which: Part) !Source {
        var buf: [256]u8 = undefined;
        const r: usize = rank;
        const kr = if (split == .k) k / 2 else k;
        const nr = if (split == .n) n / 2 else n;
        const key = try plan.partKey(&buf, prefix, if (split == .n) .{ r * nr, (r + 1) * nr } else null, if (split == .k) .{ r * kr, (r + 1) * kr } else null, if (which == .T) "tr" else @tagName(which));
        return .{
            .rank = rank,
            .key = try b.a.dupe(u8, key),
            .dtype = if (which == .T) .i16 else .f16,
            .dims = if (which == .T) 3 else 1,
            .shape = switch (which) {
                .T => .{ kr / 16, nr / 16, 0, 1 },
                .suh => .{ kr, 1, 1, 1 },
                .svh => .{ nr, 1, 1, 1 },
            },
        };
    }

    /// An EXL3 linear of the whole shape K x N: T, suh (a wo_a slice's is in wo_a_suh), svh.
    fn linear(b: *Layout, layer: ?usize, p: Proj, tensor: []const u8, k: usize, n: usize, split: Split) !void {
        const prefix = try b.name(layer, "{s}", .{tensor});
        const rank: u1 = if (p.slice()) |g| @intCast(g / (b.d.o_groups / 2)) else 0;
        for (std.enums.values(Part)) |w| {
            if (w == .suh and p.slice() != null) continue;
            const called = try std.fmt.allocPrint(b.a, "{s}.{t}", .{ prefix, w });
            const dims: []const usize = switch (w) {
                .T => &.{ n / 128, k / 16, 8, 0 },
                .suh => &.{k},
                .svh => &.{n},
            };
            const dtype: DType = if (w == .T) .i32 else .f16;
            const first = try b.part(rank, prefix, k, n, split, w);
            const op: Op = if (w != .T) .join else switch (split) {
                .none => .strips,
                .k => .strips_k,
                .n => .strips_n,
            };
            if (split == .none) {
                try b.add(layer, partSlot(p, w), called, dtype, dims, op, &.{first}, null);
                continue;
            }
            const second = try b.part(1, prefix, k, n, split, w);
            // the scale of the axis that is not split is whole on both ranks, and the same
            const shared = (split == .n and w == .suh) or (split == .k and w == .svh);
            if (shared) try b.add(layer, partSlot(p, w), called, dtype, dims, op, &.{first}, second) else try b.add(layer, partSlot(p, w), called, dtype, dims, op, &.{ first, second }, null);
        }
    }

    fn run(b: *Layout) ![]Spec {
        const d = b.d;
        const fn_rows = d.hc * (d.hc + 2);
        const out_k = d.heads * d.head_dim / d.o_groups;
        for (0..d.layers) |l| {
            try b.plain(l, .attn_norm, "attn_norm.weight", .bf16, &.{d.hidden});
            try b.plain(l, .hc_attn_fn, "hc_attn_fn", .f32, &.{ fn_rows, d.hc * d.hidden });
            try b.plain(l, .hc_attn_scale, "hc_attn_scale", .f32, &.{3});
            try b.plain(l, .hc_attn_base, "hc_attn_base", .f32, &.{fn_rows});
            try b.linear(l, .wq_a, "attn.wq_a", d.hidden, d.q_lora, .none);
            try b.plain(l, .q_norm, "attn.q_norm.weight", .bf16, &.{d.q_lora});
            try b.linear(l, .wkv, "attn.wkv", d.hidden, d.head_dim, .none);
            try b.plain(l, .kv_norm, "attn.kv_norm.weight", .bf16, &.{d.head_dim});
            if (d.kv_sources.has(l)) {
                try b.linear(l, .comp_wkv, "attn.compressor.wkv", d.hidden, d.head_dim, .none);
                if (d.ratios[l] > 1) try b.linear(l, .comp_wgate, "attn.compressor.wgate", d.hidden, d.head_dim, .none);
                try b.plain(l, .comp_norm, "attn.compressor.norm.weight", .bf16, &.{d.head_dim});
                try b.linear(l, .idx_wk, "attn.indexer.wk", d.head_dim, d.index_head_dim, .none);
                try b.plain(l, .idx_k_norm, "attn.indexer.k_norm.weight", .bf16, &.{d.index_head_dim});
            }
            try b.linear(l, .wq_b, "attn.wq_b", d.q_lora, d.heads * d.head_dim, .n);
            if (d.index_sources.has(l)) {
                try b.linear(l, .idx_wq_b, "attn.indexer.wq_b", d.q_lora, d.index_heads * d.index_head_dim, .none);
                const n = try b.name(l, "attn.indexer.weights_proj.weight", .{});
                const dims: []const usize = &.{ d.index_heads, d.hidden };
                try b.add(l, @backingInt(Role.idx_proj_h), try b.name(l, "attn.indexer.weights_proj_h", .{}), .f16, dims, .half, &.{try b.source(0, n, .f32, dims)}, null);
            }
            try b.plain(l, .sink, "attn.attn_sink", .f32, &.{d.heads});
            {
                const suh = try b.a.alloc(Source, d.o_groups);
                for (suh, 0..) |*s, g| s.* = try b.part(@intCast(g / (d.o_groups / 2)), try b.name(l, "attn.wo_a.slice.{d}", .{g}), out_k, d.o_lora, .none, .suh);
                try b.add(l, @backingInt(Role.wo_a_suh), try b.name(l, "attn.wo_a.suh", .{}), .f16, &.{d.heads * d.head_dim}, .join, suh, null);
            }
            for (0..d.o_groups) |g| try b.linear(l, .woA(g), try std.fmt.allocPrint(b.a, "attn.wo_a.slice.{d}", .{g}), out_k, d.o_lora, .none);
            try b.linear(l, .wo_b, "attn.wo_b", d.o_groups * d.o_lora, d.hidden, .k);
            try b.plain(l, .ffn_norm, "ffn_norm.weight", .bf16, &.{d.hidden});
            try b.plain(l, .hc_ffn_fn, "hc_ffn_fn", .f32, &.{ fn_rows, d.hc * d.hidden });
            try b.plain(l, .hc_ffn_scale, "hc_ffn_scale", .f32, &.{3});
            try b.plain(l, .hc_ffn_base, "hc_ffn_base", .f32, &.{fn_rows});
            try b.plain(l, .gate_w, "ffn.gate.weight", .f16, &.{ d.experts, d.hidden });
            try b.plain(l, .gate_b, "ffn.gate.bias", .f32, &.{d.experts});
            try b.linear(l, .shared_w1, "ffn.shared_experts.w1", d.hidden, d.expert_width, .n);
            try b.linear(l, .shared_w3, "ffn.shared_experts.w3", d.hidden, d.expert_width, .n);
            try b.linear(l, .shared_w2, "ffn.shared_experts.w2", d.expert_width, d.hidden, .k);
            if (d.engram_layers.has(l)) {
                try b.linear(l, .engram_wkv, "engram.wkv", d.engram_in, (d.hc + 1) * d.hidden, .k);
                const dims: []const usize = &.{ d.hc, d.hidden };
                const q = try b.source(0, try b.name(l, "engram.q_weight", .{}), .f32, dims);
                const k = try b.source(0, try b.name(l, "engram.k_weight", .{}), .f32, dims);
                try b.add(l, @backingInt(Role.engram_qk), try b.name(l, "engram.qk", .{}), .f32, dims, .product, &.{ q, k }, null);
            }
        }
        try b.plain(null, .norm, "norm.weight", .bf16, &.{d.hidden});
        try b.linear(null, .head, "head", d.hidden, d.vocab, .n);
        return b.out.items;
    }
};

/// Every tensor of the card file in its order, in arena `a`.
pub fn layout(a: std.mem.Allocator, d: Dims) ![]Spec {
    if (d.o_groups != 8) return error.UnsupportedShape;
    var b: Layout = .{ .a = a, .d = d };
    return b.run();
}

/// The trellis widths the card has kernels for, as int32 words a tile (4 K2).
pub fn wordsOk(words: usize) bool {
    return words == 4 * 8 or words == 4 * 10 or words == 4 * 12 or words == 4 * 16;
}
