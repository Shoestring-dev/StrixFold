//! kernels.py's indexer launches: the compressed keys' scores (a row a program in decode windows, row tiles in prompt
//! chunks), their top-k keys and tile maxima, the pool-only keys and the selection, each as its Python wrapper does.
const std = @import("std");
const gpu = @import("gpu");
const tri = @import("tri.zig");
const tri_aux = @import("tri_aux.zig");
const aot = gpu.aot;
const Tri = tri.Tri;
const u = tri.u;
const p = aot.ptr;

/// kernels.DECODE_ROWS (TF_DS_DECODE_ROWS unset): calls of at most this many rows take the row-invariant kernels.
pub const decode_rows = 16;
/// The score kernels' key tile: index_score's bn and TOPK_PRUNE_BN (the tile maxima's).
pub const tile = 64;
/// kernels.TOPK_FUSED_MAX (TF_DS_TOPK_FUSED_MAX unset): keys a row the fused selection takes at most.
pub const topk_fused_max = 4096;
/// kernels.IDX_RB with IDX_TREE on (TF_DS_IDX_TREE / TF_DS_IDX_RB unset): prompt chunks' scores one row a program.
const idx_rb = 1;
/// What topk_select_pruned's `every` holds in each row: a visible count past every tile position.
pub const every_vis: i64 = 1 << 40;

fn ci(name: []const u8, v: usize) aot.Const {
    return aot.ci(name, @intCast(v));
}

fn cb(name: []const u8, v: bool) aot.Const {
    return aot.ci(name, @intFromBool(v));
}

fn int(name: []const u8, v: usize) aot.Arg {
    return aot.int(name, @intCast(v));
}

/// kernels._pow2.
fn pow2(n: usize) bool {
    return n > 0 and n & (n - 1) == 0;
}

/// index_score's k: the indexer's keys, a packed FP4 pair (codes u8 [N, ID/2], E8M0 scales u8 [N, ID/32]) or bf16 [N, ID].
pub const IndexK = union(enum) {
    fp4: struct { codes: u64, scales: u64 },
    bf16: u64,

    fn ty(k: IndexK) []const u8 {
        return if (k == .fp4) "*u8" else "*bf16";
    }

    fn codes(k: IndexK) u64 {
        return switch (k) {
            .fp4 => |f| f.codes,
            .bf16 => |a| a,
        };
    }

    fn scales(k: IndexK) u64 {
        return switch (k) {
            .fp4 => |f| f.scales,
            .bf16 => |a| a,
        };
    }
};

/// index_keys' cand: the candidate pool's block mask (bool [R, >= cdiv(n, cand_block)], read as u8) and its row stride.
pub const Cand = struct { mask: u64, stride: usize };

/// index_score: q [R, IH, ID], k, w [R, IH], vis [R] -> out [R, n] fp32 scores; `keys`: int64 keys; `tmax`: tile maxima.
pub fn indexScore(t: Tri, q: u64, k: IndexK, w: u64, vis: u64, n: usize, out: u64, base: ?u64, keys: bool, tmax: ?u64, rowwise: bool, rows: usize, ih: usize, id: usize) !void {
    const nt = tri.cdiv(n, tile);
    if (t.aux) |x| if (x.index) |f| if (base == null and !rowwise and k == .fp4 and ih == tri_aux.index_heads and id == tri_aux.index_dim) {
        // aux.index_rows: the same scores (or keys and tile maxima) a row, whatever the row count
        const flags = @as(i32, @intFromBool(keys)) | @as(i32, @intFromBool(keys and tmax != null)) << 1;
        return t.runHip("aux.index_rows", f, tri_aux.indexGrid(rows, nt), tri_aux.IndexArgs{
            .q = q,
            .k = k.codes(),
            .ks = k.scales(),
            .w = w,
            .vis = vis,
            .out = out,
            .tmax = tmax orelse out,
            .rows = @intCast(rows),
            .n = @intCast(n),
            .nt = @intCast(nt),
            .flags = flags,
        });
    };
    const ot: []const u8 = if (keys) "*i64" else "*fp32";
    // tmax [R, cdiv(n, 64)] int64 (its maxima only with keys); without it the kernel gets out there
    const tm = p("TMAX", if (tmax != null) "*i64" else ot, tmax orelse out);
    if (rows <= tri.decode_rows or rowwise) {
        // base [R]: each row's first pool row (concurrent rounds); vis stands in for it and for the candidate mask
        // HAS_CAND, CB and DEAD_PAD at the kernel's defaults (index_score passes none of them)
        // SKIP_DEAD: switch "tile_skip" (served on), a tile wholly at or past vis skips its dots
        return t.run("_index_score", .{ u(rows), nt, 1 }, &.{
            p("Q", "*bf16", q),     p("K", k.ty(), k.codes()), p("KS", k.ty(), k.scales()), p("Wt", "*bf16", w),
            p("VIS", "*i64", vis),  p("OUT", ot, out),         int("n", n),                 p("KB", "*i64", base orelse vis),
            p("CAND", "*i64", vis), int("cs", 0),              tm,                          int("nt", nt),
        }, &.{
            ci("IH", ih),          ci("ID", id), ci("BN", tile),   cb("PACKED", k == .fp4),               cb("HAS_BASE", base != null), t.pdlConst(),
            cb("HAS_CAND", false), ci("CB", 8),  cb("KEYS", keys), cb("HAS_TMAX", tmax != null and keys), cb("SKIP_DEAD", true),        cb("DEAD_PAD", false),
        });
    }
    std.debug.assert(base == null);
    try t.run("_index_score_rows", .{ tri.cdiv(rows, idx_rb), nt, 1 }, &.{
        p("Q", "*bf16", q),    p("K", k.ty(), k.codes()), p("KS", k.ty(), k.scales()), p("Wt", "*bf16", w),
        p("VIS", "*i64", vis), p("OUT", ot, out),         int("n", n),                 int("rows", rows),
        tm,                    int("nt", nt),
    }, &.{
        ci("IH", ih),     ci("ID", id),                          ci("BN", tile),   ci("RB", idx_rb), cb("PACKED", k == .fp4),
        cb("KEYS", keys), cb("HAS_TMAX", tmax != null and keys), cb("TREE", true),
    });
}

/// index_keys: index_score's int64 keys (decode windows), apply_candidates' mask folded in; pruned_k: topk_select_pruned's k.
pub fn indexKeys(t: Tri, q: u64, k: IndexK, w: u64, vis: u64, n: usize, base: ?u64, cand: ?Cand, cand_block: usize, tmax: ?u64, pruned_k: usize, out: u64, rows: usize, ih: usize, id: usize) !void {
    std.debug.assert(rows <= tri.decode_rows);
    const nt = tri.cdiv(n, tile);
    // switch "tile_skip" (served on): dead tiles skip their dots, and write no keys when only the pruned selection reads
    const skip = true;
    // the mask as u8 (cand.view(torch.uint8)), its row stride; without one vis stands in, stride 0
    const cv = if (cand) |m| p("CAND", "*u8", m.mask) else p("CAND", "*i64", vis);
    const cs: usize = if (cand) |m| m.stride else 0;
    try t.run("_index_score", .{ u(rows), nt, 1 }, &.{
        p("Q", "*bf16", q),    p("K", k.ty(), k.codes()), p("KS", k.ty(), k.scales()),        p("Wt", "*bf16", w),
        p("VIS", "*i64", vis), p("OUT", "*i64", out),     int("n", n),                        p("KB", "*i64", base orelse vis),
        cv,                    int("cs", cs),             p("TMAX", "*i64", tmax orelse out), int("nt", nt),
    }, &.{
        ci("IH", ih),                 ci("ID", id),         ci("BN", tile),   cb("PACKED", k == .fp4),      cb("HAS_BASE", base != null), t.pdlConst(),
        cb("HAS_CAND", cand != null), ci("CB", cand_block), cb("KEYS", true), cb("HAS_TMAX", tmax != null), cb("SKIP_DEAD", skip),        cb("DEAD_PAD", skip and tmax != null and prunes(n, pruned_k)),
    });
}

/// index_keys_cand: the keys of the pool's blocks only, cblk [R, nblk] i32 (-1: none; row stride cbs) -> out [R, nblk * CB].
pub fn indexKeysCand(t: Tri, q: u64, k: IndexK, w: u64, vis: u64, n: usize, cblk: u64, cbs: usize, nblk: usize, cand_block: usize, base: ?u64, out: u64, rows: usize, ih: usize, id: usize) !void {
    std.debug.assert(rows <= tri.decode_rows);
    const nout = nblk * cand_block;
    try t.run("_index_score_cand", .{ u(rows), tri.cdiv(nout, tile), 1 }, &.{
        p("Q", "*bf16", q),               p("K", k.ty(), k.codes()), p("KS", k.ty(), k.scales()), p("Wt", "*bf16", w),
        p("VIS", "*i64", vis),            p("OUT", "*i64", out),     int("n", n),                 int("nout", nout),
        p("KB", "*i64", base orelse vis), p("CBLK", "*i32", cblk),   int("cbs", cbs),
    }, &.{ ci("IH", ih), ci("ID", id), ci("BN", tile), cb("PACKED", k == .fp4), cb("HAS_BASE", base != null), ci("CB", cand_block), t.pdlConst() });
}

/// torch's top-k, topk_select's one step that is no Triton launch: keys.topk(k, sorted=False).values into top [R, k] int64.
pub const TopK = struct {
    top: u64,
    ctx: ?*anyopaque = null,
    run: *const fn (ctx: ?*anyopaque, t: Tri, keys: u64, ks: usize, rows: usize, n: usize, k: usize, top: u64) anyerror!void,
    /// TF_DS_INDEX_TILE_SELECT, decode rounds only: topkSelectPruned picks its tiles with this top-k where tileTakes.
    tiles: bool = false,
};

/// topk_select: keys int64 [R, n] (row stride ks) -> out [R, k] int64, the k largest keys' indices sorted, -1 past vis[r].
pub fn topkSelect(t: Tri, keys: u64, ks: usize, k: usize, vis: u64, out: u64, top: TopK, rows: usize, n: usize) !void {
    // switch "topk_fused" (served on): one launch a row for power-of-two k <= n <= TOPK_FUSED_MAX, contiguous int64 keys
    if (pow2(n) and pow2(k) and k <= n and n <= topk_fused_max and (ks == n or rows <= 1)) {
        return t.run("_topk_sel", .{ u(rows), 1, 1 }, &.{ p("KEYS", "*i64", keys), p("VIS", "*i64", vis), p("OUT", "*i64", out) }, &.{ ci("N", n), ci("KK", k), t.pdlConst() });
    }
    return topkRunFinish(t, keys, ks, k, vis, out, top, rows, n);
}

/// topk_select's other form, at any n: torch's top-k into top.top [R, k], then its ids sorted, -1 past vis[r].
fn topkRunFinish(t: Tri, keys: u64, ks: usize, k: usize, vis: u64, out: u64, top: TopK, rows: usize, n: usize) !void {
    try top.run(top.ctx, t, keys, ks, rows, n, k, top.top);
    try t.run("_topk_finish", .{ u(rows), 1, 1 }, &.{ p("TOP", "*i64", top.top), p("VIS", "*i64", vis), p("OUT", "*i64", out) }, &.{ ci("KK", k), t.pdlConst() });
}

/// prunes: topk_select_pruned searches tiles for rows of n keys (more than TOPK_FUSED_MAX keys and more than k tiles).
pub fn prunes(n: usize, k: usize) bool {
    // switch "topk_prune" (served on)
    return k > 0 and n > topk_fused_max and tri.cdiv(n, tile) > k;
}

/// The least tiles whose selection TF_DS_INDEX_TILE_SELECT moves off _topk_sel, a full sort; fewer were not measured.
pub const tile_select_min = 2048;

/// Whether TF_DS_INDEX_TILE_SELECT changes a pruned row's tile selection: other counts take the top-k anyway.
pub fn tileTakes(n: usize, k: usize) bool {
    const nt = tri.cdiv(n, tile);
    return prunes(n, k) and pow2(k) and pow2(nt) and nt >= tile_select_min and nt <= topk_fused_max;
}

/// topk_select_pruned's buffers: tpos [R, k], cand [R, k * 64], every [>= R] all every_vis (constant: filled once).
pub const PrunedBufs = struct { tpos: u64, cand: u64, every: u64 };

/// topk_select_pruned: topk_select(keys, k, vis) from the k 64-key tiles whose maxima tmax [R, cdiv(n, 64)] are largest.
pub fn topkSelectPruned(t: Tri, keys: u64, ks: usize, tmax: u64, k: usize, vis: u64, out: u64, bufs: PrunedBufs, top: TopK, rows: usize, n: usize) !void {
    // kernels.py also falls back to topk_select when keys.stride(1) != 1: every caller's keys have unit column stride
    if (!prunes(n, k)) return topkSelect(t, keys, ks, k, vis, out, top, rows, n);
    const nt = tri.cdiv(n, tile);
    // both forms pick the same set (live maxima are unique keys) and store it ascending, a dead tile as 0xffffffff
    if (top.tiles and tileTakes(n, k)) {
        try topkRunFinish(t, tmax, nt, k, bufs.every, bufs.tpos, top, rows, nt);
    } else try topkSelect(t, tmax, nt, k, bufs.every, bufs.tpos, top, rows, nt);
    if (t.aux) |x| if (x.topk_i64_tiles) |f| if (k <= tri_aux.topk_tiles_max_k) {
        const a: tri_aux.TopkTilesArgs = .{ .keys = keys, .tpos = bufs.tpos, .vis = vis, .out = out, .ks = @intCast(ks), .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k) };
        return t.runHipBlock("aux.topk_i64_tiles", f, .{ u(rows), 1, 1 }, tri_aux.topk_tiles_block, a);
    };
    try t.run("_gather_tiles", .{ u(rows), u(k), 1 }, &.{
        p("KEYS", "*i64", keys), p("TPOS", "*i64", bufs.tpos), p("OUT", "*i64", bufs.cand), int("n", n), int("ks", ks),
    }, &.{ ci("BN", tile), ci("KK", k), t.pdlConst() });
    try topkSelect(t, bufs.cand, k * tile, k, vis, out, top, rows, k * tile);
}

/// A row's cut for a selection split by keys, on a tile's edge: rank 0 scores columns [0, cut), rank 1 [cut, vis).
pub fn keySplitCut(vis: i64) i64 {
    return @divTrunc(vis + 2 * tile - 1, 2 * tile) * tile;
}

/// Rank 0's or rank 1's visible keys of that row: a row that ends inside its first tile leaves rank 1 none.
pub fn keySplitVis(vis: i64, cut: i64, rank: usize) i64 {
    return if (rank == 0) @min(vis, cut) else @max(vis - cut, 0);
}

/// Whether halves of n keys can select by topkKeysPruned and topkMerge: the kernels are there and the row prunes.
pub fn keySplitTakes(t: Tri, n: usize, k: usize) bool {
    const x = t.aux orelse return false;
    return x.topk_keys_tiles != null and x.topk_merge != null and k == tri_aux.topk_tiles_max_k and prunes(n, k);
}

/// topkSelectPruned over a rank's half, but the k best keys, int64 [R, k]: ascending columns, INT64_MIN past the live.
pub fn topkKeysPruned(t: Tri, keys: u64, ks: usize, tmax: u64, k: usize, out: u64, bufs: PrunedBufs, top: TopK, rows: usize, n: usize) !void {
    if (!keySplitTakes(t, n, k)) return error.NoKeySplitKernels;
    const nt = tri.cdiv(n, tile);
    try topkSelect(t, tmax, nt, k, bufs.every, bufs.tpos, top, rows, nt);
    try topkKeysTiles(t, keys, ks, k, out, bufs, rows, n);
}

/// The k best keys of the tiles in bufs.tpos.
pub fn topkKeysTiles(t: Tri, keys: u64, ks: usize, k: usize, out: u64, bufs: PrunedBufs, rows: usize, n: usize) !void {
    const f = (t.aux orelse return error.NoKeySplitKernels).topk_keys_tiles orelse return error.NoKeySplitKernels;
    const a: tri_aux.TopkTilesArgs = .{ .keys = keys, .tpos = bufs.tpos, .vis = 0, .out = out, .ks = @intCast(ks), .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k) };
    try t.runHipBlock("aux.topk_keys_tiles", f, .{ u(rows), 1, 1 }, tri_aux.topk_tiles_block, a);
}

/// Both halves' lists (topkKeysPruned's) into the whole row's ids; hi's columns move up by cut [R] here only.
pub fn topkMerge(t: Tri, lo: u64, hi: u64, cut: u64, vis: u64, k: usize, out: u64, rows: usize) !void {
    const f = (t.aux orelse return error.NoKeySplitKernels).topk_merge orelse return error.NoKeySplitKernels;
    std.debug.assert(k <= tri_aux.topk_tiles_max_k);
    const a: tri_aux.TopkMergeArgs = .{ .lo = lo, .hi = hi, .cut = cut, .vis = vis, .out = out, .rows = @intCast(rows), .k = @intCast(k) };
    try t.runHipBlock("aux.topk_merge", f, .{ u(rows), 1, 1 }, tri_aux.topk_tiles_block, a);
}

/// score_keys: fp32 scores [R, n] (contiguous) -> out [R, n] int64 keys; tmax: each 64-key tile's largest [R, cdiv(n, 64)].
pub fn scoreKeys(t: Tri, score: u64, tmax: ?u64, out: u64, rows: usize, n: usize) !void {
    try t.run("_score_keys", .{ u(rows), tri.cdiv(n, 1024), 1 }, &.{
        p("S", "*fp32", score), p("OUT", "*i64", out), int("n", n), p("TMAX", "*i64", tmax orelse out), int("nt", tri.cdiv(n, tile)),
    }, &.{ ci("BN", 1024), cb("HAS_TMAX", tmax != null), ci("TB", tile), t.pdlConst() });
}

// -- conformance with the recorded launches ----------------------------------------------------------------------

const Case = tri.Case;

/// config.json's index_topk: rounds.py's k (and index_keys' pruned_k) is min(index_topk, n).
const index_topk = 512;

/// The recorded key cache: FP4 codes [N, ID/2] with their scales, or bf16 rows [N, ID].
fn caseK(c: Case) IndexK {
    if (2 * c.dim("K", 1) == c.dim("Q", 2)) return .{ .fp4 = .{ .codes = c.ptr("K"), .scales = c.ptr("KS") } };
    return .{ .bf16 = c.ptr("K") };
}

/// A launch of a decode round (rounds.py passes the pool's per-row bases), not of the prompt forward (attention_k: none).
fn inRound(c: Case) bool {
    return std.mem.startsWith(u8, c.v.get("phase").?.string, "round:");
}

/// A recorded int argument, passed or folded by Triton (the value 1) into a constexpr.
fn num(c: Case, name: []const u8) usize {
    return @intCast(if (c.hasConst(name)) c.constInt(name) else c.int(name));
}

/// The tests' torch top-k: nothing (no Triton launch to check).
fn noTopK(_: ?*anyopaque, _: Tri, _: u64, _: usize, _: usize, _: usize, _: usize, _: u64) anyerror!void {}

test "index_score and index_keys launch _index_score as recorded" {
    try tri.conform("_index_score", struct {
        fn call(t: Tri, c: Case) !void {
            const rows = c.dim("Q", 0);
            const n = c.dim("OUT", 1);
            const keys = c.constInt("KEYS") != 0;
            const tmax: ?u64 = if (c.constInt("HAS_TMAX") != 0) c.ptr("TMAX") else null;
            const base: ?u64 = if (inRound(c)) c.ptr("KB") else null;
            if (keys and inRound(c)) {
                // rounds.py's index_keys: a pool mask is [R, blocks] (vis [R] stands in without one)
                const cand: ?Cand = if (c.rank("CAND") == 2) .{ .mask = c.ptr("CAND"), .stride = c.stride("CAND", 0) } else null;
                return indexKeys(t, c.ptr("Q"), caseK(c), c.ptr("Wt"), c.ptr("VIS"), n, base, cand, @intCast(c.constInt("CB")), tmax, @min(index_topk, n), c.ptr("OUT"), rows, c.dim("Q", 1), c.dim("Q", 2));
            }
            try indexScore(t, c.ptr("Q"), caseK(c), c.ptr("Wt"), c.ptr("VIS"), n, c.ptr("OUT"), base, keys, tmax, false, rows, c.dim("Q", 1), c.dim("Q", 2));
        }
    }.call);
}

test "index_score (prompt chunks) launches _index_score_rows as recorded" {
    try tri.conform("_index_score_rows", struct {
        fn call(t: Tri, c: Case) !void {
            const tmax: ?u64 = if (c.constInt("HAS_TMAX") != 0) c.ptr("TMAX") else null;
            try indexScore(t, c.ptr("Q"), caseK(c), c.ptr("Wt"), c.ptr("VIS"), c.dim("OUT", 1), c.ptr("OUT"), null, c.constInt("KEYS") != 0, tmax, false, c.dim("Q", 0), c.dim("Q", 1), c.dim("Q", 2));
        }
    }.call);
}

test "index_keys_cand launches _index_score_cand as recorded" {
    try tri.conform("_index_score_cand", struct {
        fn call(t: Tri, c: Case) !void {
            const base: ?u64 = if (inRound(c)) c.ptr("KB") else null;
            try indexKeysCand(t, c.ptr("Q"), caseK(c), c.ptr("Wt"), c.ptr("VIS"), num(c, "n"), c.ptr("CBLK"), c.stride("CBLK", 0), c.dim("CBLK", 1), @intCast(c.constInt("CB")), base, c.ptr("OUT"), c.dim("Q", 0), c.dim("Q", 1), c.dim("Q", 2));
        }
    }.call);
}

test "topk_select (fused) launches _topk_sel as recorded" {
    try tri.conform("_topk_sel", struct {
        fn call(t: Tri, c: Case) !void {
            const top: TopK = .{ .top = 0x7e00_0000_0000, .run = noTopK };
            try topkSelect(t, c.ptr("KEYS"), c.stride("KEYS", 0), c.dim("OUT", 1), c.ptr("VIS"), c.ptr("OUT"), top, c.dim("KEYS", 0), c.dim("KEYS", 1));
        }
    }.call);
}

test "topk_select (torch's top-k) launches _topk_finish as recorded" {
    try tri.conform("_topk_finish", struct {
        fn call(t: Tri, c: Case) !void {
            // the keys are not in the launch (torch's top-k read them): a width past the fused selection's stands in
            const n = 2 * topk_fused_max;
            const top: TopK = .{ .top = c.ptr("TOP"), .run = noTopK };
            try topkSelect(t, 0x7e00_0000_0000, n, c.dim("TOP", 1), c.ptr("VIS"), c.ptr("OUT"), top, c.dim("TOP", 0), n);
        }
    }.call);
}

test "topk_select_pruned launches _gather_tiles as recorded" {
    try tri.conform("_gather_tiles", struct {
        fn call(t: Tri, c: Case) !void {
            const bufs: PrunedBufs = .{ .tpos = c.ptr("TPOS"), .cand = c.ptr("OUT"), .every = 0x7e00_0000_0000 };
            const top: TopK = .{ .top = 0x7e00_0000_0100, .run = noTopK };
            try topkSelectPruned(t, c.ptr("KEYS"), c.stride("KEYS", 0), 0x7e00_0000_0200, c.dim("TPOS", 1), 0x7e00_0000_0300, 0x7e00_0000_0400, bufs, top, c.dim("KEYS", 0), c.dim("KEYS", 1));
        }
    }.call);
}

test "TF_DS_INDEX_TILE_SELECT: 2,048 and 4,096 tiles leave _topk_sel, with the 8,192-tile launches' arguments; the rest stays" {
    const F = struct {
        var calls: [4][7]u64 = undefined;
        var n: usize = 0;
        fn run(_: ?*anyopaque, _: Tri, keys: u64, ks: usize, rows: usize, nk: usize, k: usize, top: u64) anyerror!void {
            calls[n] = .{ keys, ks, rows, nk, k, top, 0 };
            n += 1;
        }
    };
    const f: gpu.Function = undefined; // a logging Tri launches nothing
    const bufs: PrunedBufs = .{ .tpos = 0x1000, .cand = 0x2000, .every = 0x3000 };
    // the keys a row at each context: 64K, 128K, 256K, 512K, and the cap that is no power of two (ratios 1 and 2)
    for ([_]usize{ 4096, 32768, 65536, 131072, 262144, 524288, 524264, 1048527 }) |n| for ([_]bool{ false, true }) |fused| for (1..17) |rows| {
        const aux: tri_aux.Aux = .{ .topk_i64_tiles = if (fused) f else null };
        var logs: [2]tri.Log = undefined;
        var got: [2][4][7]u64 = undefined;
        var ns: [2]usize = undefined;
        for (&logs, [_]bool{ false, true }, 0..) |*l, on, i| {
            l.* = .{ .gpa = std.testing.allocator };
            F.n = 0;
            const t: Tri = .{ .log = l, .aux = &aux };
            try topkSelectPruned(t, 0x4000, n, 0x5000, 512, 0x6000, 0x7000, bufs, .{ .top = 0x8000, .run = F.run, .tiles = on }, rows, n);
            got[i] = F.calls;
            ns[i] = F.n;
        }
        defer for (&logs) |*l| l.deinit();
        const off = logs[0].items.items;
        const on = logs[1].items.items;
        const takes = n == 131072 or n == 262144;
        try std.testing.expectEqual(takes, tileTakes(n, 512));
        try std.testing.expectEqual(off.len, on.len);
        try std.testing.expectEqual(ns[0] + @intFromBool(takes), ns[1]);
        const nt = tri.cdiv(n, tile);
        if (takes) {
            try std.testing.expectEqualStrings("_topk_sel", off[0].name);
            try std.testing.expectEqualStrings("_topk_finish", on[0].name);
            try std.testing.expectEqual([7]u64{ 0x5000, nt, rows, nt, 512, 0x8000, 0 }, got[1][0]);
            // the launch a wider row's selection makes already: the same variant
            var wide: tri.Log = .{ .gpa = std.testing.allocator };
            defer wide.deinit();
            try topkSelectPruned(.{ .log = &wide, .aux = &aux }, 0x4000, 524288, 0x5000, 512, 0x6000, 0x7000, bufs, .{ .top = 0x8000, .run = F.run }, rows, 524288);
            try std.testing.expectEqualDeep(wide.items.items[0].args, on[0].args);
            try std.testing.expectEqualDeep(wide.items.items[0].consts, on[0].consts);
            try std.testing.expectEqual(wide.items.items[0].grid, on[0].grid);
        }
        // everything else launches as before
        for (off[@intFromBool(takes)..], on[@intFromBool(takes)..]) |a, b| {
            try std.testing.expectEqualStrings(a.name, b.name);
            try std.testing.expectEqual(a.grid, b.grid);
            try std.testing.expectEqualDeep(a.args, b.args);
        }
    };
}

test "a row's cut for a selection split by keys: a tile's edge, both halves within half a bucket, every key once" {
    for ([_]i64{ 131072, 262144, 524288 }) |n| {
        var v: i64 = 0;
        while (v <= n) : (v += if (v < 2000 or v > n - 2000 or @abs(v - @divExact(n, 2)) < 2000) 1 else 997) {
            const cut = keySplitCut(v);
            const lo = keySplitVis(v, cut, 0);
            const hi = keySplitVis(v, cut, 1);
            try std.testing.expect(@mod(cut, tile) == 0 and cut >= 0 and cut <= @divExact(n, 2) and lo >= 0 and hi >= 0 and hi <= @divExact(n, 2));
            try std.testing.expect(lo + hi == v and (hi == 0 or lo == cut) and lo - hi <= 2 * tile);
        }
    }
}

test "topkKeysPruned and topkMerge: topkSelectPruned's tile choice at the half's width, then the two kernels; refused without them" {
    const F = struct {
        fn run(_: ?*anyopaque, _: Tri, _: u64, _: usize, _: usize, _: usize, _: usize, _: u64) anyerror!void {}
    };
    const f: gpu.Function = undefined; // a logging Tri launches nothing
    const aux: tri_aux.Aux = .{ .topk_i64_tiles = f, .topk_keys_tiles = f, .topk_merge = f };
    const bufs: PrunedBufs = .{ .tpos = 0x1000, .cand = 0, .every = 0x3000 };
    for ([_]usize{ 65536, 131072, 262144 }) |h| for (1..17) |rows| {
        var logs: [2]tri.Log = .{ .{ .gpa = std.testing.allocator }, .{ .gpa = std.testing.allocator } };
        defer for (&logs) |*l| l.deinit();
        const top: TopK = .{ .top = 0x8000, .run = F.run };
        const t: Tri = .{ .log = &logs[0], .aux = &aux };
        try std.testing.expect(keySplitTakes(t, h, 512));
        try topkKeysPruned(t, 0x4000, h, 0x5000, 512, 0x7000, bufs, top, rows, h);
        try topkMerge(t, 0x7000, 0x9000, 0xa000, 0xb000, 512, 0xc000, rows);
        try topkSelectPruned(.{ .log = &logs[1], .aux = &aux }, 0x4000, h, 0x5000, 512, 0x6000, 0x7000, bufs, top, rows, h);
        const a = logs[0].items.items;
        const b = logs[1].items.items;
        try std.testing.expect(a.len == 3 and b.len == 2);
        try std.testing.expectEqualStrings(b[0].name, a[0].name);
        try std.testing.expectEqualDeep(b[0].args, a[0].args);
        try std.testing.expectEqualStrings("aux.topk_keys_tiles", a[1].name);
        try std.testing.expectEqual([3]u32{ @intCast(rows), 1, 1 }, a[1].grid);
        var want = logs[1].hipArgs(tri_aux.TopkTilesArgs, 1);
        want.vis = 0;
        try std.testing.expectEqual(want, logs[0].hipArgs(tri_aux.TopkTilesArgs, 1));
        try std.testing.expectEqualStrings("aux.topk_merge", a[2].name);
        try std.testing.expectEqual(tri_aux.TopkMergeArgs{ .lo = 0x7000, .hi = 0x9000, .cut = 0xa000, .vis = 0xb000, .out = 0xc000, .rows = @intCast(rows), .k = 512 }, logs[0].hipArgs(tri_aux.TopkMergeArgs, 2));
    };
    // rows whose halves do not prune, another k, a kit without the kernels
    const t: Tri = .{ .aux = &aux };
    try std.testing.expect(!keySplitTakes(t, 32768, 512) and !keySplitTakes(t, 65536, 256));
    const old: tri_aux.Aux = .{ .topk_i64_tiles = f };
    try std.testing.expect(!keySplitTakes(.{ .aux = &old }, 65536, 512));
    try std.testing.expectError(error.NoKeySplitKernels, topkKeysPruned(.{ .aux = &old }, 0x4000, 65536, 0x5000, 512, 0x7000, bufs, .{ .top = 0x8000, .run = F.run }, 4, 65536));
    try std.testing.expectError(error.NoKeySplitKernels, topkMerge(.{ .aux = &old }, 0x7000, 0x9000, 0xa000, 0xb000, 512, 0xc000, 4));
}

test "score_keys launches _score_keys as recorded" {
    try tri.conform("_score_keys", struct {
        fn call(t: Tri, c: Case) !void {
            const tmax: ?u64 = if (c.constInt("HAS_TMAX") != 0) c.ptr("TMAX") else null;
            try scoreKeys(t, c.ptr("S"), tmax, c.ptr("OUT"), c.dim("S", 0), c.dim("S", 1));
        }
    }.call);
}

test "aux.index_rows takes the scores without a base at any row count, and leaves the rest to Triton" {
    var log: tri.Log = .{ .gpa = std.testing.allocator };
    defer log.deinit();
    const f: gpu.Function = undefined; // a logging Tri launches nothing
    const aux: tri_aux.Aux = .{ .index = f };
    const t: Tri = .{ .log = &log, .aux = &aux };
    const k: IndexK = .{ .fp4 = .{ .codes = 0x200, .scales = 0x300 } };
    // a prompt chunk's keys and tile maxima; a small chunk's scores
    try indexScore(t, 0x100, k, 0x400, 0x500, 8192, 0x600, null, true, 0x700, false, 2048, 32, 128);
    try indexScore(t, 0x100, k, 0x400, 0x500, 300, 0x600, null, false, null, false, 4, 32, 128);
    // a round's (a base), bf16 keys, other head shapes: Triton
    try indexScore(t, 0x100, k, 0x400, 0x500, 300, 0x600, 0x800, false, null, false, 4, 32, 128);
    try indexScore(t, 0x100, .{ .bf16 = 0x200 }, 0x400, 0x500, 8192, 0x600, null, true, 0x700, false, 2048, 32, 128);
    try indexScore(t, 0x100, k, 0x400, 0x500, 8192, 0x600, null, true, 0x700, false, 2048, 64, 128);
    const it = log.items.items;
    try std.testing.expectEqual(@as(usize, 5), it.len);
    try std.testing.expectEqualStrings("aux.index_rows", it[0].name);
    try std.testing.expectEqual(tri_aux.indexGrid(2048, 128), it[0].grid);
    const a = log.hipArgs(tri_aux.IndexArgs, 0);
    try std.testing.expect(a.flags == 3 and a.tmax == 0x700 and a.n == 8192 and a.nt == 128 and a.rows == 2048 and a.k == 0x200 and a.ks == 0x300);
    try std.testing.expectEqualStrings("aux.index_rows", it[1].name);
    const b = log.hipArgs(tri_aux.IndexArgs, 1);
    try std.testing.expect(b.flags == 0 and b.tmax == 0x600 and b.nt == 5);
    try std.testing.expectEqualStrings("_index_score", it[2].name);
    try std.testing.expectEqualStrings("_index_score_rows", it[3].name);
    try std.testing.expectEqualStrings("_index_score_rows", it[4].name);
}
