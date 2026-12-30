//! fill.h's and fill_link.h's argument structs, launch shapes and limits in Zig, as glue.zig has a round's.
const glue = @import("glue.zig");
const fs = @import("fill_slab.zig");
const slab = @import("slab.zig");
const Grid = glue.Grid;

pub const rows_max = 1024;
pub const block = 256;
/// Rows of a gemm block.
const gemm_rows = 128;

pub const MixArgs = extern struct { x: u64 = 0, xo: u64 = 0, g: [2]u64 = @splat(0), post: u64 = 0, comb: u64 = 0, pre_in: u64 = 0, @"fn": u64 = 0, part: u64 = 0, out: u64 = 0, rows: i32 = 0, np: i32 = 0 };
pub const FinishArgs = extern struct { part: u64 = 0, scale: u64 = 0, base: u64 = 0, nw: u64 = 0, out: u64 = 0, pre_out: u64 = 0, post: u64 = 0, comb: u64 = 0, rot_s: [4]u64 = @splat(0), rot_o: [4]u64 = @splat(0), eps: f32 = 0, hc_eps: f32 = 0, rows: i32 = 0, iters: i32 = 0 };
pub const EngramRotArgs = extern struct { x: [2]u64 = @splat(0), suh: u64 = 0, xh: u64 = 0, rows: i32 = 0, pad0: i32 = 0 };
pub const CompressArgs = extern struct { kv: u64 = 0, gate: u64 = 0, lat: u64 = 0, raw_kv: u64 = 0, raw_gate: u64 = 0, start: i64 = 0, rows: i32 = 0, raw_rows: i32 = 0 };
pub const AttnArgs = extern struct {
    q: u64 = 0,
    win: u64 = 0,
    ring: u64 = 0,
    codes: u64 = 0,
    scales: u64 = 0,
    idx: u64 = 0,
    sink: u64 = 0,
    cos: u64 = 0,
    sin: u64 = 0,
    suh: u64 = 0,
    xh: u64 = 0,
    out: u64 = 0,
    start: i64 = 0,
    floor: i64 = 0,
    rows: i32 = 0,
    heads: i32 = 0,
    ring_size: i32 = 0,
    n_idx: i32 = 0,
    scale: f32 = 0,
    pad0: i32 = 0,
};
pub const RingArgs = extern struct { win: u64 = 0, ring: u64 = 0, start: i64 = 0, rows: i32 = 0, ring_size: i32 = 0 };

fn rowsOk(rows: i32) bool {
    return rows >= 1 and rows <= rows_max;
}
pub fn mixOk(a: *const MixArgs) bool {
    return rowsOk(a.rows) and a.np >= 0 and a.np <= 2 and a.@"fn" % 16 == 0 and (a.np < 1 or (a.g[0] != 0 and a.g[0] % 16 == 0)) and
        (a.np < 2 or (a.g[1] != 0 and a.g[1] % 16 == 0)) and (a.x | a.xo | a.out) % 8 == 0 and (a.post | a.comb | a.pre_in | a.part) % 4 == 0;
}
pub fn finishOk(a: *const FinishArgs) bool {
    for (a.rot_s, a.rot_o) |s, o| if (s % 8 != 0 or o % 2 != 0 or (s != 0 and o == 0)) return false;
    return rowsOk(a.rows) and a.iters >= 1 and (a.nw | a.out) % 8 == 0 and (a.part | a.scale | a.base | a.pre_out | a.post | a.comb) % 4 == 0;
}
pub fn engramRotOk(a: *const EngramRotArgs) bool {
    return rowsOk(a.rows) and a.x[0] != 0 and a.x[1] != 0 and (a.x[0] | a.x[1] | a.suh | a.xh) % 8 == 0;
}
pub fn compressOk(a: *const CompressArgs) bool {
    return rowsOk(a.rows) and @rem(a.rows, 2) == 0 and a.start >= 0 and @rem(a.start, 2) == 0 and a.raw_rows > 0 and (a.kv | a.gate | a.raw_kv | a.raw_gate) % 16 == 0 and a.lat % 8 == 0;
}
pub fn attnOk(a: *const AttnArgs) bool {
    return rowsOk(a.rows) and (a.heads == 32 or a.heads == 64) and a.n_idx >= 0 and a.n_idx <= 512 and a.ring_size >= 127 and a.start >= 0 and
        (a.q | a.win | a.ring) % 16 == 0 and (a.n_idx == 0 or a.codes % 16 == 0) and (a.suh | a.xh | a.out) % 8 == 0;
}
pub fn ringOk(a: *const RingArgs) bool {
    return rowsOk(a.rows) and a.ring_size >= 128 and a.ring_size <= 144 and a.start >= 0 and (a.win | a.ring) % 16 == 0;
}

fn grid1(x: i64) Grid {
    return .{ .x = @intCast(x), .y = 1, .z = 1, .threads = block };
}
pub fn mixGrid(rows: i32) Grid {
    return grid1(@as(i64, @divTrunc(rows + 7, 8)) * 10);
}
pub fn mix0Grid(rows: i32) Grid {
    return grid1(@as(i64, @divTrunc(rows + 7, 8)) * 40 + @as(i64, rows) * 5);
}
pub fn finishGrid(rows: i32) Grid {
    return grid1(rows);
}
pub fn engramRotGrid(rows: i32) Grid {
    return grid1(@as(i64, rows) * 6);
}
pub fn compressGrid(rows: i32) Grid {
    return grid1(@divTrunc(rows + 3, 4));
}
pub fn attnGrid(rows: i32, heads: i32) Grid {
    return .{ .x = @intCast(rows), .y = @intCast(@divTrunc(heads, 32)), .z = 1, .threads = block };
}
pub fn ringGrid(rows: i32) Grid {
    return grid1(@divTrunc(@min(rows, 144) + 3, 4));
}

fn wide(dt: glue.Dt) u64 {
    return if (dt == .f32) 16 else 8;
}

/// tf_ds_card_fill_gemm_add: w.K rows of a stored tensor of whole_k, w.T moved on by the caller.

/// grid ends as `refused` when a linear is outside the limits. The caller sets the folds on what it returns.
pub fn gemmAdd(a: *glue.GArgs, grid: *i32, m: i32, w: glue.Lin, whole_k: i32, xh: u64, ldx: i64, y: u64, ldy: i64, dt: glue.Dt) *glue.GLayer {
    const l = &a.l[@intCast(@min(a.n, glue.gmax - 1))];
    const stride: i64 = 32 * @as(i64, w.K2);
    const ok = grid.* >= 0 and a.n < glue.gmax and rowsOk(m) and (a.n == 0 or a.M == m) and w.K > 0 and @rem(w.K, 32) == 0 and w.K <= whole_k and w.N > 0 and @rem(w.N, 128) == 0 and
        w.T % 16 == 0 and xh % 16 == 0 and @rem(ldx, 8) == 0 and w.svh % 8 == 0 and y % wide(dt) == 0 and @rem(ldy, 4) == 0 and (a.n == 0 or a.l[0].stride_k == stride);
    a.M = m;
    l.xh = xh;
    l.T = w.T;
    l.svh = w.svh;
    l.y = y;
    l.ldx = ldx;
    l.ldy = ldy;
    l.y_dtype = @backingInt(dt);
    l.stride_k = stride;
    l.stride_nb = @as(i64, @divTrunc(whole_k, 16)) * stride;
    l.K = w.K;
    l.N = w.N;
    l.SK = 1;
    l.first = grid.*;
    grid.* = if (ok) grid.* + @divTrunc(w.N, 128) * @divTrunc(m + gemm_rows - 1, gemm_rows) else glue.refused;
    a.n += 1;
    return l;
}

/// tf_ds_card_fill_rot_add: glue.RArgs.add without decode's limit of rows.
pub fn rotAdd(a: *glue.RArgs, warps: *i32, m: i32, k: i32, x: u64, ldx: i64, dt: glue.Dt, suh: u64, xh: u64) void {
    const l = &a.l[@intCast(a.n)];
    a.n += 1;
    a.M = m;
    l.* = .{ .x = x, .suh = suh, .xh = xh, .ldx = ldx, .x_dtype = @backingInt(dt), .K = k, .first = warps.* };
    const good = rowsOk(m) and k > 0 and @rem(k, 128) == 0 and x % 16 == 0 and @rem(ldx, 4) == 0 and suh % 8 == 0 and xh % 8 == 0;
    warps.* = if (warps.* >= 0 and good) warps.* + m * @divTrunc(k, 128) else glue.refused;
}

// ---- fill_link.h ----

/// The chunk's words on the card.
pub const State = extern struct { failed: u32, err: u32, barrier: u32, pad0: u32, pass: [fs.max_parts][fs.layers + 1]u32, pad1: u32 };
pub const WaitArgs = extern struct { slab: u64 = 0, state: u64 = 0, pass: u64 = 0, wait_ns: u64 = 0, flag: u32 = 0, epoch: u32 = 0, fault: u32 = 0, pad0: u32 = 0 };

pub fn waitOk(a: *const WaitArgs) bool {
    return a.slab != 0 and a.slab % 4096 == 0 and a.state != 0 and a.state % 4 == 0 and a.pass % 4 == 0 and a.wait_ns != 0 and a.wait_ns <= 600_000_000_000 and
        a.flag >= fs.flags_off and a.flag < fs.Region.back.flagsOff() + slab.flag_group and a.flag % slab.flag_step == 0 and a.fault & 255 == @backingInt(slab.Why.timeout);
}
