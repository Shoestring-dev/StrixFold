//! tf-dsv41-hip-route-test --kit DIR [--receipt PATH]: the HIP MoE router (aux.route_parts) against the Triton
//! _route_parts (kc > 0) and _route (kc == 0) it replaces, on the GPU: the same inputs through the engine's own wrapper
//! (tri_norm.route) both ways, picks and weights bit for bit over the engine's call sites and row counts, real-like
//! logits, extremes, exact ties and bf16-representable values. Run under the GPU lock
//! (tools/dsv41-hip/run_gpu_tests.sh). Exit code 0 only when every case matches.
//!
//! The kit this runs against folds w-tri's Triton kit in (-Dhip-triton-kit), so the Triton launches are the served
//! build's own variants (the kit is strict: a launch whose variant the kit lacks refuses to run).

const std = @import("std");
const gpu = @import("gpu");
const dsv41 = @import("dsv41");
const tri = dsv41.tri;
const tri_norm = dsv41.tri_norm;
const tri_aux = dsv41.tri_aux;
const hip_load = dsv41.hip_load;

const Fail = error{CheckFailed};

const Receipt = struct {
    gpa: std.mem.Allocator,
    checks: std.ArrayList(u8) = .empty,
    passed: u32 = 0,
    failed: u32 = 0,
    detail: [4096]u8 = undefined,
    detail_len: usize = 0,

    fn note(r: *Receipt, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(r.detail[r.detail_len..], fmt, args) catch return;
        r.detail_len += s.len;
    }

    fn expect(r: *Receipt, ok: bool, comptime fmt: []const u8, args: anytype) Fail!void {
        if (ok) return;
        r.note(" FAILED: " ++ fmt, args);
        return error.CheckFailed;
    }

    fn run(r: *Receipt, name: []const u8, comptime f: anytype, ctx: anytype) !void {
        r.detail_len = 0;
        const ok = if (f(r, ctx)) |_| true else |e| blk: {
            if (e != error.CheckFailed) r.note(" error {s}", .{@errorName(e)});
            break :blk false;
        };
        if (ok) r.passed += 1 else r.failed += 1;
        if (!ok and r.failed <= 3) std.debug.print("FAIL {s}: {s}\n", .{ name, r.detail[0..r.detail_len] });
        const sep: []const u8 = if (r.checks.items.len == 0) "" else ",\n";
        try r.checks.appendSlice(r.gpa, try std.fmt.allocPrint(r.gpa, "{s}    {{\"name\": \"{s}\", \"ok\": {}, \"detail\": \"", .{ sep, name, ok }));
        for (r.detail[0..r.detail_len]) |c| {
            if (c == '"' or c == '\\') try r.checks.append(r.gpa, '\\');
            try r.checks.append(r.gpa, if (c < 0x20) ' ' else c);
        }
        try r.checks.appendSlice(r.gpa, "\"}");
    }
};

/// splitmix64
fn mix(x0: u64) u64 {
    var x = x0 +% 0x9E3779B97F4A7C15;
    x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
    x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

fn bits(x: f32) u32 {
    return @bitCast(x);
}

const Rng = struct {
    s: u64,
    fn next(r: *Rng) u32 {
        r.s = mix(r.s);
        return @truncate(r.s >> 32);
    }
    /// [0, 1), 24 bits
    fn unit(r: *Rng) f32 {
        return @as(f32, @floatFromInt(r.next() >> 8)) * (1.0 / 16777216.0);
    }
    fn range(r: *Rng, lo: f32, hi: f32) f32 {
        return lo + (hi - lo) * r.unit();
    }
};

/// fp32 -> bf16 round to nearest even, back to fp32: the values a bf16 gate path can feed the router.
fn bf16(x: f32) f32 {
    const u: u32 = @bitCast(x);
    if (x != x) return x;
    return @bitCast((u +% 0x7fff +% ((u >> 16) & 1)) >> 16 << 16);
}

/// What the router's logits look like: the gate GEMM's rows (kc 0) or its chunk sums (kc > 0).
const Gen = enum { gate, gate0, wide, tiny, high, boundary, ties, bf16q, spread, zeros, mixed };

/// Values that sit on every branch and special case of _sqrt_softplus / _exp_rr / log1p.
const boundary = [_]f32{
    -174,        -150, -100, -88.8,     -88.7,   -30,    -20,        -16.000004, -16,        -15.999996,
    -8,          -1e-30, -0.0, 0.0,     1e-45,   1e-38,  1e-20,      0.5,        1,          8,
    19.999998,   20,   20.000002, 30,   88.7,    88.8,   100,        200,        1000,       -1000,
    3.4028235e38, -3.4028235e38,
};

fn fillLogits(g: Gen, rng: *Rng, s: []f32, bias: []f32, rows: usize, kc: usize, ne: usize) void {
    const chunks = @max(kc, 1);
    const cn: f32 = @floatFromInt(chunks);
    for (bias) |*b| b.* = 0;
    for (0..rows) |r| for (0..chunks) |t| for (0..ne) |e| {
        const at = (r * chunks + t) * ne + e;
        s[at] = switch (g) {
            .gate, .gate0, .spread => rng.range(-9, 9) / cn,
            .wide => rng.range(-120, 120) / cn,
            .tiny => rng.range(-174, -10) / cn,
            .high => rng.range(19.9, 24) / cn,
            .bf16q => bf16(rng.range(-9, 9)) / cn,
            .ties => ([_]f32{ 0.5, 1.5, 2.5 })[@as(usize, rng.next()) % 3],
            .boundary => boundary[@as(usize, rng.next()) % boundary.len],
            .zeros => if ((rng.next() & 1) == 0) 0.0 else -0.0,
            .mixed => if (rng.next() % 5 == 0) boundary[@as(usize, rng.next()) % boundary.len] else rng.range(-20, 20) / cn,
        };
    };
    if (g == .gate or g == .bf16q) {
        for (bias) |*b| b.* = rng.range(-0.02, 0.02);
    }
    if (g == .spread) {
        // every expert wins a row: row r's own expert well above every other score
        for (0..rows) |r| s[(r * chunks) * ne + (r * ne) / rows] = 60.0;
    }
}

/// One router launch's parameters: the engine's call sites (round / prompt / draft.zig) as their configs hold them.
const Shape = struct { name: []const u8, ne: usize, topk: usize, slots: usize, scale: f32, shared: i32 };
const prompt_shape: Shape = .{ .name = "prompt", .ne = 384, .topk = 6, .slots = 7, .scale = 2.5, .shared = 384 };
const draft_shape: Shape = .{ .name = "draft", .ne = 128, .topk = 3, .slots = 4, .scale = 1.5, .shared = 128 };

const Case = struct { name: []const u8, sh: Shape, rows: usize, kc: usize, gen: Gen };

const Env = struct {
    gpa: std.mem.Allocator,
    d: *const gpu.Driver,
    s: gpu.Stream,
    triton: tri.Tri,
    hip: tri.Tri,
    set: *const gpu.aot.Set,
};

fn upload(e: *const Env, items: anytype) !gpu.DeviceBuffer {
    return gpu.DeviceBuffer.fromHost(e.d, std.mem.sliceAsBytes(items));
}

fn download(e: *const Env, buf: gpu.DeviceBuffer, out: anytype) !void {
    try e.s.synchronize();
    try buf.download(0, std.mem.sliceAsBytes(out));
}

const Ctx = struct { e: *const Env, c: Case, lg: []const f32, bias: []const f32, picks_a: []const i32, picks_b: []const i32, wts_a: []const u32, wts_b: []const u32 };

/// A differing value's row, with that row's inputs and both implementations' whole output row.
fn report(r: *Receipt, x: *const Ctx, row: usize, slot: usize, what: []const u8) void {
    const c = x.c;
    const ne = c.sh.ne;
    const slots = c.sh.slots;
    r.note(" first difference: {s}[{d}, {d}]", .{ what, row, slot });
    if (row >= c.rows) return;
    r.note("; row {d}: picks triton {any} hip {any}", .{ row, x.picks_a[row * slots ..][0..slots], x.picks_b[row * slots ..][0..slots] });
    r.note("; weights triton", .{});
    for (x.wts_a[row * slots ..][0..slots]) |w| r.note(" {x:0>8}={e:.9}", .{ w, @as(f32, @bitCast(w)) });
    r.note(" hip", .{});
    for (x.wts_b[row * slots ..][0..slots]) |w| r.note(" {x:0>8}={e:.9}", .{ w, @as(f32, @bitCast(w)) });
    const p = x.picks_a[row * slots + @min(slot, slots - 1)];
    if (p >= 0 and @as(usize, @intCast(p)) < ne) r.note("; expert {d}: lg {e:.9} (/f32 {x:0>8}), bias {e:.9}", .{ p, x.lg[row * ne + @as(usize, @intCast(p))], bits(x.lg[row * ne + @as(usize, @intCast(p))]), x.bias[@intCast(p)] });
    r.note("; lg[0..4] {e:.9} {e:.9} {e:.9} {e:.9}", .{ x.lg[row * ne], x.lg[row * ne + 1], x.lg[row * ne + 2], x.lg[row * ne + 3] });
    _ = c.kc;
}

fn comparePicks(r: *Receipt, x: *const Ctx) Fail!void {
    const c = x.c;
    var bad: usize = 0;
    var first: usize = 0;
    for (x.picks_a, x.picks_b, 0..) |a, b, i| {
        if (a == b) continue;
        if (bad == 0) {
            first = i;
            if (r.failed < 3) report(r, x, i / c.sh.slots, i % c.sh.slots, "pick");
            r.note("; triton {d} hip {d}", .{ a, b });
        }
        bad += 1;
    }
    if (bad > 0 and r.failed >= 3) r.note(" at [{d}, {d}]", .{ first / c.sh.slots, first % c.sh.slots });
    try r.expect(bad == 0, "{d} of {d} picks differ", .{ bad, x.picks_a.len });
}

fn compareWeights(r: *Receipt, x: *const Ctx) Fail!void {
    const c = x.c;
    var bad: usize = 0;
    var first: usize = 0;
    for (x.wts_a, x.wts_b, 0..) |a, b, i| {
        if (a == b) continue;
        if (bad == 0) {
            first = i;
            if (r.failed < 3) report(r, x, i / c.sh.slots, i % c.sh.slots, "weight");
            r.note("; triton {x:0>8} hip {x:0>8}", .{ a, b });
        }
        bad += 1;
    }
    if (bad > 0 and r.failed >= 3) r.note(" at [{d}, {d}]", .{ first / c.sh.slots, first % c.sh.slots });
    try r.expect(bad == 0, "{d} of {d} weights differ (bits)", .{ bad, x.wts_a.len });
}

fn check(r: *Receipt, ctx: *const Ctx) !void {
    const c = ctx.c;
    try comparePicks(r, ctx);
    try compareWeights(r, ctx);
    // the unused slots are the shared expert at weight 1 (the shared expert rides in the last slot)
    for (0..c.rows) |row| {
        for (c.sh.topk..c.sh.slots) |slot| {
            try r.expect(ctx.picks_a[row * c.sh.slots + slot] == c.sh.shared and ctx.wts_a[row * c.sh.slots + slot] == bits(1.0), "row {d} slot {d}: triton wrote pick {d} weight {x:0>8}, not the shared expert at 1.0", .{ row, slot, ctx.picks_a[row * c.sh.slots + slot], ctx.wts_a[row * c.sh.slots + slot] });
        }
    }
    r.note("{d} rows x {d} experts, {d} slots, top {d}, kc {d}, {s}: {d} picks and {d} weights identical", .{ c.rows, c.sh.ne, c.sh.slots, c.sh.topk, c.kc, @tagName(c.gen), c.rows * c.sh.slots, c.rows * c.sh.slots });
}

const CaseCtx = struct { e: *const Env, c: Case };

/// Runs one case: both implementations through the engine's wrapper, on the same inputs, once.
fn oneCase(r: *Receipt, cc: *const CaseCtx) !void {
    const e = cc.e;
    const c = cc.c;
    const rows = c.rows;
    const ne = c.sh.ne;
    const slots = c.sh.slots;
    const chunks = @max(c.kc, 1);
    var rng: Rng = .{ .s = mix(@as(u64, rows) *% 0x9E3779B9 +% @as(u64, c.kc) *% 7919 +% @as(u64, @intFromEnum(c.gen)) *% 104729 +% ne) };
    const s = try e.gpa.alloc(f32, rows * chunks * ne);
    defer e.gpa.free(s);
    const bias = try e.gpa.alloc(f32, ne);
    defer e.gpa.free(bias);
    const picks_a = try e.gpa.alloc(i32, rows * slots);
    defer e.gpa.free(picks_a);
    const picks_b = try e.gpa.alloc(i32, rows * slots);
    defer e.gpa.free(picks_b);
    const wts_a = try e.gpa.alloc(u32, rows * slots);
    defer e.gpa.free(wts_a);
    const wts_b = try e.gpa.alloc(u32, rows * slots);
    defer e.gpa.free(wts_b);
    const lg = try e.gpa.alloc(f32, rows * ne);
    defer e.gpa.free(lg);
    fillLogits(c.gen, &rng, s, bias, rows, c.kc, ne);
    @memset(picks_a, -12345);
    @memset(picks_b, -12345);
    @memset(wts_a, 0xDEADBEEF);
    @memset(wts_b, 0xDEADBEEF);
    var ds = try upload(e, s);
    defer ds.free();
    var db = try upload(e, bias);
    defer db.free();
    var da_p = try upload(e, picks_a);
    defer da_p.free();
    var db_p = try upload(e, picks_b);
    defer db_p.free();
    var da_w = try upload(e, wts_a);
    defer da_w.free();
    var db_w = try upload(e, wts_b);
    defer db_w.free();

    // the engine's wrapper, twice: Triton's kernel (no HIP router bound), then the HIP one
    try tri_norm.route(e.triton, ds.ptr, c.kc, db.ptr, c.sh.topk, c.sh.scale, @intCast(c.sh.shared), da_p.ptr, da_w.ptr, rows, ne, slots);
    try tri_norm.route(e.hip, ds.ptr, c.kc, db.ptr, c.sh.topk, c.sh.scale, @intCast(c.sh.shared), db_p.ptr, db_w.ptr, rows, ne, slots);
    try download(e, da_p, picks_a);
    try download(e, da_w, wts_a);
    try download(e, db_p, picks_b);
    try download(e, db_w, wts_b);

    // the row's logits, summed the way the kernel sums them (the engine's own order: chunk 0 first), for reports
    for (0..rows) |row| for (0..ne) |col| {
        var acc: f32 = 0;
        for (0..chunks) |t| acc += s[(row * chunks + t) * ne + col];
        lg[row * ne + col] = acc;
    };
    const ctx: Ctx = .{ .e = e, .c = c, .lg = lg, .bias = bias, .picks_a = picks_a, .picks_b = picks_b, .wts_a = wts_a, .wts_b = wts_b };
    try check(r, &ctx);
}

/// The score function's value for one logit, exactly: expert 0 holds `lg`, every other expert a logit whose score is a
/// tiny constant (exp_rr(-75), far below any f32 threshold), and expert 1's bias t is swept. pick[0] is 0 exactly when
/// score(lg) >= t (that bias sum is exact for t this large), so a binary search over t's bits -- positive floats are
/// monotone in their bit patterns -- lands on score(lg) itself. This pins _sqrt_softplus (exp_rr, log1p and the square
/// root) bit for bit, which the weights alone cannot: they are ratios of scores.
fn scoreOf(e: *const Env, which: enum { triton, hip }, lg: f32, s: []f32, bias: []f32, pick: []i32, wts: []u32) !f32 {
    @memset(s, -150.0);
    s[0] = lg;
    @memset(bias, -1e30);
    bias[0] = 0;
    var ds = try upload(e, s);
    defer ds.free();
    var db = try upload(e, bias);
    defer db.free();
    var dp = try upload(e, pick);
    defer dp.free();
    var dw = try upload(e, wts);
    defer dw.free();
    const t = try e.gpa.alloc(u32, 1);
    defer e.gpa.free(t);
    var lo: u32 = 0;
    var hi: u32 = @bitCast(@as(f32, 3.4028235e38));
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        bias[1] = @bitCast(mid);
        try db.upload(0, std.mem.sliceAsBytes(bias));
        const tr: tri.Tri = if (which == .triton) e.triton else e.hip;
        try tri_norm.route(tr, ds.ptr, 0, db.ptr, 6, 1.0, 384, dp.ptr, dw.ptr, 1, 384, 7);
        try e.s.synchronize();
        try dp.download(0, std.mem.sliceAsBytes(t));
        // pick[0] is 0 while t is at or below the score, 1 above it: the smallest t above gives the score's successor
        if (t[0] == 0) lo = mid + 1 else hi = mid;
    }
    return @bitCast(lo - 1);
}

/// The score's exact values over the whole range, both implementations: adjacent floats (a one-ulp rounding difference
/// anywhere in exp_rr, log1p or the square root moves the score), every branch boundary, and random logits.
fn oracle(r: *Receipt, e: *const Env) !void {
    const gpa = e.gpa;
    const s = try gpa.alloc(f32, 384);
    defer gpa.free(s);
    const bias = try gpa.alloc(f32, 384);
    defer gpa.free(bias);
    const pick = try gpa.alloc(i32, 7);
    defer gpa.free(pick);
    const wts = try gpa.alloc(u32, 7);
    defer gpa.free(wts);
    var lgs: std.ArrayList(f32) = .empty;
    defer lgs.deinit(gpa);
    for ([_]u32{ 0x410f59bc, 0x410f59bd, 0x410f59be, 0x3fc00000, 0x3fc00001, 0x4048129f, 0x404812a0 }) |bx| try lgs.append(gpa, @bitCast(bx));
    for ([_]f32{ 19.9, 15, 12, 8, 5, 4, 3.2763803, 3.1261365, 3, 2, 1, 0.5, 0.1, 0, -0.5, -1, -2, -5, -10, -15.9, -16, -17, 21, 30, 39.480713, 60, 88, 100, 123.456, 512, 1000 }) |lg| try lgs.append(gpa, lg);
    var rng: Rng = .{ .s = 0x5EED };
    for (0..60) |_| try lgs.append(gpa, rng.range(-16.0, 20.0));
    r.detail_len = 0;
    var bad: usize = 0;
    for (lgs.items) |lg| {
        const a = try scoreOf(e, .triton, lg, s, bias, pick, wts);
        const b = try scoreOf(e, .hip, lg, s, bias, pick, wts);
        if (a == b) continue;
        bad += 1;
        const f: f64 = lg;
        const cr: f32 = @floatCast(@sqrt(std.math.log1p(@exp(f))));
        r.note(" score {x:0>8}: triton {x:0>8} hip {x:0>8} (f64 {x:0>8})", .{ bits(lg), bits(a), bits(b), bits(cr) });
    }
    try r.expect(bad == 0, "{d} of {d} scores differ:{s}", .{ bad, lgs.items.len, r.detail[0..r.detail_len] });
}

fn runAll(r: *Receipt, e: *const Env) !void {
    var cases: std.ArrayList(Case) = .empty;
    const gpa = e.gpa;
    // the engine's decode / verify windows (kc = 20: rowmm_gate's chunk sums) and its plain path (kc = 0)
    for (1..17) |rows| {
        try cases.append(gpa, .{ .name = "rows", .sh = prompt_shape, .rows = rows, .kc = 20, .gen = .gate });
        try cases.append(gpa, .{ .name = "rows", .sh = prompt_shape, .rows = rows, .kc = 0, .gen = .gate });
    }
    for ([_]Gen{ .gate, .gate0, .wide, .tiny, .high, .boundary, .ties, .bf16q, .spread, .zeros, .mixed }) |g| {
        try cases.append(gpa, .{ .name = "gen", .sh = prompt_shape, .rows = 1, .kc = 20, .gen = g });
        try cases.append(gpa, .{ .name = "gen", .sh = prompt_shape, .rows = 16, .kc = 0, .gen = g });
        try cases.append(gpa, .{ .name = "gen", .sh = prompt_shape, .rows = 5, .kc = 20, .gen = g });
    }
    // prompt chunks (kc == 0 there: the gate is a GEMM and the routing plain), and chunk sums at that size
    for ([_]usize{ 2048, 4096 }) |rows| try cases.append(gpa, .{ .name = "chunk", .sh = prompt_shape, .rows = rows, .kc = 0, .gen = .gate });
    try cases.append(gpa, .{ .name = "chunk", .sh = prompt_shape, .rows = 2048, .kc = 20, .gen = .gate });
    try cases.append(gpa, .{ .name = "chunk", .sh = prompt_shape, .rows = 2048, .kc = 0, .gen = .ties });
    // the drafter's own shape (ne = 128)
    for ([_]usize{ 1, 5, 16 }) |rows| {
        for ([_]usize{ 0, 20 }) |kc| {
            try cases.append(gpa, .{ .name = "draft", .sh = draft_shape, .rows = rows, .kc = kc, .gen = .gate });
            try cases.append(gpa, .{ .name = "draft", .sh = draft_shape, .rows = rows, .kc = kc, .gen = .ties });
        }
    }
    for (cases.items) |c| {
        const name = try std.fmt.allocPrint(gpa, "{s}/{s} rows={d} kc={d} ne={d} top{d}/{d} {s}", .{ c.name, c.sh.name, c.rows, c.kc, c.sh.ne, c.sh.topk, c.sh.slots, @tagName(c.gen) });
        var cc: CaseCtx = .{ .e = e, .c = c };
        try r.run(name, oneCase, &cc);
    }
    std.debug.print("cases: {d} passed, {d} failed\n", .{ r.passed, r.failed });
    try oracle(r, e);
    try r.expect(e.set.fallbacks.load(.monotonic) == 0, "{d} Triton launches ran a variant that assumes less than the launch", .{e.set.fallbacks.load(.monotonic)});
}

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(gpa);
    var kit_dir: ?[]const u8 = null;
    var receipt_path: ?[]const u8 = null;
    var i: usize = 1;
    while (i + 1 < args.len) : (i += 2) {
        if (std.mem.eql(u8, args[i], "--kit")) kit_dir = args[i + 1];
        if (std.mem.eql(u8, args[i], "--receipt")) receipt_path = args[i + 1];
    }
    if (kit_dir == null) {
        std.debug.print("usage: tf-dsv41-hip-route-test --kit DIR [--receipt PATH]\n", .{});
        return 2;
    }
    var d = try gpu.Driver.open();
    defer d.close();
    var ctx = try gpu.Context.init(&d, 0);
    defer ctx.deinit();
    const caps = try ctx.caps();
    const kit = try gpu.Kit.open(gpa, io, &d, kit_dir.?, caps.archName(), .{ .profile = false, .drafts = true });
    defer kit.deinit();
    var s = try gpu.Stream.init(&d, true);
    defer s.deinit();
    // the Triton router through the kit's own variants, and the HIP one bound as the engine binds it
    var set = try gpu.aot.Set.fromKit(gpa, kit);
    defer set.deinit();
    const bound = try gpu.Kernel("aux.route_parts", hip_load.params.AuxRouteParts).bind(kit, &.{});
    const f = bound.f;
    var aux: tri_aux.Aux = .{ .route_parts = f };
    const e: Env = .{
        .gpa = gpa,
        .d = &d,
        .s = s,
        .triton = .{ .set = &set, .stream = s, .pdl = true },
        .hip = .{ .set = &set, .stream = s, .pdl = true, .aux = &aux },
        .set = &set,
    };
    std.debug.print("kit {s}: {d} objects, {d} kernels, strict {}, {d} Triton variants; aux.route_parts entry {d}\n", .{ kit_dir.?, kit.m.objects.len, kit.m.kernels.len, kit.strict, set.variants.len, bound.index });
    var r: Receipt = .{ .gpa = gpa };
    try runAll(&r, &e);
    std.debug.print("{d} passed, {d} failed\n", .{ r.passed, r.failed });
    if (receipt_path) |p| {
        const text = try std.fmt.allocPrint(gpa, "{{\n  \"receipt\": \"tf-dsv41-hip-route-test\",\n  \"schema\": 1,\n  \"arch\": \"{s}\",\n  \"kit\": \"{s}\",\n  \"kit_manifest_sha256\": \"{s}\",\n  \"strict\": {},\n  \"passed\": {d},\n  \"failed\": {d},\n  \"checks\": [\n{s}\n  ]\n}}\n", .{ caps.archName(), kit_dir.?, &kit.manifest_sha256, kit.strict, r.passed, r.failed, r.checks.items });
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = p, .data = text });
    }
    return if (r.failed == 0) 0 else 1;
}
