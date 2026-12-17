//! hipBLASLt by dlopen (libhipblaslt.so.1), for a dense projection's prompt GEMM (hipblas.zig gemmBf16: bf16 in, fp32
//! out and compute) when TF_DS_HIPBLASLT names a solution. On gfx1151 rocBLAS has only its fallback kernels for bf16
//! in / fp32 out, and hipBLASLt's first heuristic result for a 1214 pack's Engram wkv is 4-5x slower than the best of
//! its others; so the call takes the named solution from the heuristic list when the list has it (deterministic: the
//! same library and shape give the same list), else the first result, as rocBLAS would. No workspace, no atomics.
//! Values, prototypes and layouts are checked against the headers by hipblaslt_abi_check.cpp (hipcc, syntax only).
const std = @import("std");
const gpu = @import("gpu");

pub const Status = c_int;
const Ptr = ?*anyopaque;
const S = Status;

pub const Error = error{ LibraryUnavailable, MissingSymbol, BlasLtFailed, NoAlgorithm };

const r_16bf: c_int = 14; // HIP_R_16BF
const r_32f: c_int = 0; // HIP_R_32F
const compute_32f: c_int = 2; // HIPBLAS_COMPUTE_32F
const op_n: c_int = 111; // HIPBLAS_OP_N
const op_t: c_int = 112; // HIPBLAS_OP_T
const desc_transa: c_int = 0; // HIPBLASLT_MATMUL_DESC_TRANSA
const desc_transb: c_int = 1; // HIPBLASLT_MATMUL_DESC_TRANSB

/// hipblasLtMatmulAlgo_t: opaque, its first int32 the solution index (hipblaslt_ext::getIndexFromAlgo).
pub const Algo = extern struct { data: [16]u8, max_workspace_bytes: usize };
/// hipblasLtMatmulHeuristicResult_t.
const Heuristic = extern struct { algo: Algo, workspace: usize, state: c_int, waves: f32, reserved: [4]c_int };

pub const Api = struct {
    hipblasLtCreate: *const fn (*Ptr) callconv(.c) S,
    hipblasLtDestroy: *const fn (Ptr) callconv(.c) S,
    hipblasLtMatmulDescCreate: *const fn (*Ptr, c_int, c_int) callconv(.c) S,
    hipblasLtMatmulDescDestroy: *const fn (Ptr) callconv(.c) S,
    hipblasLtMatmulDescSetAttribute: *const fn (Ptr, c_int, *const anyopaque, usize) callconv(.c) S,
    hipblasLtMatrixLayoutCreate: *const fn (*Ptr, c_int, u64, u64, i64) callconv(.c) S,
    hipblasLtMatrixLayoutDestroy: *const fn (Ptr) callconv(.c) S,
    hipblasLtMatmulPreferenceCreate: *const fn (*Ptr) callconv(.c) S,
    hipblasLtMatmulPreferenceDestroy: *const fn (Ptr) callconv(.c) S,
    hipblasLtMatmulAlgoGetHeuristic: *const fn (Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, c_int, [*]Heuristic, *c_int) callconv(.c) S,
    hipblasLtMatmul: *const fn (Ptr, Ptr, *const f32, u64, Ptr, u64, Ptr, *const f32, u64, Ptr, u64, Ptr, *const Algo, u64, usize, gpu.abi.Stream) callconv(.c) S,
};

/// The solution index an algorithm carries.
pub fn solutionOf(a: Algo) i32 {
    return std.mem.readInt(i32, a.data[0..4], .little);
}

/// The algorithm a shape takes, from its heuristic list: the wanted solution when the list has it, else the first.
fn pick(list: []const Heuristic, wanted: i32) ?Algo {
    if (list.len == 0) return null;
    for (list) |h| if (h.state == 0 and solutionOf(h.algo) == wanted) return h.algo;
    return list[0].algo;
}

/// A shape's chosen algorithm (the heuristic query is the costly part of a call).
const Shape = struct { rows: usize, k: usize, n: usize, ldx: usize, ldo: usize, beta1: bool };
const Cache = struct {
    keys: [64]Shape = undefined,
    algos: [64]Algo = undefined,
    len: usize = 0,
    next: usize = 0,
    told: bool = false,
};

pub const Lt = struct {
    lib: std.DynLib,
    api: Api,
    handle: Ptr = null,
    stream: gpu.Stream,
    solution: i32,
    cache: *Cache,

    pub fn open(stream: gpu.Stream, solution: i32) Error!Lt {
        var lib = std.DynLib.open("libhipblaslt.so.1") catch std.DynLib.open("libhipblaslt.so") catch return error.LibraryUnavailable;
        errdefer lib.close();
        var api: Api = undefined;
        const info = @typeInfo(Api).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            @field(api, name) = lib.lookup(T, name) orelse return error.MissingSymbol;
        }
        var l: Lt = .{ .lib = lib, .api = api, .stream = stream, .solution = solution, .cache = undefined };
        try check(api.hipblasLtCreate(&l.handle));
        errdefer _ = api.hipblasLtDestroy(l.handle);
        l.cache = std.heap.page_allocator.create(Cache) catch return error.BlasLtFailed;
        l.cache.* = .{};
        return l;
    }

    pub fn close(l: *Lt) void {
        _ = l.api.hipblasLtDestroy(l.handle);
        std.heap.page_allocator.destroy(l.cache);
        l.lib.close();
        l.* = undefined;
    }

    fn check(s: Status) Error!void {
        if (s != 0) {
            std.log.err("hipBLASLt status {d}", .{s});
            return error.BlasLtFailed;
        }
    }

    /// hipblas.zig gemmBf16's call: out [rows, n] fp32 (rows ldo apart) = x [rows, k] bf16 (rows ldx apart) . w^T, or
    /// out + that when `accumulate`, w bf16 [n, k]; column-major C^T = W x^T (A = w: k x n ld k, TRANSA T; B = x: k x
    /// rows ld ldx; C = D = out: n x rows ld ldo).
    pub fn gemmBf16(l: *const Lt, w: u64, x: u64, ldx: usize, out: u64, ldo: usize, rows: usize, k: usize, n: usize, accumulate: bool) Error!void {
        const a = &l.api;
        var desc: Ptr = null;
        try check(a.hipblasLtMatmulDescCreate(&desc, compute_32f, r_32f));
        defer _ = a.hipblasLtMatmulDescDestroy(desc);
        try check(a.hipblasLtMatmulDescSetAttribute(desc, desc_transa, &op_t, 4));
        try check(a.hipblasLtMatmulDescSetAttribute(desc, desc_transb, &op_n, 4));
        var la: Ptr = null;
        try check(a.hipblasLtMatrixLayoutCreate(&la, r_16bf, k, n, @intCast(k)));
        defer _ = a.hipblasLtMatrixLayoutDestroy(la);
        var lb: Ptr = null;
        try check(a.hipblasLtMatrixLayoutCreate(&lb, r_16bf, k, rows, @intCast(ldx)));
        defer _ = a.hipblasLtMatrixLayoutDestroy(lb);
        var lc: Ptr = null;
        try check(a.hipblasLtMatrixLayoutCreate(&lc, r_32f, n, rows, @intCast(ldo)));
        defer _ = a.hipblasLtMatrixLayoutDestroy(lc);
        const algo = try l.algoFor(.{ .rows = rows, .k = k, .n = n, .ldx = ldx, .ldo = ldo, .beta1 = accumulate }, desc, la, lb, lc);
        const one: f32 = 1;
        const beta: f32 = if (accumulate) 1 else 0;
        try check(a.hipblasLtMatmul(l.handle, desc, &one, w, la, x, lb, &beta, out, lc, out, lc, &algo, 0, 0, l.stream.handle));
    }

    fn algoFor(l: *const Lt, key: Shape, desc: Ptr, la: Ptr, lb: Ptr, lc: Ptr) Error!Algo {
        const c = l.cache;
        for (c.keys[0..c.len], c.algos[0..c.len]) |kk, al| if (std.meta.eql(kk, key)) return al;
        const a = &l.api;
        var pref: Ptr = null;
        try check(a.hipblasLtMatmulPreferenceCreate(&pref)); // no workspace (the default)
        defer _ = a.hipblasLtMatmulPreferenceDestroy(pref);
        var list: [16]Heuristic = undefined;
        var got: c_int = 0;
        try check(a.hipblasLtMatmulAlgoGetHeuristic(l.handle, desc, la, lb, lc, lc, pref, @intCast(list.len), &list, &got));
        const found = list[0..@intCast(@max(got, 0))];
        const algo = pick(found, l.solution) orelse return error.NoAlgorithm;
        if (!c.told) {
            c.told = true;
            std.log.info("dsv41: hipBLASLt solution {d} for the dense bf16 GEMMs ({d} heuristic results for {d} x {d} x {d})", .{ solutionOf(algo), found.len, key.n, key.rows, key.k });
        }
        if (solutionOf(algo) != l.solution) std.log.warn("dsv41: hipBLASLt has no solution {d} for {d} x {d} x {d}: its first, {d}", .{ l.solution, key.n, key.rows, key.k, solutionOf(algo) });
        const slot = if (c.len < c.keys.len) blk: {
            c.len += 1;
            break :blk c.len - 1;
        } else blk: {
            c.next = (c.next + 1) % c.keys.len;
            break :blk c.next;
        };
        c.keys[slot] = key;
        c.algos[slot] = algo;
        return algo;
    }
};

/// TF_DS_HIPBLASLT: the solution index for the dense bf16 GEMMs; unset, empty or 0: hipBLAS (rocBLAS) as before.
pub fn solutionFromEnv() error{BadSetting}!?i32 {
    const raw = std.c.getenv("TF_DS_HIPBLASLT") orelse return null;
    const s = std.mem.span(raw);
    if (s.len == 0 or std.mem.eql(u8, s, "0")) return null;
    const v = std.fmt.parseInt(i32, s, 10) catch return error.BadSetting;
    if (v <= 0) return error.BadSetting;
    return v;
}

fn heuristicWith(solution: i32, state: c_int) Heuristic {
    var h = std.mem.zeroes(Heuristic);
    std.mem.writeInt(i32, h.algo.data[0..4], solution, .little);
    h.state = state;
    return h;
}

test "a shape takes the named solution when its heuristic list has it, else the list's first" {
    const list = [_]Heuristic{ heuristicWith(1261, 0), heuristicWith(1264, 0), heuristicWith(1251, 0), heuristicWith(1250, 0) };
    try std.testing.expectEqual(@as(i32, 1251), solutionOf(pick(&list, 1251).?));
    try std.testing.expectEqual(@as(i32, 1261), solutionOf(pick(&list, 9999).?));
    // a result that failed its check is never taken by name
    const bad = [_]Heuristic{ heuristicWith(1261, 0), heuristicWith(1251, 7) };
    try std.testing.expectEqual(@as(i32, 1261), solutionOf(pick(&bad, 1251).?));
    try std.testing.expectEqual(@as(?Algo, null), pick(&.{}, 1251));
}

test "the algorithm and heuristic result have the headers' sizes (hipblaslt_abi_check.cpp checks the headers)" {
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(Algo));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(Heuristic));
}
