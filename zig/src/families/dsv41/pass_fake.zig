//! A drafter pass on the host, for tests: device memory is host memory, and launches and graph replays do nothing.
const std = @import("std");
const gpu = @import("gpu");
const Config = @import("config.zig").Config;
const weights = @import("weights.zig");
const tri = @import("tri.zig");
const tri_markov = @import("tri_markov.zig");
const ops_mod = @import("ops.zig");
const dense = @import("dense.zig");
const coll = @import("coll.zig");
const prompt = @import("prompt.zig");
const draft = @import("draft.zig");

pub const PassFake = struct {
    arena: std.heap.ArenaAllocator,
    driver: gpu.Driver,
    staging: gpu.Staging,
    log: tri.Log,
    ops: ops_mod.Ops,
    dk: dense.Kernels,
    comm: coll.Coll,
    cfg: Config,
    w: weights.Weights,
    e: prompt.Engine,
    ch: prompt.Chunk,
    pool: draft.Pool,
    dr: draft.Drafter,
    launches: usize, // of the graph a test put in `graphs`
    graphs: draft.PassGraphs,
    aborts: usize,

    const somewhere = 0x1000_0000; // an address nothing on the host reads

    /// In place (the engine points into it): two ranks, a drafter without stages, passes of up to `streams` x `rows`.
    pub fn init(f: *PassFake, gpa: std.mem.Allocator) !void {
        f.arena = .init(gpa);
        errdefer f.arena.deinit();
        const a = f.arena.allocator();
        f.launches = 0;
        f.aborts = 0;
        f.driver.api.hipMemcpyDtoH = copy;
        f.driver.api.hipMemcpyHtoDAsync = copyOn;
        f.driver.api.hipMemsetD8Async = fill;
        f.driver.api.hipStreamIsCapturing = capturing;
        f.driver.api.hipStreamSynchronize = synchronized;
        f.driver.api.hipEventRecord = record;
        f.driver.api.hipEventQuery = done;
        f.driver.api.hipModuleLaunchKernel = launch;
        f.driver.api.hipGraphLaunch = replay;
        const d = &f.driver;
        f.staging = .{ .d = d, .ring = .{ .d = d, .bytes = try a.alignedAlloc(u8, .@"16", 1 << 16) }, .events = @splat(.{ .d = d, .handle = @ptrFromInt(8) }) };
        for (&f.staging.free_events, 0..) |*x, i| x.* = i;
        f.staging.free_len = f.staging.free_events.len;
        f.log = .{ .gpa = a };
        functions(&f.ops, d);
        functions(&f.dk, d);
        const vt = struct {
            const table: coll.Coll.VTable = .{ .all_gather = gather, .abort = abort, .close = close };
        };
        f.comm = .{ .ptr = f, .vtable = &vt.table, .rank = 0, .world = 2, .capturable = true };
        f.cfg.hidden = 5120;
        f.cfg.hc = 4;
        f.cfg.eps = 1e-20;
        f.cfg.vocab = 129280;
        f.cfg.markov_rank = 256;
        f.w.embed = somewhere;
        f.w.head = .{ .words = 0, .suh = 0, .svh = 0, .k = 5120, .n = 64640, .k2 = 0, .dense = somewhere };
        f.e = undefined;
        f.e.d = d;
        f.e.s = .{ .d = d, .handle = @ptrFromInt(0x10) };
        f.e.t = .{ .log = &f.log };
        f.e.comm = &f.comm;
        f.e.ops = &f.ops;
        f.e.c = &f.cfg;
        f.e.w = &f.w;
        f.e.world = 2;
        f.e.two = null;
        f.e.ring = null;
        f.e.staging = &f.staging;
        f.e.dk = &f.dk;
        f.pool.slots = draft.max_streams;
        f.pool.ring = 128;
        f.ch.invalid = try f.memory(4);
        inline for (@typeInfo(draft.Drafter).@"struct".field_names) |name| {
            const T = @TypeOf(@field(f.dr, name));
            if (T == u64) @field(f.dr, name) = somewhere;
            if (@typeInfo(T) == .optional) @field(f.dr, name) = null;
        }
        f.dr.ds.blocks = &.{};
        f.dr.ds.norm = somewhere;
        f.dr.ds.markov_embed = somewhere;
        f.dr.n = 5;
        f.dr.noise = 0;
        f.dr.mk = try .init(f.cfg, .{ .rank = 0, .world = 2 }, somewhere, somewhere, somewhere);
        f.dr.msc = .{ .pv = somewhere, .pi = somewhere, .send = somewhere, .stage = somewhere };
        f.dr.rows = try f.memory(6 * draft.max_rows * 8);
        f.dr.bidx = try f.memory(draft.max_rows * 16 * 8);
        f.dr.keys = try f.memory(draft.max_streams * @sizeOf(draft.SampleKey));
        f.dr.out = try f.memory(draft.max_streams * (draft.max_block + 1) * 8);
        f.dr.conf = try f.memory(draft.max_rows * 4);
        f.graphs = .init(a);
    }

    pub fn deinit(f: *PassFake) void {
        f.arena.deinit();
    }

    /// `n` zeroed bytes of its device memory.
    pub fn memory(f: *PassFake, n: usize) !u64 {
        const b = try f.arena.allocator().alignedAlloc(u8, .@"16", n);
        @memset(b, 0);
        return @intFromPtr(b.ptr);
    }

    /// The device memory at `at`, as the kernels would have left it.
    pub fn at(comptime T: type, addr: u64) [*]T {
        return @ptrFromInt(addr);
    }

    /// A kept graph for these passes: they replay in place of running their body.
    pub fn keepGraph(f: *PassFake, streams: usize, steps: usize, race: bool) !void {
        try f.graphs.map.put(f.graphs.gpa, .{ .streams = @intCast(streams), .steps = @intCast(steps), .race = race }, .{ .d = &f.driver, .handle = @ptrCast(@alignCast(f)) });
        f.dr.graphs = &f.graphs;
    }

    fn functions(set: anytype, d: *const gpu.Driver) void {
        inline for (@typeInfo(@TypeOf(set.*)).@"struct".field_names) |name| {
            const T = @TypeOf(@field(set, name));
            if (T == gpu.Function or T == ?gpu.Function) @field(set, name) = .{ .d = d, .handle = @ptrFromInt(8) };
        }
    }

    fn copy(dst: gpu.abi.Ptr, src: gpu.abi.Ptr, n: usize) callconv(.c) gpu.abi.Result {
        @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], @as([*]const u8, @ptrCast(src.?))[0..n]);
        return 0;
    }
    fn copyOn(dst: gpu.abi.Ptr, src: gpu.abi.Ptr, n: usize, _: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
        return copy(dst, src, n);
    }
    fn fill(_: gpu.abi.Ptr, _: u8, _: usize, _: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
        return 0;
    }
    fn capturing(_: gpu.abi.Stream, s: *gpu.abi.CaptureStatus) callconv(.c) gpu.abi.Result {
        s.* = .none;
        return 0;
    }
    fn synchronized(_: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
        return 0;
    }
    fn record(_: gpu.abi.Event, _: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
        return 0;
    }
    fn done(_: gpu.abi.Event) callconv(.c) gpu.abi.Result {
        return 0;
    }
    fn launch(_: gpu.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: gpu.abi.Stream, _: gpu.abi.Params, _: gpu.abi.Params) callconv(.c) gpu.abi.Result {
        return 0;
    }
    fn replay(x: gpu.abi.GraphExec, _: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
        const f: *PassFake = @ptrCast(@alignCast(x.?));
        f.launches += 1;
        return 0;
    }
    fn gather(_: *anyopaque, _: gpu.Stream, _: coll.Site, _: u64, _: u64, _: usize) coll.Error!void {}
    fn abort(p: *anyopaque, _: coll.Reason) void {
        const f: *PassFake = @ptrCast(@alignCast(p));
        f.aborts += 1;
    }
    fn close(_: *anyopaque) void {}
};
