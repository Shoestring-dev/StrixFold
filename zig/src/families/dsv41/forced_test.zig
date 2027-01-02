//! forced.zig and nudge.zig through Lanes.verify and Model.verify, with a round that is only noted down. No GPU work.
const std = @import("std");
const gpu = @import("gpu");
const lanes_core = @import("lanes");
const coll = @import("coll.zig");
const config = @import("config.zig");
const forced = @import("forced.zig");
const lanes = @import("lanes.zig");
const model = @import("model.zig");
const nudge = @import("nudge.zig");
const prompt = @import("prompt.zig");
const round = @import("round.zig");
const t = std.testing;
const gpa = t.allocator;

/// A rank's Model as far as verify reads it, on a HIP runtime that does nothing, its rounds noted down by `run`.
const Rig = struct {
    const streams_at = 0x700000;
    var rounds: usize = 0;
    var changed: usize = 0;
    var hash: std.hash.Wyhash = undefined;
    var layers: usize = 0;

    driver: gpu.Driver,
    ctx: gpu.Context,
    c: config.Config,
    arena: std.heap.ArenaAllocator,
    m: model.Model,

    fn init(r: *Rig, rank: u32, set: nudge.Settings) !void {
        const Fake = struct {
            fn done(_: gpu.abi.Stream) callconv(.c) gpu.abi.Result {
                return 0;
            }
            fn toDevice(_: ?*anyopaque, in: ?*anyopaque, n: usize) callconv(.c) gpu.abi.Result {
                changed += 1;
                hash.update(@as([*]const u8, @ptrCast(in.?))[0..n]);
                return 0;
            }
            fn toHost(out: ?*anyopaque, in: ?*anyopaque, n: usize) callconv(.c) gpu.abi.Result {
                if (@intFromPtr(in) != streams_at) return 0; // (the host's logits stay as the test wrote them)
                for (@as([*]u16, @ptrCast(@alignCast(out.?)))[0 .. n / 2], 0..) |*x, i| x.* = @intCast(0x3c00 + i % 64);
                return 0;
            }
            fn check(_: *anyopaque) coll.Error!void {}
        };
        rounds = 0;
        changed = 0;
        hash = .init(0);
        r.arena = .init(gpa);
        const a = r.arena.allocator();
        var why: config.Why = .{};
        r.c = try config.parse(a, config.test_config, &why);
        layers = r.c.layers;
        r.driver.api.hipStreamSynchronize = Fake.done;
        r.driver.api.hipMemcpyHtoD = Fake.toDevice;
        r.driver.api.hipMemcpyDtoH = Fake.toHost;
        r.ctx = .{ .d = &r.driver, .device = 0 };
        r.m = undefined;
        const m = &r.m;
        m.ctx = &r.ctx;
        m.io = t.io;
        m.world = 1; // (no frames to a rank 1)
        m.stream = .{ .d = &r.driver, .handle = @ptrFromInt(0x1000) };
        m.eng.s = m.stream;
        m.eng.d = &r.driver;
        m.eng.c = &r.c;
        m.eng.world = 2;
        m.eng.round_rows = 16;
        m.coll = .{ .ptr = r, .vtable = &.{ .all_gather = undefined, .abort = undefined, .close = undefined, .check = Fake.check }, .rank = rank, .world = 2, .capturable = false };
        m.rd.side_out = false;
        m.rd.logits = 0x800000;
        m.rings = &.{};
        m.head_argmax = .off;
        m.tile_select = .off;
        m.dense_fuse = .off;
        m.round_index = .off;
        m.prof = false;
        m.timer = null;
        m.graphs = null;
        m.eh = null;
        m.dr = null;
        m.ev_head = null;
        m.vocab = r.c.vocab;
        m.context_cap = 8192;
        m.logits_buf = null;
        m.logits = try a.alloc(f32, 16 * m.vocab);
        m.nudge_set = set;
        m.nudge = .{ .h = try a.alloc(u16, 16 * r.c.hc * r.c.hidden), .layers = if (set.every) r.c.layers else 1, .seed = set.seed, .same = set.same, .run = run };
    }

    fn deinit(r: *Rig) void {
        r.arena.deinit();
    }

    fn run(_: *const prompt.Engine, rd: *round.Round, _: *const prompt.Chunk, _: *const prompt.Caches, _: []const u64, _: ?*prompt.EngramHost, _: []const i32, rows: round.Rows, _: usize, probe: ?round.Probe, graphs: ?*round.Graphs) anyerror!void {
        rounds += 1;
        rd.r = rows.ids.len;
        try t.expect(graphs == null and try probe.?.at(probe.?.ctx, .logits, 0, 0));
        for (0..layers) |l| try t.expect(!try probe.?.anchor.?(probe.?.ctx, l, streams_at, 0));
    }
};

test "TF_DS_NUDGE: every round of Model.verify goes through the nudge, both ranks' bytes alike, another seed's not" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const ids = [_]i64{ 5, 6, 7 };
    for ([_]bool{ false, true }) |every| {
        var got: [3]u64 = undefined;
        for ([_]u32{ 0, 1, 1 }, [_]u16{ 7, 7, 8 }, &got) |rank, seed, *g| {
            var r: Rig = undefined;
            try r.init(rank, .{ .every = every, .seed = seed });
            defer r.deinit();
            for (0..3) |_| try r.m.verify(.{ .ids = &ids, .pos = &ids }, &.{false}, .none, .argmax);
            try t.expect(Rig.rounds == 3 and Rig.changed == 3 * (if (every) Rig.layers else 1) and r.m.rd.head == .full);
            g.* = Rig.hash.final();
        }
        try t.expect(got[0] == got[1] and got[1] != got[2]);
    }
}

test "TF_DS_NUDGE=same: the nudge's way, every byte put back as it was" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    const ids = [_]i64{ 5, 6, 7 };
    var r: Rig = undefined;
    try r.init(0, .{ .every = true, .same = true });
    defer r.deinit();
    try r.m.verify(.{ .ids = &ids, .pos = &ids }, &.{false}, .none, .argmax);
    var want: std.hash.Wyhash = .init(0);
    for (0..Rig.layers) |_| for (0..3 * r.c.hc * r.c.hidden) |i| want.update(std.mem.asBytes(&@as(u16, @intCast(0x3c00 + i % 64))));
    try t.expect(Rig.changed == Rig.layers and Rig.hash.final() == want.final());
}

test "TF_DS_FORCE_REF with a token past the vocabulary, one twice, or another list than its crc32 is refused; no output is touched" {
    var dir = t.tmpDir(.{});
    defer dir.cleanup();
    try dir.dir.writeFile(t.io, .{ .sub_path = "texts.json", .data = "{\"k\": 4, \"full_every\": 9, \"texts\": [{\"name\": \"x\", \"prompt\": [1], \"rows\": [1], \"tokens\": [5, 6, 7]}]}" });
    var pb: [3][128]u8 = undefined;
    var paths: [3][]const u8 = undefined;
    for (&paths, &pb, [_][]const u8{ "texts.json", "a", "b" }) |*p, *b, name| p.* = try std.fmt.bufPrint(b, ".zig-cache/tmp/{s}/{s}", .{ &dir.sub_path, name });
    const a = try forced.Forced.open(gpa, t.io, paths[0], paths[1], null, 20, 16, "");
    var logits: [20]f32 = undefined;
    for (&logits, 0..) |*v, i| v.* = @floatFromInt(i);
    for ([_]i32{ 5, 6 }, 0..) |id, j| _ = try a.row(0, j, 0, 1, id, 0, .{ .round = 0, .rows = 1, .streams = 1, .ms = 1 }, &logits);
    a.close();
    const good = try dir.dir.readFileAlloc(t.io, "a", gpa, .limited(1 << 20));
    defer gpa.free(good);
    const size = forced.Forced.recordBytes(4, false);
    const ids = good[forced.head_bytes + size + @sizeOf(forced.Meta) ..][0..16];
    const crc = good[forced.head_bytes + size + @offsetOf(forced.Meta, "ids") ..][0..4];
    try t.expectEqual(std.hash.Crc32.hash(ids), std.mem.readInt(u32, crc, .little));
    for ([_][4]u32{ .{ 19, 18, 17, 20 }, .{ 19, 18, 17, 19 }, .{ 18, 19, 17, 16 } }, 0..) |list, i| {
        for (list, 0..) |id, n| std.mem.writeInt(u32, ids[4 * n ..][0..4], id, .little);
        if (i < 2) std.mem.writeInt(u32, crc, std.hash.Crc32.hash(ids), .little);
        try dir.dir.writeFile(t.io, .{ .sub_path = "a", .data = good });
        try t.expectError(error.ForcedRefNotWhole, forced.Forced.open(gpa, t.io, paths[0], paths[2], paths[1], 20, 16, ""));
        try t.expectError(error.FileNotFound, dir.dir.access(t.io, "b", .{}));
    }
}

test "a result that cannot be written ends the check with the error that ends the pair" {
    var dir = t.tmpDir(.{});
    defer dir.cleanup();
    try dir.dir.writeFile(t.io, .{ .sub_path = "texts.json", .data = "{\"k\": 2, \"full_every\": 1, \"texts\": [{\"name\": \"x\", \"prompt\": [1], \"rows\": [1], \"tokens\": [5, 6]}]}" });
    var pb: [2][128]u8 = undefined;
    const x = try forced.Forced.open(gpa, t.io, try std.fmt.bufPrint(&pb[0], ".zig-cache/tmp/{s}/texts.json", .{&dir.sub_path}), try std.fmt.bufPrint(&pb[1], ".zig-cache/tmp/{s}/a", .{&dir.sub_path}), null, 20, 16, "");
    defer x.close();
    x.full.close(t.io);
    x.full = try std.Io.Dir.cwd().openFile(t.io, "/dev/full", .{ .mode = .write_only });
    const logits: [20]f32 = @splat(1);
    try t.expectError(error.KlCheckFailed, x.row(0, 0, 0, 1, 5, 0, .{ .round = 0, .rows = 1, .streams = 1, .ms = 1 }, &logits));
    const all = try dir.dir.readFileAlloc(t.io, "a", gpa, .limited(1 << 20));
    defer gpa.free(all);
    try t.expectEqual(@as(u32, 0), std.mem.readInt(u32, all[forced.head_bytes..][0..4], .little)); // (the record does not say it is there)
    try t.expect(lanes.broken(error.KlCheckFailed));
}

test "TF_DS_FORCE: a text's window of sixteen rows, and one that its end cuts, go through Lanes.verify; their logits to its records" {
    if (gpu.backend != .hip) return error.SkipZigTest;
    var r: Rig = undefined;
    try r.init(0, .{ .every = false, .seed = 0 });
    defer r.deinit();
    const a = r.arena.allocator();
    const V = r.m.vocab;
    var json: std.Io.Writer.Allocating = .init(a);
    try json.writer.writeAll("{\"k\": 8, \"full_every\": 100, \"texts\": [{\"name\": \"x\", \"prompt\": [1, 2, 3], \"rows\": [16], \"tokens\": [10");
    for (11..30) |i| try json.writer.print(", {d}", .{i});
    try json.writer.writeAll("]}]}");
    var dir = t.tmpDir(.{});
    defer dir.cleanup();
    try dir.dir.writeFile(t.io, .{ .sub_path = "texts.json", .data = json.written() });
    const at = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/", .{&dir.sub_path});
    const x = try forced.Forced.open(gpa, t.io, try std.mem.concat(a, u8, &.{ at, "texts.json" }), try std.mem.concat(a, u8, &.{ at, "a" }), null, V, 16, "");
    defer x.close();
    var ln: lanes.Lanes = .{ .gpa = gpa, .m = &r.m, .peer = null, .forced = x };
    defer ln.streams.deinit(gpa);
    defer for (&ln.seqs) |*q| q.deinit(gpa);
    var s: lanes_core.Stream = try .init(gpa, .{ .id = "x", .prompt = &.{ 1, 2, 3 }, .max_new = 20, .eos = &.{} });
    defer s.deinit(gpa);
    try ln.streams.put(gpa, &s, .{ .slot = 0, .base = 0, .end = 8192, .forced = try x.begin(gpa, &s) });
    try t.expect(s.force.items.len == 20 and s.forcedWidth(6) == 16);
    try ln.seqs[0].appendSlice(gpa, &.{ 1, 2, 3 });
    for (0..16) |i| for (r.m.logits[i * V ..][0..V], 0..) |*v, id| {
        v.* = if (id == 1000 + i) 20 else -@as(f32, @floatFromInt(id % 7));
    };
    var ids: [15]u32 = undefined;
    for (&ids, 11..) |*v, i| v.* = @intCast(i);
    var pos: [16]u64 = undefined;
    for (&pos, 4..) |*v, i| v.* = i;
    var sampled: [16]u32 = undefined;
    var drafts: [15]u32 = undefined;
    var out = [_]lanes_core.backend.Verified{.{ .sampled = &sampled, .drafts = &drafts }};
    s.cache_len = 3;
    try ln.backend().verify(&.{.{ .stream = &s, .pending = 10, .held = 0, .tokens = &ids, .parents = null, .positions = &pos }}, &out);
    try t.expect(r.m.rd.head == .full and r.m.rd.r == 16 and Rig.rounds == 1 and x.rounds == 1);
    for (sampled, 0..) |v, i| try t.expectEqual(@as(u32, @intCast(1000 + i)), v);
    try t.expectEqualSlices(u32, &ids, &drafts);
    s.cache_len = 19;
    for (&pos, 20..) |*v, i| v.* = i;
    out[0] = .{ .sampled = sampled[0..4], .drafts = drafts[0..3] };
    try ln.backend().verify(&.{.{ .stream = &s, .pending = 26, .held = 0, .tokens = &.{ 27, 28, 29 }, .parents = null, .positions = pos[0..4] }}, &out);
    const all = try dir.dir.readFileAllocOptions(t.io, "a", a, .limited(1 << 20), .@"4", null);
    for (0..19) |j| {
        const m: *const forced.Meta = @ptrCast(@alignCast(all[forced.head_bytes + j * forced.Forced.recordBytes(8, false) ..].ptr));
        const row = if (j < 16) j else j - 16;
        try t.expect(m.done == 1 and m.j == j and m.round == @intFromBool(j >= 16) and m.row == row and m.top[0] == 1000 + row and m.target == 11 + j);
    }
}
