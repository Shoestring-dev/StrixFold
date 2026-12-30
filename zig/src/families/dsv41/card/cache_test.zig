//! Tests of the card's weight file, on small rank caches of random tensors.
const std = @import("std");
const config = @import("../config.zig");
const plan = @import("../plan.zig");
const cache = @import("cache.zig");
const cache_file = @import("cache_file.zig");
const of = @import("cache_layout.zig");
const Io = std.Io;
const XxHash64 = @import("cache_io.zig").XxHash64;
const page = @import("cache_io.zig").page;
const print_bytes = @import("cache_sources.zig").print_bytes;
const Header = cache_file.Header;
const Dims = cache.Dims;
const Outcome = cache.Outcome;
const Proj = cache.Proj;
const Why = cache.Why;
const alignment = cache.alignment;
const version = cache.version;
const sourceKey = cache.sourceKey;
const cache_fake = @import("cache_fake.zig");
const Fake = cache_fake.Fake;
const small = cache_fake.small;
const expectWhy = cache_fake.expectWhy;

test "the constants are the checkpoint's own dimensions" {
    var why: Why = .{};
    try std.testing.expectEqualDeep(Dims.flash, Dims.of(try config.parse(std.testing.allocator, config.test_config, &why)));
}

test "a card file from two rank caches: halves joined, strips, conversions, lookups" {
    const t = std.testing;
    const io = t.io;
    var f: Fake = undefined;
    try f.init();
    defer f.deinit();
    var why: Why = .{};
    try t.expectEqual(Outcome.written, try f.write_(&why));
    var c = try f.open(.{ .dims = small, .keys = .{ try sourceKey(f.paths[0], 0), try sourceKey(f.paths[1], 1) } }, &why);
    defer c.close(io);
    for (c.tensors) |*x| {
        try c.check(x, &why);
        try t.expect(x.offset % alignment == 0 and @intFromPtr(c.bytesOf(x).ptr) % alignment == 0);
    }
    // each kind of trellis, a tile at a time against the stored halves
    for ([_]struct { layer: ?usize, p: Proj, prefix: []const u8, split: enum { none, k, n }, rank: u1 = 0, K: usize, N: usize, K2: usize }{
        .{ .layer = 0, .p = .wq_a, .prefix = "layers.0.attn.wq_a", .split = .none, .K = 256, .N = 128, .K2 = 12 },
        .{ .layer = 2, .p = .wo_a_5, .prefix = "layers.2.attn.wo_a.slice.5", .split = .none, .rank = 1, .K = 64, .N = 128, .K2 = 12 },
        .{ .layer = 1, .p = .wq_b, .prefix = "layers.1.attn.wq_b", .split = .n, .K = 128, .N = 512, .K2 = 10 },
        .{ .layer = 1, .p = .engram_wkv, .prefix = "layers.1.engram.wkv", .split = .k, .K = 64, .N = 1280, .K2 = 10 },
        .{ .layer = 3, .p = .shared_w2, .prefix = "layers.3.ffn.shared_experts.w2", .split = .k, .K = 256, .N = 256, .K2 = 12 },
        .{ .layer = null, .p = .head, .prefix = "head", .split = .n, .K = 256, .N = 512, .K2 = 12 },
    }) |x| {
        const l = c.linear(x.layer, x.p).?;
        try t.expectEqual([3]usize{ x.K, x.N, x.K2 }, [3]usize{ l.K, l.N, l.K2 });
        const tile = l.K2 * 16;
        const kt = x.K / 16;
        const nt = x.N / 16;
        for (0..kt) |k| for (0..nt) |n| {
            var kb: [256]u8 = undefined;
            const r: u1 = switch (x.split) {
                .none => x.rank,
                .k => @intCast(k / (kt / 2)),
                .n => @intCast(n / (nt / 2)),
            };
            const cols: ?[2]usize = if (x.split == .n) .{ r * x.N / 2, (@as(usize, r) + 1) * x.N / 2 } else null;
            const rows: ?[2]usize = if (x.split == .k) .{ r * x.K / 2, (@as(usize, r) + 1) * x.K / 2 } else null;
            const half = f.value(r, try plan.partKey(&kb, x.prefix, cols, rows, "tr"));
            const width = if (x.split == .n) nt / 2 else nt;
            const row = if (x.split == .k) k % (kt / 2) else k;
            const from = (row * width + n % width) * tile;
            const to = l.T + ((n / 8 * kt + k) * 8 + n % 8) * tile;
            try t.expectEqualSlices(u8, half[from..][0..tile], c.data()[to..][0..tile]);
        };
    }
    // scales: the split axis joined, the other one once; a slice's suh inside the joined tensor
    const wob = c.linear(0, .wo_b).?;
    try t.expectEqualSlices(u8, f.value(1, "layers.0.attn.wo_b|None|(512, 1024)|suh"), c.data()[wob.suh + 1024 ..][0..1024]);
    try t.expectEqualSlices(u8, f.value(0, "layers.0.attn.wo_b|None|(0, 512)|svh"), c.data()[wob.svh..][0..512]);
    const suh = c.tensor(3, .wo_a_suh).?;
    for (0..8) |g| {
        var kb: [64]u8 = undefined;
        const l = c.linear(3, .woA(g)).?;
        try t.expectEqual(suh.offset + g * 128, l.suh);
        try t.expectEqualSlices(u8, f.value(@intCast(g / 4), try std.fmt.bufPrint(&kb, "layers.3.attn.wo_a.slice.{d}|None|None|suh", .{g})), c.data()[l.suh..][0..128]);
    }
    const proj = c.bytesOf(c.tensor(2, .idx_proj_h).?);
    const wide = f.value(0, "layers.2.attn.indexer.weights_proj.weight|torch.float32");
    for (0..proj.len / 2) |i| try t.expectEqual(std.mem.bytesToValue(f32, wide[4 * i ..][0..4]), @as(f32, std.mem.bytesToValue(f16, proj[2 * i ..][0..2])));
    const qk = c.bytesOf(c.tensor(1, .engram_qk).?);
    const q = f.value(0, "layers.1.engram.q_weight|torch.float32");
    const k = f.value(0, "layers.1.engram.k_weight|torch.float32");
    for (0..qk.len / 4) |i| try t.expectEqual(std.mem.bytesToValue(f32, q[4 * i ..][0..4]) * std.mem.bytesToValue(f32, k[4 * i ..][0..4]), std.mem.bytesToValue(f32, qk[4 * i ..][0..4]));
    // what a layer does not have
    try t.expect(c.linear(0, .engram_wkv) == null and c.linear(3, .comp_wgate) == null and c.tensor(1, .idx_proj_h) == null and c.tensor(4, .attn_norm) == null);
    try t.expect(c.linear(2, .comp_wgate) != null and c.tensor(null, .norm) != null and c.tensor(null, .attn_norm) == null);
    for (c.tensors) |x| try t.expect(std.mem.indexOf(u8, x.name, "embed") == null);

    // each rank's fingerprint of its own cache, the other's gone
    for (0..2) |r| try t.expectEqual(c.header.prints[r], try f.print(@intCast(r), &why));
    try t.expect(c.header.prints[0] != c.header.prints[1]);
}

test "a fingerprint sees a change at a source's start, end and between, on either rank" {
    const t = std.testing;
    var f: Fake = undefined;
    try f.init();
    defer f.deinit();
    var why: Why = .{};
    // fp32 [24, 1024]: 98,304 bytes, longer than all its places; the head's halves: 16 x 16 tiles of 192 bytes
    const Case = struct { rank: u1, key: []const u8, len: usize };
    for ([_]Case{
        .{ .rank = 0, .key = "layers.0.hc_attn_fn|torch.float32", .len = 98304 },
        .{ .rank = 1, .key = "head|(256, 512)|None|tr", .len = 49152 },
        .{ .rank = 1, .key = "head|(256, 512)|None|suh", .len = 512 },
    }) |x| {
        try t.expectEqual(x.len, f.value(x.rank, x.key).len);
        const good = try f.print(x.rank, &why);
        const other = try f.print(1 - x.rank, &why);
        for ([_]usize{ 0, (x.len - @min(x.len, print_bytes)) * 3 / 7 + 5, x.len - 1 }) |at| {
            try f.put(.{ .rank = x.rank, .flip = x.key, .flip_at = at });
            try t.expect(try f.print(x.rank, &why) != good);
            try t.expectEqual(other, try f.print(1 - x.rank, &why));
        }
        try f.put(.{ .rank = x.rank });
        try t.expectEqual(good, try f.print(x.rank, &why));
    }
}

test "what open refuses: truncated, damaged, another version, another source, another layout" {
    const t = std.testing;
    const io = t.io;
    var f: Fake = undefined;
    try f.init();
    defer f.deinit();
    var why: Why = .{};
    _ = try f.write_(&why);
    const good = try f.tmp.dir.readFileAlloc(io, "card.bin", f.arena.allocator(), .limited(64 << 20));
    const key = try sourceKey(f.paths[0], 0);
    try t.expectError(error.CardFileOtherSource, f.open(.{ .dims = small, .keys = .{ null, key } }, &why));
    try expectWhy(&why, "rank 1's cache");
    try t.expectError(error.CardFileLayout, f.open(.{}, &why));
    for ([_]u64{ good.len - 1, good.len / 2, page, page - 1, 9 }) |n| {
        try f.damage(0, "", n);
        try t.expectError(error.CardFileTruncated, f.open(.{ .dims = small }, &why));
        try expectWhy(&why, "truncated");
        try f.tmp.dir.writeFile(io, .{ .sub_path = "card.bin", .data = good });
    }
    for ([_]struct { at: u64, bytes: []const u8, err: anyerror, says: []const u8 }{
        .{ .at = 0, .bytes = "X", .err = error.NotACardFile, .says = "not a card file" },
        .{ .at = 8, .bytes = &.{version + 1}, .err = error.CardFileVersion, .says = "version 3, this build reads version 2" },
        .{ .at = 8, .bytes = &.{version - 1}, .err = error.CardFileOld, .says = "version 1, older than this build's 2" },
        .{ .at = 70, .bytes = "x", .err = error.CardFileDamaged, .says = "header" },
        .{ .at = page + 40, .bytes = "~", .err = error.CardFileDamaged, .says = "index" },
    }) |x| {
        try f.damage(x.at, x.bytes, null);
        try t.expectError(x.err, f.open(.{ .dims = small }, &why));
        try expectWhy(&why, x.says);
        try f.tmp.dir.writeFile(io, .{ .sub_path = "card.bin", .data = good });
    }
    // sizes that a header with a right checksum must not lead astray
    const h = try Header.read(good[0..page], &why);
    for ([_]struct { field: enum { data_offset, index_bytes, tensors }, to: u64, err: anyerror }{
        .{ .field = .data_offset, .to = 0, .err = error.CardFileDamaged },
        .{ .field = .data_offset, .to = 1 << 40, .err = error.CardFileDamaged },
        .{ .field = .index_bytes, .to = std.math.maxInt(u64), .err = error.CardFileDamaged },
        .{ .field = .tensors, .to = std.math.maxInt(u32), .err = error.CardFileLayout },
    }) |x| {
        var bad = h;
        switch (x.field) {
            .data_offset => bad.data_offset = x.to,
            .index_bytes => bad.index_bytes = x.to,
            .tensors => bad.tensors = @intCast(x.to),
        }
        var head: [page]u8 = undefined;
        bad.write(&head);
        try f.damage(0, &head, null);
        try t.expectError(x.err, f.open(.{ .dims = small }, &why));
    }
    // a tail after the last tensor, which the header's length covers
    {
        var longer = h;
        longer.file_bytes += page;
        var head: [page]u8 = undefined;
        longer.write(&head);
        try f.damage(0, &head, null);
        try f.damage(0, "", longer.file_bytes);
        try t.expectError(error.CardFileLayout, f.open(.{ .dims = small }, &why));
        try expectWhy(&why, "with nothing after them");
        try f.tmp.dir.writeFile(io, .{ .sub_path = "card.bin", .data = good });
        var c = try f.open(.{ .dims = small }, &why);
        defer c.close(io);
        var pace: cache.Pace = .init(io, 0);
        try t.expectError(error.EmptyBuffer, c.verify(io, &.{}, &pace, &why));
    }
    // an index without one tensor, its checksums right
    const json = good[page..][0..@intCast(h.index_bytes)];
    const at = std.mem.indexOf(u8, json, "{\"name\": \"layers.2.attn.wq_b.T\"").?;
    const end = std.mem.indexOfScalarPos(u8, json, at, '\n').? + 1;
    @memset(json[at..end], ' ');
    var changed = h;
    changed.index_hash = XxHash64.hash(0, json);
    changed.write(good[0..page]);
    try f.tmp.dir.writeFile(io, .{ .sub_path = "card.bin", .data = good });
    try t.expectError(error.CardFileLayout, f.open(.{ .dims = small }, &why));
    try expectWhy(&why, "layers.2.attn.wq_b.T is missing");
}

test "what a rank cache is refused for: a missing tensor, a key that is not its index's, a cut file" {
    const t = std.testing;
    const io = t.io;
    var f: Fake = undefined;
    try f.init();
    defer f.deinit();
    var why: Why = .{};
    try f.put(.{ .leave_out = "layers.2.attn.kv_norm.weight|None" });
    try t.expectError(error.MissingTensor, f.write_(&why));
    try expectWhy(&why, "rank 0's cache has no layers.2.attn.kv_norm.weight");
    try f.put(.{ .name = "rank0of2-0123456789abcdef0123.bin" });
    why.len = 0;
    try t.expectError(error.WrongContentKey, f.write_(&why));
    try expectWhy(&why, "0123456789abcdef0123");
    try f.put(.{});
    const whole = f.paths[0];
    f.paths[0] = f.paths[1];
    try t.expectError(error.NotARankCacheName, f.write_(&why));
    f.paths[0] = whole;
    {
        var file = try Io.Dir.cwd().openFile(io, whole, .{ .mode = .read_write });
        defer file.close(io);
        try file.setLength(io, try file.length(io) - 100);
    }
    why.len = 0;
    try t.expectError(error.BadRankCache, f.write_(&why));
    try expectWhy(&why, "not a whole rank cache");
    try t.expectError(error.FileNotFound, f.tmp.dir.statFile(io, "card.bin", .{}));
}

test "one file as both rank caches, and a pipe as one, are refused" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const t = std.testing;
    const io = t.io;
    var f: Fake = undefined;
    try f.init();
    defer f.deinit();
    var why: Why = .{};
    const real = f.paths[1];
    try f.tmp.dir.symLink(io, std.fs.path.basename(f.paths[0]), "rank1of2-0123456789abcdef0123.bin", .{});
    f.paths[1] = try f.path("rank1of2-0123456789abcdef0123.bin");
    try t.expectError(error.SameRankCache, f.write_(&why));
    try expectWhy(&why, "the same file as rank 0's cache");
    f.paths[1] = real;
    const linux = std.os.linux;
    try t.expectEqual(.SUCCESS, linux.errno(linux.mknodat(f.tmp.dir.handle, "rank0of2-0123456789abcdef0123.bin", linux.S.IFIFO | 0o600, 0)));
    f.paths[0] = try f.path("rank0of2-0123456789abcdef0123.bin");
    try t.expectError(error.NotARegularFile, f.write_(&why));
}
