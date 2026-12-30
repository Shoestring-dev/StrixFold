//! Small rank caches of random tensors, for the tests of the card's weight file.
const std = @import("std");
const config = @import("../config.zig");
const rank_cache = @import("../rank_cache.zig");
const cache = @import("cache.zig");
const of = @import("cache_layout.zig");
const Io = std.Io;
const Dims = cache.Dims;
const File = cache.File;
const OpenOptions = cache.OpenOptions;
const Outcome = cache.Outcome;
const Pace = cache.Pace;
const Sources = cache.Sources;
const Why = cache.Why;
const ids = of.ids;

/// Small dimensions with every kind of layer: 0 window only, 1 with Engram, 2 a kv source of ratio 2, 3 one of ratio 1.
pub const small: Dims = .{
    .layers = 4,
    .hidden = 256,
    .vocab = 512,
    .heads = 16,
    .head_dim = 32,
    .q_lora = 128,
    .o_lora = 128,
    .o_groups = 8,
    .experts = 6,
    .expert_width = 256,
    .index_heads = 4,
    .index_head_dim = 128,
    .hc = 4,
    .engram_in = 64,
    .ratios = blk: {
        var r: [config.max_layers]u8 = @splat(0);
        r[2] = 2;
        r[3] = 1;
        break :blk r;
    },
    .kv_sources = ids(&.{ 2, 3 }),
    .index_sources = ids(&.{ 2, 3 }),
    .engram_layers = ids(&.{1}),
};

/// Both ranks' caches in a temporary folder: random tensors (fp32 values exact in fp16), shared scales equal.
pub const Fake = struct {
    tmp: std.testing.TmpDir,
    arena: std.heap.ArenaAllocator,
    root: []const u8 = "",
    paths: [2][]const u8 = undefined,
    values: std.StringHashMapUnmanaged([]const u8) = .empty,

    const Change = struct { rank: u1 = 0, leave_out: ?[]const u8 = null, flip: ?[]const u8 = null, flip_at: usize = 0, name: ?[]const u8 = null };

    pub fn init(f: *Fake) !void {
        f.* = .{ .tmp = std.testing.tmpDir(.{ .iterate = true }), .arena = .init(std.testing.allocator) };
        f.root = try std.fmt.allocPrint(f.arena.allocator(), ".zig-cache/tmp/{s}", .{&f.tmp.sub_path});
        for (0..2) |r| try f.put(.{ .rank = @intCast(r) });
    }

    pub fn deinit(f: *Fake) void {
        f.arena.deinit();
        f.tmp.cleanup();
    }

    /// Writes one rank's cache, with the change asked for; its path goes into `paths`.
    pub fn put(f: *Fake, c: Change) !void {
        const a = f.arena.allocator();
        const io = std.testing.io;
        const specs = try of.layout(a, small);
        var body: std.ArrayList(u8) = .empty;
        var index: Io.Writer.Allocating = .init(a);
        try index.writer.writeByte('[');
        var n: usize = 0;
        // the embedding first, as in a real cache: never copied, and the offsets do not start at 0
        try body.appendNTimes(a, 0xee, 512 * 256 * 2);
        try rank_cache.writeRow(&index.writer, "embed.weight|None", .bf16, &.{ 512, 256 }, 0, body.items.len);
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        for (specs) |s| for (0..s.src.len + 1) |i| {
            const x = if (i < s.src.len) s.src[i] else if (s.twin) |t| t.* else continue;
            if (x.rank != c.rank or (try seen.getOrPut(a, x.key)).found_existing) continue;
            n += 1;
            if (c.leave_out) |k| if (std.mem.eql(u8, k, x.key)) continue;
            var shape = x.shape;
            if (x.dims == 3) shape[2] = if (std.mem.indexOf(u8, x.key, "layers.1.") != null) 80 else 96;
            var len: usize = x.dtype.size();
            for (shape[0..x.dims]) |d| len *= d;
            const at = body.items.len;
            var rng: std.Random.DefaultPrng = .init(std.hash.Wyhash.hash(if (s.twin != null) 7 else c.rank, if (s.twin != null) s.name else x.key));
            if (x.dtype == .f32) {
                for (0..len / 4) |_| try body.appendSlice(a, std.mem.asBytes(&@as(f32, @as(f16, @floatFromInt(rng.random().intRangeAtMost(i16, -2000, 2000))) / 512)));
            } else rng.random().bytes(try body.addManyAsSlice(a, len));
            if (c.flip) |k| if (std.mem.eql(u8, k, x.key)) {
                body.items[at + @min(c.flip_at, len - 1)] ^= 1;
            };
            try f.values.put(a, try std.fmt.allocPrint(a, "{d} {s}", .{ c.rank, x.key }), try a.dupe(u8, body.items[at..]));
            try index.writer.writeAll(", ");
            try rank_cache.writeRow(&index.writer, x.key, x.dtype, shape[0..x.dims], at, len);
        };
        try std.testing.expect(n > 0);
        try index.writer.writeByte(']');
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(index.written(), &digest, .{});
        const hex = std.fmt.bytesToHex(digest, .lower);
        const name = c.name orelse try std.fmt.allocPrint(a, "rank{d}of2-{s}.bin", .{ c.rank, hex[0..20] });
        var word: [8]u8 = undefined;
        std.mem.writeInt(u64, &word, body.items.len, .little);
        try body.appendSlice(a, index.written());
        try body.appendSlice(a, &word);
        try body.appendSlice(a, rank_cache.magic);
        try f.tmp.dir.writeFile(io, .{ .sub_path = name, .data = body.items });
        f.paths[c.rank] = try f.path(name);
    }

    /// A rank's fingerprint, made with no other rank's cache in the folder.
    pub fn print(f: *Fake, rank: u1, why: *Why) !u64 {
        const io = std.testing.io;
        const other = std.fs.path.basename(f.paths[1 - rank]);
        try f.tmp.dir.rename(other, f.tmp.dir, "away", io);
        defer f.tmp.dir.rename("away", f.tmp.dir, other, io) catch {};
        const file = try Io.Dir.cwd().openFile(io, f.paths[rank], .{});
        defer file.close(io);
        var ix = try rank_cache.open(std.testing.allocator, io, f.tmp.dir, std.fs.path.basename(f.paths[rank]));
        defer ix.deinit();
        return cache.fingerprint(std.testing.allocator, io, file, &ix, rank, small, why);
    }

    pub fn path(f: *Fake, name: []const u8) ![]const u8 {
        return std.fs.path.join(f.arena.allocator(), &.{ f.root, name });
    }

    pub fn write_(f: *Fake, why: *Why) !Outcome {
        const io = std.testing.io;
        var s: Sources = try .open(std.testing.allocator, io, f.paths, small, why);
        defer s.close(io);
        var pace: Pace = .init(io, 0);
        return cache.write(std.testing.allocator, io, try f.path("card.bin"), small, &s, &pace, .{}, why);
    }

    pub fn open(f: *Fake, o: OpenOptions, why: *Why) !File {
        why.len = 0;
        return .open(std.testing.allocator, std.testing.io, try f.path("card.bin"), o, why);
    }

    /// Changes the written card file: bytes from `at`, or its length.
    pub fn damage(f: *Fake, at: u64, bytes: []const u8, length: ?u64) !void {
        const io = std.testing.io;
        var file = try f.tmp.dir.openFile(io, "card.bin", .{ .mode = .read_write });
        defer file.close(io);
        if (length) |n| return file.setLength(io, n);
        try file.writePositionalAll(io, bytes, at);
    }

    pub fn value(f: *Fake, rank: u1, key: []const u8) []const u8 {
        var buf: [256]u8 = undefined;
        return f.values.get(std.fmt.bufPrint(&buf, "{d} {s}", .{ rank, key }) catch unreachable).?;
    }
};

pub fn expectWhy(why: *const Why, part: []const u8) !void {
    if (std.mem.indexOf(u8, why.text(), part) == null) {
        std.debug.print("the reason \"{s}\" does not name \"{s}\"\n", .{ why.text(), part });
        return error.TestUnexpectedResult;
    }
}
