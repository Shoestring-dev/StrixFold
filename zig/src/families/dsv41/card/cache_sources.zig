//! The two rank caches a card file is made from: finding its tensors in them, and their fingerprints.
const std = @import("std");
const builtin = @import("builtin");
const rank_cache = @import("../rank_cache.zig");
const cache_file = @import("cache_file.zig");
const of = @import("cache_layout.zig");
const Io = std.Io;
const cache_io = @import("cache_io.zig");
const XxHash64 = cache_io.XxHash64;
const Why = cache_file.Why;
const Key = cache_file.Key;
const Dims = of.Dims;
const Spec = of.Spec;

/// The content key in a rank cache's name (rank{r}of2-<key>.bin).
pub fn sourceKey(path: []const u8, rank: u1) !Key {
    const base = std.fs.path.basename(path);
    var buf: [16]u8 = undefined;
    const prefix = try std.fmt.bufPrint(&buf, "rank{d}of2-", .{rank});
    if (base.len != prefix.len + 20 + 4 or !std.mem.startsWith(u8, base, prefix) or !std.mem.endsWith(u8, base, ".bin")) return error.NotARankCacheName;
    return base[prefix.len..][0..20].*;
}

/// Places of a source in a fingerprint, spread from its start to its end; a source no longer than all is read whole.
const print_places = 8;
pub const print_bytes = 4096;
/// Reads at once: a cold SSD answers many small reads in the time of a few.
const print_threads = 16;

/// Finds the rank's sources in its cache's index: their places, and the trellis widths.
fn resolve(specs: []Spec, rank: u1, ix: *const rank_cache.Index, why: *Why) !void {
    for (specs) |*s| {
        for (0..s.src.len + 1) |i| {
            const x = if (i < s.src.len) &s.src[i] else s.twin orelse continue;
            if (x.rank != rank) continue;
            const e = ix.get(x.key) orelse {
                why.set("rank {d}'s cache has no {s}", .{ rank, x.key });
                return error.MissingTensor;
            };
            var ok = e.dtype == x.dtype and e.rank == x.dims;
            if (ok) for (e.shape[0..e.rank], x.shape[0..x.dims]) |have, want| {
                ok = ok and (have == want or (want == 0 and have % 8 == 0 and of.wordsOk(have / 2)));
            };
            if (!ok) {
                why.set("rank {d}'s {s} is {t} {any}, not {t} {any}", .{ rank, x.key, e.dtype, e.shape[0..e.rank], x.dtype, x.shape[0..x.dims] });
                return error.UnexpectedTensor;
            }
            if (e.offset > ix.data_end or e.bytes > ix.data_end - e.offset) {
                why.set("rank {d}'s {s} does not lie inside its cache", .{ rank, x.key });
                return error.BadRankCache;
            }
            x.shape = e.shape;
            x.offset = e.offset;
            x.bytes = e.bytes;
            if (s.trellis()) {
                const words = e.shape[2] / 2;
                if (s.shape[3] != 0 and s.shape[3] != words) {
                    why.set("{s}: the ranks' halves have different widths", .{s.name});
                    return error.UnexpectedTensor;
                }
                s.shape[3] = words;
            }
        }
    }
}

/// One read of a fingerprint, and its hash.
const Sample = struct { offset: u64, len: usize, hash: u64 = 0 };

const Sampler = struct {
    io: Io,
    file: Io.File,
    samples: []Sample,
    next: std.atomic.Value(usize) = .init(0),
    failed: std.atomic.Value(bool) = .init(false),

    fn run(p: *Sampler) void {
        var buf: [print_places * print_bytes]u8 = undefined;
        while (!p.failed.load(.monotonic)) {
            const i = p.next.fetchAdd(1, .monotonic);
            if (i >= p.samples.len) return;
            const x = &p.samples[i];
            const n = p.file.readPositionalAll(p.io, buf[0..x.len], x.offset) catch 0;
            if (n != x.len) return p.failed.store(true, .monotonic);
            x.hash = XxHash64.hash(0, buf[0..n]);
        }
    }
};

/// The hash of the samples' hashes, in the layout's order whichever thread read them. Scales both ranks hold count too.
fn printOf(gpa: std.mem.Allocator, io: Io, file: Io.File, specs: []const Spec, rank: u1, why: *Why) !u64 {
    var samples: std.ArrayList(Sample) = .empty;
    defer samples.deinit(gpa);
    for (specs) |s| for (0..s.src.len + 1) |i| {
        const x = if (i < s.src.len) s.src[i] else if (s.twin) |t| t.* else continue;
        if (x.rank != rank) continue;
        if (x.bytes <= print_places * print_bytes) {
            try samples.append(gpa, .{ .offset = x.offset, .len = @intCast(x.bytes) });
        } else for (0..print_places) |k| {
            try samples.append(gpa, .{ .offset = x.offset + (x.bytes - print_bytes) * k / (print_places - 1), .len = print_bytes });
        }
    };
    var p: Sampler = .{ .io = io, .file = file, .samples = samples.items };
    var threads: [print_threads - 1]std.Thread = undefined;
    var started: usize = 0;
    // a thread that does not start leaves its reads to the others: this one takes part
    for (&threads) |*t| {
        t.* = std.Thread.spawn(.{}, Sampler.run, .{&p}) catch break;
        started += 1;
    }
    p.run();
    for (threads[0..started]) |t| t.join();
    if (p.failed.load(.monotonic)) {
        why.set("rank {d}'s cache cannot be read whole for its fingerprint", .{rank});
        return error.ShortRead;
    }
    var h: XxHash64 = .init(0);
    for (samples.items) |x| h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, x.hash)));
    return h.final();
}

/// The fingerprint of rank `rank`'s open cache: header.prints[rank] of a file made from it. A sample, not every byte.
pub fn fingerprint(gpa: std.mem.Allocator, io: Io, cache: Io.File, ix: *const rank_cache.Index, rank: u1, d: Dims, why: *Why) !u64 {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const specs = try of.layout(arena.allocator(), d);
    try resolve(specs, rank, ix, why);
    return printOf(gpa, io, cache, specs, rank, why);
}

/// Both ranks' caches, open, and the card file's tensors resolved in them.
pub const Sources = struct {
    arena: std.heap.ArenaAllocator,
    files: [2]Io.File,
    keys: [2]Key,
    prints: [2]u64,
    specs: []Spec,

    /// Opens the two rank caches: their names' keys must be their indexes' hashes, every tensor there and as expected.
    pub fn open(gpa: std.mem.Allocator, io: Io, paths: [2][]const u8, d: Dims, why: *Why) !Sources {
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const specs = try of.layout(arena.allocator(), d);
        var out: Sources = .{ .arena = undefined, .files = undefined, .keys = undefined, .prints = undefined, .specs = specs };
        var opened: usize = 0;
        errdefer for (out.files[0..opened]) |f| f.close(io);
        for (paths, 0..) |path, i| {
            const rank: u1 = @intCast(i);
            out.keys[i] = sourceKey(path, rank) catch |err| {
                why.set("{s} is not named rank{d}of2-<20 hex digits>.bin", .{ path, i });
                return err;
            };
            const file = cache_io.openRegular(io, path) catch |err| {
                why.set("cannot open {s}: {t}", .{ path, err });
                return err;
            };
            out.files[i] = file;
            opened += 1;
            if (i == 1 and try cache_io.sameFile(io, out.files[0], file)) {
                why.set("{s} is the same file as rank 0's cache", .{path});
                return error.SameRankCache;
            }
            // the reads skip through the file: no read-ahead past them
            if (builtin.os.tag == .linux) _ = std.os.linux.fadvise(file.handle, 0, 0, std.os.linux.POSIX_FADV.RANDOM);
            var ix = readIndex(gpa, io, file, &out.keys[i], why) catch |err| {
                if (why.len == 0) why.set("{s} is not a whole rank cache: {t}", .{ path, err });
                return err;
            };
            defer ix.deinit();
            try resolve(specs, rank, &ix, why);
            out.prints[i] = try printOf(gpa, io, file, specs, rank, why);
        }
        out.arena = arena;
        return out;
    }

    /// rank_cache.open's index, its JSON's SHA-256 checked against the name's key.
    fn readIndex(gpa: std.mem.Allocator, io: Io, file: Io.File, key: *const Key, why: *Why) !rank_cache.Index {
        const len = try file.length(io);
        var tail: [16]u8 = undefined;
        if (len < 16 or try file.readPositionalAll(io, &tail, len - 16) != 16 or !std.mem.eql(u8, tail[8..], rank_cache.magic)) return error.BadRankCache;
        const at = std.mem.readInt(u64, tail[0..8], .little);
        if (at > len - 16 or len - 16 - at > 1 << 30) return error.BadRankCache;
        const json = try gpa.alloc(u8, @intCast(len - 16 - at));
        defer gpa.free(json);
        if (try file.readPositionalAll(io, json, at) != json.len) return error.BadRankCache;
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(json, &digest, .{});
        const hex = std.fmt.bytesToHex(digest, .lower);
        if (!std.mem.eql(u8, hex[0..20], key)) {
            why.set("the cache named {s} holds an index with the key {s}", .{ key, hex[0..20] });
            return error.WrongContentKey;
        }
        return rank_cache.parseIndex(gpa, json, at);
    }

    pub fn close(s: *Sources, io: Io) void {
        for (s.files) |f| f.close(io);
        s.arena.deinit();
        s.* = undefined;
    }
};
