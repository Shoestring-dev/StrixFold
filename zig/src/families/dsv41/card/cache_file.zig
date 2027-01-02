//! The card file itself: its header and index, and opening it with the checks of every start.
const std = @import("std");
const config = @import("../config.zig");
const DType = @import("../rank_cache.zig").DType;
const cache_io = @import("cache_io.zig");
const of = @import("cache_layout.zig");
const Io = std.Io;
const XxHash64 = cache_io.XxHash64;
const Pace = cache_io.Pace;
const Dims = of.Dims;
const Role = of.Role;
const Proj = of.Proj;
const page = cache_io.page;
/// More than any index of this layout takes.
const most_index_bytes = 16 << 20;

pub const magic = "TFDSCARD";
/// Goes up when the file's bytes change: a file of another version is refused.
pub const version = 2;
/// A tensor's alignment in the data region, and so on the card.
pub const alignment = 256;
/// Why a file or a source was refused, for the caller's log line.
pub const Why = config.Why;
pub const Key = [20]u8;

/// The first 4,096 bytes, little-endian: magic, version, the fields below, zeros, and last the hash of all before it.
pub const Header = struct {
    tensors: u32,
    file_bytes: u64,
    /// The index follows the header: a JSON list of {name, dtype, shape, offset, bytes, xxh64}, in the data's order.
    index_bytes: u64,
    /// The tensors, each at a multiple of `alignment` from here: the region goes to the card as one allocation.
    data_offset: u64,
    /// The two rank caches' content keys. A key hashes a cache's index only, so two packs of one layout share it.
    keys: [2]Key,
    /// The two caches' fingerprints (cache_sources.zig): a sample of their weights, which tells such packs apart.
    prints: [2]u64,
    index_hash: u64,

    pub fn write(h: Header, out: *[page]u8) void {
        @memset(out, 0);
        @memcpy(out[0..8], magic);
        std.mem.writeInt(u32, out[8..12], version, .little);
        std.mem.writeInt(u32, out[12..16], h.tensors, .little);
        inline for (.{ h.file_bytes, h.index_bytes, h.data_offset, h.prints[0], h.prints[1], h.index_hash }, 0..) |v, i| std.mem.writeInt(u64, out[16 + 8 * i ..][0..8], v, .little);
        @memcpy(out[64..84], &h.keys[0]);
        @memcpy(out[84..104], &h.keys[1]);
        std.mem.writeInt(u64, out[page - 8 ..], XxHash64.hash(0, out[0 .. page - 8]), .little);
    }

    pub fn read(in: *const [page]u8, why: *Why) !Header {
        if (!std.mem.eql(u8, in[0..8], magic)) {
            why.set("it does not begin with {s}: not a card file", .{magic});
            return error.NotACardFile;
        }
        const v = std.mem.readInt(u32, in[8..12], .little);
        if (v < version) {
            why.set("format version {d}, older than this build's {d}: write the file again with this build's tool", .{ v, version });
            return error.CardFileOld;
        }
        if (v != version) {
            why.set("format version {d}, this build reads version {d}: write the file again with this build's tool", .{ v, version });
            return error.CardFileVersion;
        }
        if (std.mem.readInt(u64, in[page - 8 ..], .little) != XxHash64.hash(0, in[0 .. page - 8])) {
            why.set("the header's checksum is wrong: the file is damaged", .{});
            return error.CardFileDamaged;
        }
        var n: [6]u64 = undefined;
        for (&n, 0..) |*x, i| x.* = std.mem.readInt(u64, in[16 + 8 * i ..][0..8], .little);
        return .{ .tensors = std.mem.readInt(u32, in[12..16], .little), .file_bytes = n[0], .index_bytes = n[1], .data_offset = n[2], .prints = .{ n[3], n[4] }, .index_hash = n[5], .keys = .{ in[64..84].*, in[84..104].* } };
    }
};

/// One tensor of an open file. `offset` counts from the data region's start (File.data).
pub const Tensor = struct {
    name: []const u8,
    dtype: DType,
    rank: u8,
    shape: [4]usize,
    offset: u64,
    bytes: u64,
    xxh64: u64,
};

/// A linear's place in the data region and its shape (K2: half bits a weight).
pub const Linear = struct { T: u64, suh: u64, svh: u64, K: usize, N: usize, K2: usize };

const Row = struct { name: []const u8, dtype: []const u8, shape: []const usize, offset: u64, bytes: u64, xxh64: []const u8 };

pub fn writeIndex(w: *Io.Writer, tensors: []const Tensor) !void {
    try w.writeByte('[');
    for (tensors, 0..) |t, i| {
        try w.print("{s}{{\"name\": \"{s}\", \"dtype\": \"{s}\", \"shape\": [", .{ if (i > 0) ",\n" else "", t.name, t.dtype.name() });
        for (t.shape[0..t.rank], 0..) |x, k| try w.print("{s}{d}", .{ if (k > 0) ", " else "", x });
        try w.print("], \"offset\": {d}, \"bytes\": {d}, \"xxh64\": \"{x:0>16}\"}}", .{ t.offset, t.bytes, t.xxh64 });
    }
    try w.writeAll("]\n");
}

pub const OpenOptions = struct {
    dims: Dims = .flash,
    /// The content keys the file must have been made from (sourceKey of the ranks' cache names); null: not checked.
    keys: [2]?Key = .{ null, null },
};

/// An open card file, mapped read-only.
pub const File = struct {
    arena: std.heap.ArenaAllocator,
    file: Io.File,
    map: []align(std.heap.page_size_min) const u8,
    header: Header,
    tensors: []const Tensor,
    slots: []const u16,
    layers: usize,

    /// Opens and maps the file at `path`; checks all but the tensors' bytes (check, verify). `why`: what is wrong.
    pub fn open(gpa: std.mem.Allocator, io: Io, path: []const u8, o: OpenOptions, why: *Why) !File {
        const file = cache_io.openRegular(io, path) catch |err| {
            why.set("cannot open it: {t}", .{err});
            return err;
        };
        errdefer file.close(io);
        return from(gpa, io, file, o, why);
    }

    /// The header of the open `file`, its own checksum right; the length may still not be the one it says.
    pub fn readHeader(io: Io, file: Io.File, why: *Why) !Header {
        var head: [page]u8 = @splat(0);
        const got = file.readPositionalAll(io, &head, 0) catch |err| {
            why.set("cannot read it: {t}", .{err});
            return err;
        };
        if (got < page and std.mem.startsWith(u8, &head, magic)) {
            why.set("{d} bytes, less than a header: the file is truncated", .{got});
            return error.CardFileTruncated;
        }
        return Header.read(&head, why);
    }

    /// open for a file that is open already: it stays the caller's on an error, and with release.
    pub fn from(gpa: std.mem.Allocator, io: Io, file: Io.File, o: OpenOptions, why: *Why) !File {
        const h = try readHeader(io, file, why);
        const len = try file.length(io);
        if (len != h.file_bytes) {
            why.set("{d} bytes, the header says {d}: the file is {s}", .{ len, h.file_bytes, if (len < h.file_bytes) "truncated" else "damaged" });
            return if (len < h.file_bytes) error.CardFileTruncated else error.CardFileDamaged;
        }
        for (o.keys, h.keys, 0..) |want, have, r| if (want) |k| if (!std.mem.eql(u8, &k, &have)) {
            why.set("made from rank {d}'s cache {s}, not {s}", .{ r, &have, &k });
            return error.CardFileOtherSource;
        };
        if (h.data_offset < page or h.data_offset % page != 0 or h.data_offset > len or h.index_bytes > @min(h.data_offset - page, most_index_bytes)) {
            why.set("the header's sizes contradict each other", .{});
            return error.CardFileDamaged;
        }
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const specs = try of.layout(a, o.dims);
        if (h.tensors != specs.len) {
            why.set("{d} tensors, the layout has {d}", .{ h.tensors, specs.len });
            return error.CardFileLayout;
        }
        const json = try a.alloc(u8, @intCast(h.index_bytes));
        if (try file.readPositionalAll(io, json, page) != json.len or XxHash64.hash(0, json) != h.index_hash) {
            why.set("the index's checksum is wrong: the file is damaged", .{});
            return error.CardFileDamaged;
        }
        const rows = std.json.parseFromSliceLeaky([]const Row, a, json, .{}) catch |err| {
            why.set("the index does not parse: {t}", .{err});
            return error.CardFileDamaged;
        };
        const tensors = try a.alloc(Tensor, specs.len);
        const slots = try a.alloc(u16, (o.dims.layers + 1) * of.n_slots);
        @memset(slots, std.math.maxInt(u16));
        var at: u64 = 0;
        for (specs, 0..) |s, i| {
            if (i >= rows.len or !std.mem.eql(u8, rows[i].name, s.name)) {
                why.set("tensor {s} is missing ({s} in its place)", .{ s.name, if (i < rows.len) rows[i].name else "the index's end" });
                return error.CardFileLayout;
            }
            const r = rows[i];
            const dtype = DType.parse(r.dtype);
            var ok = dtype == s.dtype and r.shape.len == s.dims;
            if (ok) for (r.shape, s.shape[0..s.dims], 0..) |x, y, k| {
                ok = ok and (x == y or (s.trellis() and k == 3 and of.wordsOk(x)));
            };
            if (!ok) {
                why.set("tensor {s} is {s} {any}, not what the kernels read ({s} {any})", .{ s.name, r.dtype, r.shape, s.dtype.name(), s.shape[0..s.dims] });
                return error.CardFileLayout;
            }
            var bytes: u64 = s.dtype.size();
            for (r.shape) |x| bytes *= x;
            if (r.offset != at or r.bytes != bytes or at + bytes > len - h.data_offset) {
                why.set("tensor {s}'s place, {d} + {d} bytes, is not the layout's", .{ s.name, r.offset, r.bytes });
                return error.CardFileLayout;
            }
            at = std.mem.alignForward(u64, at + bytes, alignment);
            tensors[i] = .{ .name = s.name, .dtype = s.dtype, .rank = s.dims, .shape = of.Layout.shape4(r.shape), .offset = r.offset, .bytes = bytes, .xxh64 = std.fmt.parseInt(u64, r.xxh64, 16) catch return error.CardFileDamaged };
            slots[(if (s.layer) |l| l else o.dims.layers) * of.n_slots + s.slot] = @intCast(i);
        }
        if (rows.len != specs.len or len != std.mem.alignForward(u64, h.data_offset + at, page)) {
            why.set("{d} tensors in {d} bytes, not the layout's {d} with nothing after them", .{ rows.len, len, specs.len });
            return error.CardFileLayout;
        }
        const map = try std.posix.mmap(null, std.math.cast(usize, len) orelse return error.FileTooBig, .{ .READ = true }, .{ .TYPE = .SHARED }, file.handle, 0);
        return .{ .arena = arena, .file = file, .map = map, .header = h, .tensors = tensors, .slots = slots, .layers = o.dims.layers };
    }

    pub fn close(f: *File, io: Io) void {
        const file = f.file;
        f.release();
        file.close(io);
    }

    /// close, but the file itself stays open.
    pub fn release(f: *File) void {
        std.posix.munmap(f.map);
        f.arena.deinit();
        f.* = undefined;
    }

    /// The data region: what one allocation on the card holds, tensors at their offsets.
    pub fn data(f: *const File) []const u8 {
        return f.map[@intCast(f.header.data_offset)..];
    }

    pub fn bytesOf(f: *const File, t: *const Tensor) []const u8 {
        return f.data()[@intCast(t.offset)..][0..@intCast(t.bytes)];
    }

    fn find(f: *const File, layer: ?usize, slot: u8) ?*const Tensor {
        if (layer) |l| if (l >= f.layers) return null;
        const i = f.slots[(layer orelse f.layers) * of.n_slots + slot];
        return if (i == std.math.maxInt(u16)) null else &f.tensors[i];
    }

    /// The tensor of `role` in `layer` (null: outside the layers, norm); null when the layer has none.
    pub fn tensor(f: *const File, layer: ?usize, role: Role) ?*const Tensor {
        return f.find(layer, @backingInt(role));
    }

    /// The linear `p` of `layer` (null: outside the layers, head); null when the layer has none.
    pub fn linear(f: *const File, layer: ?usize, p: Proj) ?Linear {
        const T = f.find(layer, of.partSlot(p, .T)) orelse return null;
        const svh = f.find(layer, of.partSlot(p, .svh)) orelse return null;
        const k = T.shape[1] * 16;
        const suh = if (p.slice()) |g| (f.tensor(layer, .wo_a_suh) orelse return null).offset + g * k * 2 else (f.find(layer, of.partSlot(p, .suh)) orelse return null).offset;
        return .{ .T = T.offset, .suh = suh, .svh = svh.offset, .K = k, .N = T.shape[0] * 128, .K2 = T.shape[3] / 4 };
    }

    /// Whether the tensor's bytes are the ones the tool wrote: called on each tensor before its upload.
    pub fn check(f: *const File, t: *const Tensor, why: *Why) !void {
        if (XxHash64.hash(0, f.bytesOf(t)) != t.xxh64) {
            why.set("tensor {s}'s checksum is wrong: the file is damaged", .{t.name});
            return error.CardFileDamaged;
        }
    }

    /// Every tensor's checksum, by reads of `buf` that leave nothing in the page cache.
    pub fn verify(f: *const File, io: Io, buf: []u8, pace: *Pace, why: *Why) !void {
        if (buf.len == 0) return error.EmptyBuffer;
        for (f.tensors) |*t| {
            var h: XxHash64 = .init(0);
            var done: u64 = 0;
            while (done < t.bytes) {
                const n: usize = @intCast(@min(buf.len, t.bytes - done));
                try cache_io.readAt(f.file, io, buf[0..n], f.header.data_offset + t.offset + done, pace);
                h.update(buf[0..n]);
                done += n;
            }
            if (h.final() != t.xxh64) {
                why.set("tensor {s}'s checksum is wrong: the file is damaged", .{t.name});
                return error.CardFileDamaged;
            }
        }
    }
};
