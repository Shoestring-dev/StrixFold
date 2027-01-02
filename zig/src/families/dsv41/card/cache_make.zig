//! Writing the card file from the two rank caches, and comparing one with them.
const std = @import("std");
const cache_file = @import("cache_file.zig");
const cache_io = @import("cache_io.zig");
const of = @import("cache_layout.zig");
const Io = std.Io;
const XxHash64 = cache_io.XxHash64;
const Pace = cache_io.Pace;
const drop = cache_io.drop;
const page = cache_io.page;
const alignment = cache_file.alignment;
const File = cache_file.File;
const Header = cache_file.Header;
const Tensor = cache_file.Tensor;
const Why = cache_file.Why;
const Dims = of.Dims;
const Source = of.Source;
const Spec = of.Spec;
const Sources = @import("cache_sources.zig").Sources;

/// Memory the writer holds besides the indexes: one piece of a tensor, and the reads it is made from.
const piece_bytes = 16 << 20;
const read_bytes = 4 << 20;
/// Written bytes between two syncs: what may wait in memory to reach the disk.
const sync_bytes = 64 << 20;

/// Makes the tensors' bytes from the sources, in order, a piece at a time.
pub const Maker = struct {
    io: Io,
    s: *const Sources,
    pace: *Pace,
    piece: []u8,
    in: []u8,
    /// Where the bytes go: the file at `at`, or nowhere (compare: only the hash).
    out: ?Io.File,
    at: u64 = 0,
    unsynced: u64 = 0,
    hash: XxHash64 = undefined,

    pub fn init(gpa: std.mem.Allocator, io: Io, s: *const Sources, pace: *Pace, out: ?Io.File) !Maker {
        const piece = try gpa.alloc(u8, piece_bytes);
        errdefer gpa.free(piece);
        return .{ .io = io, .s = s, .pace = pace, .piece = piece, .in = try gpa.alloc(u8, read_bytes), .out = out };
    }

    pub fn deinit(m: *Maker, gpa: std.mem.Allocator) void {
        gpa.free(m.piece);
        gpa.free(m.in);
    }

    fn read(m: *Maker, x: *const Source, buf: []u8, from: u64) !void {
        std.debug.assert(from + buf.len <= x.bytes);
        try cache_io.readAt(m.s.files[x.rank], m.io, buf, x.offset + from, m.pace);
    }

    fn emit(m: *Maker, bytes: []const u8) !void {
        m.hash.update(bytes);
        const f = m.out orelse return;
        try f.writePositionalAll(m.io, bytes, m.at);
        m.at += bytes.len;
        m.unsynced += bytes.len;
        m.pace.step(bytes.len);
        if (m.unsynced >= sync_bytes) {
            try f.sync(m.io);
            drop(f, 0, m.at);
            m.unsynced = 0;
        }
    }

    /// One tensor, its hash returned.
    fn run(m: *Maker, t: *const Spec, why: *Why) !u64 {
        m.hash = .init(0);
        switch (t.op) {
            .join => for (t.src) |*x| {
                var done: u64 = 0;
                while (done < x.bytes) {
                    const b = m.piece[0..@intCast(@min(m.in.len, x.bytes - done))];
                    try m.read(x, b, done);
                    if (t.twin) |y| {
                        try m.read(y, m.in[0..b.len], done);
                        if (!std.mem.eql(u8, b, m.in[0..b.len])) {
                            why.set("{s}: the two ranks' copies differ: their caches are not of one checkpoint", .{t.name});
                            return error.RanksDiffer;
                        }
                    }
                    try m.emit(b);
                    done += b.len;
                }
            },
            .half => {
                const x = &t.src[0];
                var done: u64 = 0;
                while (done < x.bytes) {
                    const b = m.in[0..@intCast(@min(m.in.len, x.bytes - done))];
                    try m.read(x, b, done);
                    for (0..b.len / 4) |i| {
                        const v: f32 = @bitCast(std.mem.readInt(u32, b[4 * i ..][0..4], .little));
                        std.mem.writeInt(u16, m.piece[2 * i ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little);
                    }
                    try m.emit(m.piece[0 .. b.len / 2]);
                    done += b.len;
                }
            },
            .product => {
                var done: u64 = 0;
                while (done < t.src[0].bytes) {
                    const b = m.in[0..@intCast(@min(m.in.len, t.src[0].bytes - done))];
                    const p = m.piece[0..b.len];
                    try m.read(&t.src[0], p, done);
                    try m.read(&t.src[1], b, done);
                    for (0..b.len / 4) |i| {
                        const q: f32 = @bitCast(std.mem.readInt(u32, p[4 * i ..][0..4], .little));
                        const k: f32 = @bitCast(std.mem.readInt(u32, b[4 * i ..][0..4], .little));
                        std.mem.writeInt(u32, p[4 * i ..][0..4], @bitCast(q * k), .little);
                    }
                    try m.emit(p);
                    done += b.len;
                }
            },
            .strips, .strips_k, .strips_n => try m.strips(t),
        }
        return m.hash.final();
    }

    /// The joined halves as strips: rows [K / 16] of cells [N / 128] become blocks [N / 128] of rows. A cell: 8 tiles.
    fn strips(m: *Maker, t: *const Spec) !void {
        const cell = t.shape[3] * 4 * 8;
        const rows = t.shape[1];
        const cols = t.shape[0];
        const most = @min(m.piece.len / (rows * cell), m.in.len / cell);
        if (most == 0) return error.TensorTooLarge;
        // a half of the columns is whole blocks: each comes from one source
        const per = if (t.op == .strips_n) cols / 2 else cols;
        var j: usize = 0;
        while (j < cols) {
            const n = @min(most, per - j % per);
            const parts = if (t.op == .strips_n) t.src[j / per ..][0..1] else t.src;
            var row: usize = 0;
            for (parts) |*x| {
                const width = x.shape[1] / 8;
                const take = if (n == width) m.in.len / (n * cell) else 1; // rows a read
                var i: usize = 0;
                while (i < x.shape[0]) {
                    const k = @min(take, x.shape[0] - i);
                    const b = m.in[0 .. k * n * cell];
                    try m.read(x, b, (i * width + j % per) * cell);
                    for (0..k) |r| for (0..n) |c| {
                        @memcpy(m.piece[(c * rows + row + r) * cell ..][0..cell], b[(r * n + c) * cell ..][0..cell]);
                    };
                    i += k;
                    row += k;
                }
            }
            std.debug.assert(row == rows);
            try m.emit(m.piece[0 .. n * rows * cell]);
            j += n;
        }
    }
};

/// Whether every tensor of `f` is what its sources give today, made again from them (reads their part of both caches).
pub fn compare(gpa: std.mem.Allocator, io: Io, f: *const File, s: *const Sources, pace: *Pace, why: *Why) !void {
    try sameSources(&f.header, s, why);
    var m: Maker = try .init(gpa, io, s, pace, null);
    defer m.deinit(gpa);
    for (s.specs, f.tensors) |*x, t| if (try m.run(x, why) != t.xxh64) {
        why.set("tensor {s} is not what the rank caches give", .{t.name});
        return error.CardFileOtherSource;
    };
}

/// Whether a file's header names these two caches: their keys and their fingerprints.
fn sameSources(h: *const Header, s: *const Sources, why: *Why) !void {
    for (0..2) |r| {
        if (!std.mem.eql(u8, &h.keys[r], &s.keys[r])) {
            why.set("made from rank {d}'s cache {s}, not {s}", .{ r, &h.keys[r], &s.keys[r] });
            return error.CardFileOtherSource;
        }
        if (h.prints[r] != s.prints[r]) {
            why.set("made from another cache of rank {d} with the same key {s}: the weights differ", .{ r, &s.keys[r] });
            return error.CardFileOtherSource;
        }
    }
}

pub const Outcome = enum { written, kept, replaced };

pub const WriteOptions = struct {
    /// Read the new file back from the disk and check every tensor before it takes its name.
    read_back: bool = true,
};

/// Writes the card file at `path`. A good one of these sources is kept, a damaged one replaced, any other file refused.
pub fn write(gpa: std.mem.Allocator, io: Io, path: []const u8, d: Dims, s: *const Sources, pace: *Pace, o: WriteOptions, why: *Why) !Outcome {
    var m: Maker = try .init(gpa, io, s, pace, null);
    defer m.deinit(gpa);
    if (try standing(gpa, io, path, d, s, &m, why) == .kept) return .kept;
    why.len = 0;
    return writeNew(gpa, io, path, d, s, &m, o, why);
}

/// write's second half, under the partial name one run holds at a time. Another may have finished before: look again.
pub fn writeNew(gpa: std.mem.Allocator, io: Io, path: []const u8, d: Dims, s: *const Sources, m: *Maker, o: WriteOptions, why: *Why) !Outcome {
    const folder = std.fs.path.dirname(path) orelse ".";
    // iterate: a handle that can sync
    var dir = Io.Dir.cwd().openDir(io, folder, .{ .iterate = true }) catch |err| {
        why.set("cannot open the folder {s}: {t}", .{ folder, err });
        return err;
    };
    defer dir.close(io);
    const base = std.fs.path.basename(path);
    const partial = try std.fmt.allocPrint(gpa, ".{s}.partial", .{base});
    defer gpa.free(partial);
    const file = dir.createFile(io, partial, .{ .read = true, .exclusive = true }) catch |err| {
        if (err == error.PathAlreadyExists) why.set("{s} is there: another run is writing, or one was killed; remove it if none is running", .{partial}) else why.set("cannot write in the folder {s}: {t}", .{ folder, err });
        return err;
    };
    defer file.close(io);
    var ours = true;
    defer if (ours) dir.deleteFile(io, partial) catch {};
    const found = try standing(gpa, io, path, d, s, m, why);
    if (found == .kept) return .kept;
    if (found == .damaged) std.log.warn("{s}: {s}; replacing it", .{ path, why.text() });
    why.len = 0;

    try fill(gpa, io, file, s, m, why);
    {
        var f = try File.from(gpa, io, file, .{ .dims = d, .keys = .{ s.keys[0], s.keys[1] } }, why);
        defer f.release();
        if (o.read_back) try f.verify(io, m.in, m.pace, why);
    }
    // the partial name must still be this file: someone may have removed it and started another run
    const named = dir.statFile(io, partial, .{ .follow_symlinks = false }) catch null;
    if (named == null or named.?.inode != (try file.stat(io)).inode) {
        ours = false;
        why.set("{s} was removed or changed during the run", .{partial});
        return error.PartialFileChanged;
    }
    switch (found) {
        .kept => unreachable,
        .free => dir.hardLink(partial, dir, base, io, .{}) catch |err| {
            if (err == error.PathAlreadyExists) why.set("a file took this name during the run: it stays as it is", .{}) else why.set("cannot give the new file its name (a hard link): {t}", .{err});
            return err;
        },
        .damaged => |was| {
            const now = Io.Dir.cwd().statFile(io, path, .{}) catch null;
            if (now == null or now.?.inode != was.inode or now.?.size != was.size or now.?.mtime.nanoseconds != was.mtime.nanoseconds) {
                why.set("the damaged file changed during the run: it stays as it is", .{});
                return error.CardFileChanged;
            }
            try dir.rename(partial, dir, base, io);
            ours = false;
        },
    }
    // the new name itself must survive a power cut
    (Io.File{ .handle = dir.handle, .flags = .{ .nonblocking = false } }).sync(io) catch |err| {
        why.set("the file is in place, but its folder does not sync: {t}", .{err});
        return error.SyncFailed;
    };
    return if (found == .free) .written else .replaced;
}

/// The whole file into the open, empty `file`, synced; `why` names a full disk and the bytes it takes.
pub fn fill(gpa: std.mem.Allocator, io: Io, file: Io.File, s: *const Sources, m: *Maker, why: *Why) !void {
    var total: u64 = 0;
    make(gpa, io, file, s, m, &total, why) catch |err| {
        if (why.len == 0) switch (err) {
            error.NoSpaceLeft, error.DiskQuota => why.set("the disk is full: the new file takes {d} bytes", .{total}),
            error.ShortRead => why.set("a rank cache ended early while it was read", .{}),
            else => why.set("cannot make the new file", .{}),
        };
        return err;
    };
}

fn make(gpa: std.mem.Allocator, io: Io, file: Io.File, s: *const Sources, m: *Maker, total: *u64, why: *Why) !void {
    // the places first: the index's length does not depend on the hashes
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const tensors = try arena.allocator().alloc(Tensor, s.specs.len);
    var end: u64 = 0;
    for (s.specs, tensors) |x, *t| {
        const at = std.mem.alignForward(u64, end, alignment);
        t.* = .{ .name = x.name, .dtype = x.dtype, .rank = x.dims, .shape = x.shape, .offset = at, .bytes = x.bytes(), .xxh64 = 0 };
        end = at + t.bytes;
    }
    var index: Io.Writer.Allocating = .init(gpa);
    defer index.deinit();
    try cache_file.writeIndex(&index.writer, tensors);
    const index_bytes = index.written().len;
    const data_offset = std.mem.alignForward(u64, page + index_bytes, page);

    total.* = std.mem.alignForward(u64, data_offset + end, page);

    m.out = file;
    for (s.specs, tensors) |*x, *t| {
        m.at = data_offset + t.offset;
        t.xxh64 = try m.run(x, why);
        if (m.at != data_offset + t.offset + t.bytes) return error.UnexpectedTensor;
    }
    index.clearRetainingCapacity();
    try cache_file.writeIndex(&index.writer, tensors);
    if (index.written().len != index_bytes) return error.UnexpectedTensor;
    try file.setLength(io, total.*);
    try file.writePositionalAll(io, index.written(), page);
    var head: [page]u8 = undefined;
    (Header{ .tensors = @intCast(tensors.len), .file_bytes = total.*, .index_bytes = index_bytes, .data_offset = data_offset, .keys = s.keys, .prints = s.prints, .index_hash = XxHash64.hash(0, index.written()) }).write(&head);
    try file.writePositionalAll(io, &head, 0);
    try file.sync(io);
    drop(file, 0, total.*);
}

/// Under the name: nothing, a good file of these sources, or a damaged one of them (`why`: its fault).
const Standing = union(enum) { free, kept, damaged: Io.File.Stat };

/// Any other file is an error, one whose sources its header cannot tell too: it may be somebody's.
fn standing(gpa: std.mem.Allocator, io: Io, path: []const u8, d: Dims, s: *const Sources, m: *Maker, why: *Why) !Standing {
    const file = cache_io.openRegular(io, path) catch |err| {
        if (err != error.FileNotFound) {
            why.set("cannot use the file under this name: {t}", .{err});
            return err;
        }
        _ = Io.Dir.cwd().statFile(io, path, .{ .follow_symlinks = false }) catch |e| return if (e == error.FileNotFound) .free else e;
        why.set("a symbolic link to nothing has this name: remove it, or give another name", .{});
        return error.PathAlreadyExists;
    };
    defer file.close(io);
    const stat = try file.stat(io);
    const h = File.readHeader(io, file, why) catch |err| {
        switch (err) {
            error.CardFileTruncated, error.CardFileDamaged, error.CardFileOld => {
                const first = why.*;
                why.set("{s}. It does not tell which rank caches it is from, so it stays: delete it by hand first", .{first.text()});
            },
            else => {},
        }
        return err;
    };
    try sameSources(&h, s, why);
    good(gpa, io, file, d, m, why) catch |err| switch (err) {
        error.CardFileTruncated, error.CardFileDamaged => return .{ .damaged = stat },
        else => return err,
    };
    return .kept;
}

fn good(gpa: std.mem.Allocator, io: Io, file: Io.File, d: Dims, m: *Maker, why: *Why) !void {
    var f = try File.from(gpa, io, file, .{ .dims = d }, why);
    defer f.release();
    try f.verify(io, m.in, m.pace, why);
}
