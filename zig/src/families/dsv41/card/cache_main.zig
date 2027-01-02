//! tf-dsv41-card-cache: writes the card's weight file from both ranks' cache files, or checks one. No GPU.
const std = @import("std");
const dsv41 = @import("dsv41");
const cache = dsv41.card_cache;

const usage =
    \\usage: tf-dsv41-card-cache RANK0_CACHE RANK1_CACHE OUT_FILE [--rate MB_S] [--no-read-back]
    \\       tf-dsv41-card-cache --verify FILE [RANK0_CACHE RANK1_CACHE] [--rate MB_S]
    \\The first form writes the card's weight file from both ranks' cache files (rank0of2-<key>.bin, rank1of2-<key>.bin). A
    \\good OUT_FILE of the same caches is checked and kept, a damaged one is replaced, any other file is refused. The new
    \\file grows under the name .OUT_FILE.partial and takes its own name when it is whole. The rank caches must not change
    \\during a run.
    \\"kept" means that every tensor has its checksum, and that the caches' keys and a sample of their weights are the ones
    \\the file was made from. It does not prove every weight against the caches: --verify with both rank caches does.
    \\--verify checks the header, the index, the file's length and every tensor's checksum, not the padding between tensors.
    \\With the rank caches it also makes every tensor again from them and compares.
    \\Rank caches of two different packs are refused only if their shapes, the widths of a split tensor's halves or the
    \\scales that both ranks hold differ.
    \\  --rate MB_S     read and write tensors at most this many megabytes a second, together (not the index or the sample)
    \\  --no-read-back  do not read the new file back from the disk before it takes its name
    \\
;

pub fn main(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    var names: std.ArrayList([]const u8) = .empty;
    var verify = false;
    var read_back = true;
    var rate: u64 = 0;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--verify")) {
            verify = true;
        } else if (std.mem.eql(u8, args[i], "--no-read-back")) {
            read_back = false;
        } else if (std.mem.eql(u8, args[i], "--rate") and i + 1 < args.len) {
            i += 1;
            rate = std.fmt.parseInt(u32, args[i], 10) catch 0;
            if (rate == 0) return help();
        } else if (std.mem.startsWith(u8, args[i], "-")) {
            return help();
        } else try names.append(a, args[i]);
    }
    const n = names.items;
    if (if (verify) n.len != 1 and n.len != 3 else n.len != 3) return help();

    var why: cache.Why = .{};
    const path = if (verify) n[0] else n[2];
    const done = run(init.gpa, io, path, if (verify) n[1..] else n[0..2], verify, read_back, rate * 1_000_000, &why) catch |err| {
        std.debug.print("{s}: {s} ({t})\n", .{ path, if (why.len > 0) why.text() else "stopped", err });
        return 1;
    };
    var buf: [1024]u8 = undefined;
    var out = std.Io.File.stdout().writerStreaming(io, &buf);
    try std.json.Stringify.value(.{
        .file = path,
        .result = done.result,
        .tensors = done.header.tensors,
        .file_bytes = done.header.file_bytes,
        .data_bytes = done.header.file_bytes - done.header.data_offset,
        .rank0 = @as([]const u8, &done.header.keys[0]),
        .rank1 = @as([]const u8, &done.header.keys[1]),
        .moved_bytes = done.moved,
        .seconds = @round(done.seconds * 10) / 10,
    }, .{}, &out.interface);
    try out.interface.writeByte('\n');
    try out.interface.flush();
    return 0;
}

fn help() u8 {
    std.debug.print("{s}", .{usage});
    return 2;
}

const Done = struct { result: []const u8, header: @FieldType(cache.File, "header"), moved: u64, seconds: f64 };

fn run(gpa: std.mem.Allocator, io: std.Io, path: []const u8, ranks: []const []const u8, verify: bool, read_back: bool, rate: u64, why: *cache.Why) !Done {
    var pace: cache.Pace = .init(io, rate);
    var result: []const u8 = "good";
    var sources: ?cache.Sources = if (ranks.len == 2) try .open(gpa, io, .{ ranks[0], ranks[1] }, .flash, why) else null;
    defer if (sources) |*s| s.close(io);
    if (!verify) result = @tagName(try cache.write(gpa, io, path, .flash, &sources.?, &pace, .{ .read_back = read_back }, why));
    var f = try cache.File.open(gpa, io, path, .{}, why);
    defer f.close(io);
    if (verify) {
        const buf = try gpa.alloc(u8, 4 << 20);
        defer gpa.free(buf);
        try f.verify(io, buf, &pace, why);
        if (sources) |*s| {
            try cache.compare(gpa, io, &f, s, &pace, why);
            result = "good, equal to its sources";
        }
    }
    const ns = std.Io.Clock.awake.now(io).toNanoseconds() - pace.start;
    return .{ .result = result, .header = f.header, .moved = pace.done, .seconds = @as(f64, @floatFromInt(ns)) / 1e9 };
}
