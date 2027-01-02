//! Tests of writing the card's weight file: what it keeps, replaces and refuses, and what a failure leaves.
const std = @import("std");
const cache = @import("cache.zig");
const cache_make = @import("cache_make.zig");
const of = @import("cache_layout.zig");
const Io = std.Io;
const page = @import("cache_io.zig").page;
const Maker = cache_make.Maker;
const Outcome = cache.Outcome;
const Pace = cache.Pace;
const Sources = cache.Sources;
const Why = cache.Why;
const version = cache.version;
const cache_fake = @import("cache_fake.zig");
const Fake = cache_fake.Fake;
const small = cache_fake.small;
const expectWhy = cache_fake.expectWhy;

test "two runs that both found the name free: the second looks again and leaves the first one's file" {
    const t = std.testing;
    const io = t.io;
    var f: Fake = undefined;
    try f.init();
    defer f.deinit();
    var why: Why = .{};
    _ = try f.write_(&why);
    const inode = (try f.tmp.dir.statFile(io, "card.bin", .{})).inode;
    for ([_]bool{ false, true }) |other| {
        if (other) try f.put(.{ .rank = 1, .flip = "layers.0.attn.wo_a.slice.6|None|None|tr" });
        var s: Sources = try .open(t.allocator, io, f.paths, small, &why);
        defer s.close(io);
        var pace: Pace = .init(io, 0);
        var m: Maker = try .init(t.allocator, io, &s, &pace, null);
        defer m.deinit(t.allocator);
        const got = cache_make.writeNew(t.allocator, io, try f.path("card.bin"), small, &s, &m, .{}, &why);
        if (other) try t.expectError(error.CardFileOtherSource, got) else try t.expectEqual(Outcome.kept, try got);
        try t.expectEqual(inode, (try f.tmp.dir.statFile(io, "card.bin", .{})).inode);
        try t.expectError(error.FileNotFound, f.tmp.dir.statFile(io, ".card.bin.partial", .{}));
    }
}

/// The test's Io with one call of its own put in: what happens at a chosen point of a run.
const Hook = struct {
    table: Io.VTable,
    in_sync: Io.Event = .unset,
    go: Io.Event = .unset,
    wait: bool = false,
    folder_fails: bool = false,
    writes_left: usize = std.math.maxInt(usize),
    dir: ?Io.Dir = null,
    does: ?*const fn (Io.Dir) anyerror!void = null,

    var now: *Hook = undefined;

    fn io(h: *Hook) Io {
        now = h;
        h.table = std.testing.io.vtable.*;
        h.table.fileSync = sync;
        h.table.fileWritePositional = writeAt;
        return .{ .userdata = std.testing.io.userdata, .vtable = &h.table };
    }

    fn sync(u: ?*anyopaque, file: Io.File) Io.File.SyncError!void {
        const stat = file.stat(std.testing.io) catch return error.InputOutput;
        if (stat.kind == .directory and now.folder_fails) return error.InputOutput;
        if (stat.kind == .file) {
            if (now.wait) {
                now.in_sync.set(std.testing.io);
                now.go.waitUncancelable(std.testing.io);
            }
            if (now.does) |f| f(now.dir.?) catch return error.InputOutput;
        }
        return std.testing.io.vtable.fileSync(u, file);
    }

    fn writeAt(u: ?*anyopaque, file: Io.File, header: []const u8, data: []const []const u8, splat: usize, at: u64) Io.File.WritePositionalError!usize {
        if (now.writes_left == 0) return error.NoSpaceLeft;
        now.writes_left -= 1;
        return std.testing.io.vtable.fileWritePositional(u, file, header, data, splat, at);
    }
};

/// One run on its own Io, with an allocator any thread may use.
fn runOn(io: Io, f: *const Fake, path: []const u8, why: *Why) !Outcome {
    const gpa = std.heap.smp_allocator;
    var s: Sources = try .open(gpa, io, f.paths, small, why);
    defer s.close(io);
    var pace: Pace = .init(io, 0);
    return cache.write(gpa, io, path, small, &s, &pace, .{}, why);
}

fn noPartial(f: *Fake) !void {
    try std.testing.expectError(error.FileNotFound, f.tmp.dir.statFile(std.testing.io, ".card.bin.partial", .{ .follow_symlinks = false }));
}

test "two writers at once: the second is refused while the first writes, whose file is whole" {
    const t = std.testing;
    var f: Fake = undefined;
    try f.init();
    defer f.deinit();
    const target = try f.path("card.bin");
    const First = struct {
        why: Why = .{},
        got: anyerror!Outcome = error.NotRun,

        fn run(w: *@This(), io: Io, fake: *const Fake, path: []const u8) void {
            w.got = runOn(io, fake, path, &w.why);
            // a run that failed before its sync must not leave the test waiting
            Hook.now.in_sync.set(t.io);
        }
    };
    var hook: Hook = .{ .table = undefined, .wait = true };
    var first: First = .{};
    const thread = try std.Thread.spawn(.{}, First.run, .{ &first, hook.io(), &f, target });
    hook.in_sync.waitUncancelable(t.io);
    var why: Why = .{};
    const second = f.write_(&why);
    const early = f.tmp.dir.statFile(t.io, "card.bin", .{});
    hook.go.set(t.io);
    thread.join();
    try t.expectError(error.PathAlreadyExists, second);
    try expectWhy(&why, "another run is writing");
    try t.expectError(error.FileNotFound, early);
    try t.expectEqual(Outcome.written, try first.got);
    try noPartial(&f);
    try t.expectEqual(Outcome.kept, try f.write_(&why));
}

test "a full disk in the middle of a run is named with the bytes the file takes, and nothing stays" {
    const t = std.testing;
    var f: Fake = undefined;
    try f.init();
    defer f.deinit();
    var hook: Hook = .{ .table = undefined, .writes_left = 20 };
    var why: Why = .{};
    try t.expectError(error.NoSpaceLeft, runOn(hook.io(), &f, try f.path("card.bin"), &why));
    try t.expectEqual(0, hook.writes_left);
    try expectWhy(&why, "the disk is full: the new file takes");
    try noPartial(&f);
    try t.expectError(error.FileNotFound, f.tmp.dir.statFile(t.io, "card.bin", .{}));
}

test "the folder is synced, and a failure of it is reported" {
    const t = std.testing;
    var f: Fake = undefined;
    try f.init();
    defer f.deinit();
    var hook: Hook = .{ .table = undefined, .folder_fails = true };
    var why: Why = .{};
    try t.expectError(error.SyncFailed, runOn(hook.io(), &f, try f.path("card.bin"), &why));
    try expectWhy(&why, "the file is in place, but its folder does not sync");
    try noPartial(&f);
    try t.expectEqual(Outcome.kept, try f.write_(&why));
}

test "what changes under a run's names while it writes is left alone" {
    const t = std.testing;
    const io = t.io;
    const Does = struct {
        fn note(dir: Io.Dir) !void {
            try dir.writeFile(t.io, .{ .sub_path = "card.bin", .data = "somebody's notes" });
        }

        fn link(dir: Io.Dir) !void {
            try dir.symLink(t.io, "nowhere", "card.bin", .{});
        }

        fn partial(dir: Io.Dir) !void {
            try dir.deleteFile(t.io, ".card.bin.partial");
            try dir.writeFile(t.io, .{ .sub_path = ".card.bin.partial", .data = "another run's" });
        }
    };
    var f: Fake = undefined;
    try f.init();
    defer f.deinit();
    var why: Why = .{};
    const target = try f.path("card.bin");
    var hook: Hook = .{ .table = undefined, .dir = f.tmp.dir, .does = Does.note };
    try t.expectError(error.PathAlreadyExists, runOn(hook.io(), &f, target, &why));
    try expectWhy(&why, "a file took this name");
    try noPartial(&f);
    var buf: [64]u8 = undefined;
    try t.expectEqualStrings("somebody's notes", try f.tmp.dir.readFile(io, "card.bin", &buf));
    try f.tmp.dir.deleteFile(io, "card.bin");
    hook.does = Does.link;
    try t.expectError(error.PathAlreadyExists, runOn(hook.io(), &f, target, &why));
    try noPartial(&f);
    // a link to nothing that was there before
    why.len = 0;
    try t.expectError(error.PathAlreadyExists, f.write_(&why));
    try expectWhy(&why, "a symbolic link to nothing");
    try f.tmp.dir.deleteFile(io, "card.bin");
    hook.does = Does.partial;
    try t.expectError(error.PartialFileChanged, runOn(hook.io(), &f, target, &why));
    try t.expectEqualStrings("another run's", try f.tmp.dir.readFile(io, ".card.bin.partial", &buf));
    try f.tmp.dir.deleteFile(io, ".card.bin.partial");
    try t.expectError(error.FileNotFound, f.tmp.dir.statFile(io, "card.bin", .{}));
    // a damaged file that somebody replaces during the run
    try t.expectEqual(Outcome.written, try f.write_(&why));
    try f.damage(0, "", 2 * page);
    hook.does = Does.note;
    try t.expectError(error.CardFileChanged, runOn(hook.io(), &f, target, &why));
    try t.expectEqualStrings("somebody's notes", try f.tmp.dir.readFile(io, "card.bin", &buf));
    try noPartial(&f);
}

test "a damaged card file is replaced only when its header names these rank caches" {
    const t = std.testing;
    const io = t.io;
    var f: Fake = undefined;
    try f.init();
    defer f.deinit();
    var why: Why = .{};
    _ = try f.write_(&why);
    const whole = try f.tmp.dir.readFileAlloc(io, "card.bin", f.arena.allocator(), .limited(64 << 20));
    try f.damage(0, "", whole.len / 2);
    try t.expectEqual(Outcome.replaced, try f.write_(&why));
    // cut inside the header, its checksum wrong, an older format: whose file it is cannot be told
    for ([_]struct { err: anyerror, data: []const u8, at: usize = 0, byte: ?u8 = null }{
        .{ .err = error.CardFileTruncated, .data = cache.magic },
        .{ .err = error.CardFileTruncated, .data = whole[0 .. page - 1] },
        .{ .err = error.CardFileDamaged, .data = whole, .at = 70, .byte = 'x' },
        .{ .err = error.CardFileOld, .data = whole, .at = 8, .byte = version - 1 },
    }) |x| {
        try f.tmp.dir.writeFile(io, .{ .sub_path = "card.bin", .data = x.data });
        if (x.byte) |b| try f.damage(x.at, &.{b}, null);
        try t.expectError(x.err, f.write_(&why));
        try expectWhy(&why, "delete it by hand");
        try t.expectEqual(x.data.len, (try f.tmp.dir.statFile(io, "card.bin", .{})).size);
        try noPartial(&f);
    }
    // the header whole, the data cut, and other weights
    try f.tmp.dir.writeFile(io, .{ .sub_path = "card.bin", .data = whole[0 .. 2 * page] });
    try f.put(.{ .rank = 1, .flip = "layers.0.attn.wo_a.slice.6|None|None|tr" });
    try t.expectError(error.CardFileOtherSource, f.write_(&why));
    try expectWhy(&why, "the weights differ");
    try t.expectEqual(2 * page, (try f.tmp.dir.statFile(io, "card.bin", .{})).size);
}

test "a good card file is kept, a damaged one replaced, any other refused; no partial file stays" {
    const t = std.testing;
    const io = t.io;
    var f: Fake = undefined;
    try f.init();
    defer f.deinit();
    var why: Why = .{};
    try t.expectEqual(Outcome.written, try f.write_(&why));
    const first = try f.tmp.dir.statFile(io, "card.bin", .{});
    try t.expectEqual(Outcome.kept, try f.write_(&why));
    try t.expectEqual(first.inode, (try f.tmp.dir.statFile(io, "card.bin", .{})).inode);
    // one bit in the last tensor, which only a tensor's own checksum sees
    {
        var c = try f.open(.{ .dims = small }, &why);
        const at = c.header.data_offset + c.tensors[c.tensors.len - 1].offset;
        const b = c.map[@intCast(at)] ^ 4;
        c.close(io);
        try f.damage(at, &.{b}, null);
        c = try f.open(.{ .dims = small }, &why);
        defer c.close(io);
        try t.expectError(error.CardFileDamaged, c.check(&c.tensors[c.tensors.len - 1], &why));
        try expectWhy(&why, "head.svh");
    }
    try t.expectEqual(Outcome.replaced, try f.write_(&why));
    // the same layout, so the same key, with other weights
    try f.put(.{ .rank = 1, .flip = "layers.0.attn.wo_a.slice.6|None|None|tr" });
    try t.expectError(error.CardFileOtherSource, f.write_(&why));
    try expectWhy(&why, "the weights differ");
    try f.tmp.dir.writeFile(io, .{ .sub_path = "card.bin", .data = "somebody's notes" });
    try t.expectError(error.NotACardFile, f.write_(&why));
    // a folder under the name
    try f.tmp.dir.deleteFile(io, "card.bin");
    try f.tmp.dir.createDir(io, "card.bin", .default_dir);
    try t.expectError(error.NotARegularFile, f.write_(&why));
    try expectWhy(&why, "NotARegularFile");
    try f.tmp.dir.deleteDir(io, "card.bin");
    // a run that was killed, or still runs
    try f.tmp.dir.writeFile(io, .{ .sub_path = ".card.bin.partial", .data = "" });
    try t.expectError(error.PathAlreadyExists, f.write_(&why));
    try expectWhy(&why, ".card.bin.partial");
    try f.tmp.dir.deleteFile(io, ".card.bin.partial");
    // a failure while writing
    try f.put(.{ .rank = 1, .flip = "head|(256, 512)|None|suh" });
    try t.expectError(error.RanksDiffer, f.write_(&why));
    try expectWhy(&why, "head.suh");
    var it = f.tmp.dir.iterate();
    while (try it.next(io)) |e| try t.expect(std.mem.startsWith(u8, e.name, "rank"));
}
