//! The card file tool's paced reads, which leave nothing in the page cache, and the checksum of everything it writes.
const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;

/// Every checksum of the card file: fast enough to run over the whole file at each start.
pub const XxHash64 = std.hash.XxHash64;
pub const page = 4096;

/// A limit on the bytes read and written a second, together (0: none).
pub const Pace = struct {
    io: Io,
    rate: u64 = 0,
    done: u64 = 0,
    start: i96,

    pub fn init(io: Io, rate: u64) Pace {
        return .{ .io = io, .rate = rate, .start = Io.Clock.awake.now(io).toNanoseconds() };
    }

    pub fn step(p: *Pace, n: usize) void {
        p.done += n;
        if (p.rate == 0) return;
        const due = p.start + @divFloor(@as(i96, p.done) * std.time.ns_per_s, p.rate);
        const now = Io.Clock.awake.now(p.io).toNanoseconds();
        if (due > now) Io.sleep(p.io, .fromNanoseconds(@intCast(due - now)), .awake) catch {};
    }
};

/// Tells the kernel the file's pages around [offset, offset + n) are not needed again.
pub fn drop(file: Io.File, offset: u64, n: u64) void {
    if (builtin.os.tag != .linux) return;
    const from = std.mem.alignBackward(u64, offset, page);
    _ = std.os.linux.fadvise(file.handle, @intCast(from), @intCast(std.mem.alignForward(u64, offset + n, page) - from), std.os.linux.POSIX_FADV.DONTNEED);
}

/// Opens a regular file to read; anything else under the name is refused, and a pipe does not block.
pub fn openRegular(io: Io, path: []const u8) !Io.File {
    const fd = try std.posix.openat(std.posix.AT.FDCWD, path, .{ .ACCMODE = .RDONLY, .NONBLOCK = true, .NOCTTY = true, .CLOEXEC = true }, 0);
    const file: Io.File = .{ .handle = fd, .flags = .{ .nonblocking = false } };
    errdefer file.close(io);
    if ((try file.stat(io)).kind != .file) return error.NotARegularFile;
    return file;
}

/// Whether two open files are one: the same inode on the same device.
pub fn sameFile(io: Io, a: Io.File, b: Io.File) !bool {
    if ((try a.stat(io)).inode != (try b.stat(io)).inode) return false;
    if (builtin.os.tag != .linux) return true;
    const linux = std.os.linux;
    var x: [2]linux.Statx = undefined;
    for (&x, [2]Io.File{ a, b }) |*s, f| if (linux.errno(linux.statx(f.handle, "", linux.AT.EMPTY_PATH, .{ .INO = true }, s)) != .SUCCESS) return error.StatFailed;
    return x[0].dev_major == x[1].dev_major and x[0].dev_minor == x[1].dev_minor;
}

pub fn readAt(file: Io.File, io: Io, buf: []u8, offset: u64, pace: *Pace) !void {
    if (try file.readPositionalAll(io, buf, offset) != buf.len) return error.ShortRead;
    drop(file, offset, buf.len);
    pace.step(buf.len);
}
