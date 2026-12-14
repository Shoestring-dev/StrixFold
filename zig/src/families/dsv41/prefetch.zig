//! Read-ahead for the rank cache (TF_DS_LOAD_PREFETCH, 0 to turn it off): a few threads pread the chunks the loader
//! will read next, so its own entry reads come from the page cache. The bytes are dropped at once: the point is
//! residency, not retention. Reads stay within a window past the loader's furthest read, and the entries the loader
//! reads whole with direct reads (a block's routed experts, weights.expertSpan) are skipped: those bypass the cache, so
//! reading them here would only evict what the loader does need.
const std = @import("std");
const rank_cache = @import("rank_cache.zig");

/// One pread's bytes.
pub const chunk = 32 << 20;
/// How far past the loader's furthest read the pool may go.
pub const window = 4 << 30;
/// The pool's size.
pub const pool = 8;

/// How often a thread held by the window looks at the loader's progress (2 ms: the reads it waits on are far longer).
const poll_ns = 2 * std.time.ns_per_ms;

/// The blocks whose shared w2 is dense, at most (a pack's layers, well under): past it their entries are prefetched.
const max_dense = 256;

/// A chunk to read: [offset, offset + len) is one entry's bytes at most.
pub const Item = struct { offset: u64, len: u64 };

pub const Prefetch = struct {
    gpa: std.mem.Allocator,
    fd: std.c.fd_t,
    /// The chunks to read, in file order: built once, then read-only.
    items: []Item,
    /// `window` capped to the file: no more than what is left.
    window: u64,
    /// The next item to claim: one thread an item, in order.
    claim: std.atomic.Value(usize) = .init(0),
    /// The furthest byte the loader has read, or is reading.
    reached: std.atomic.Value(u64) = .init(0),
    /// The bytes read, for the log line and the tests.
    read_bytes: std.atomic.Value(u64) = .init(0),
    stopped: std.atomic.Value(bool) = .init(false),
    threads: [pool]?std.Thread = @splat(null),

    /// Stops the pool and frees it: every thread joined and its buffer freed, so the fd and the index may go.
    pub fn stop(p: *Prefetch) void {
        p.stopped.store(true, .release);
        for (p.threads) |t| if (t) |th| th.join();
        const got = p.read_bytes.load(.monotonic);
        if (got > 0) std.log.info("rank cache: read-ahead read {d} MiB", .{got >> 20});
        p.gpa.free(p.items);
        p.gpa.destroy(p);
    }

    /// The loader has read `hi`, or is reading it: the pool reads on within `window` of that.
    pub fn reach(p: *Prefetch, hi: u64) void {
        _ = p.reached.fetchMax(hi, .monotonic);
    }
};

/// The pool for `index`'s file, or null: off, nothing to read, or no thread; a load never fails for a read-ahead.
pub fn start(gpa: std.mem.Allocator, fd: std.c.fd_t, index: *const rank_cache.Index) ?*Prefetch {
    if (!enabled()) {
        std.log.info("rank cache: read-ahead off (TF_DS_LOAD_PREFETCH=0)", .{});
        return null;
    }
    const items = planOf(gpa, index) catch |e| {
        std.log.warn("rank cache: read-ahead off ({t})", .{e});
        return null;
    };
    if (items.len == 0) {
        gpa.free(items);
        return null;
    }
    const p = gpa.create(Prefetch) catch {
        gpa.free(items);
        return null;
    };
    p.* = .{ .gpa = gpa, .fd = fd, .items = items, .window = @min(window, index.data_end) };
    for (0..@min(pool, items.len)) |i| p.threads[i] = std.Thread.spawn(.{}, work, .{p}) catch null;
    var n: usize = 0;
    for (p.threads) |t| n += @intFromBool(t != null);
    if (n == 0) {
        std.log.warn("rank cache: read-ahead off (no thread)", .{});
        gpa.free(items);
        gpa.destroy(p);
        return null;
    }
    std.log.info("rank cache: read-ahead {d} threads of {d} MiB, {d} MiB past the loader's read", .{ n, chunk >> 20, p.window >> 20 });
    return p;
}

/// TF_DS_LOAD_PREFETCH=0 turns the read-ahead off (read as TF_DS_PREFILL_SPLIT_ZIP is); unset is on.
fn enabled() bool {
    const v = std.c.getenv("TF_DS_LOAD_PREFETCH") orelse return true;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}

fn work(p: *Prefetch) void {
    // page_allocator's: each buffer's pages go back to the system as its thread ends, not held by the gpa
    const buf = std.heap.page_allocator.alloc(u8, chunk) catch return;
    defer std.heap.page_allocator.free(buf);
    while (!p.stopped.load(.acquire)) {
        const i = p.claim.fetchAdd(1, .monotonic);
        if (i >= p.items.len) return;
        const it = p.items[i];
        // hold to the window: the loader's own reads move `reached`, and being just ahead is the whole point
        while (!p.stopped.load(.acquire)) {
            if (p.reached.load(.monotonic) + p.window > it.offset) break;
            pause();
        }
        if (p.stopped.load(.acquire)) return;
        // the loader caught up while this thread waited: those bytes are in the page cache already
        const from = @max(it.offset, p.reached.load(.monotonic));
        if (from >= it.offset + it.len) continue;
        const n: usize = @intCast(it.offset + it.len - from);
        if (!read(p.fd, buf[0..n], from)) {
            std.log.warn("rank cache: read-ahead read of {d} bytes at {d} failed", .{ n, from });
            p.stopped.store(true, .release);
            return;
        }
        _ = p.read_bytes.fetchAdd(n, .monotonic);
    }
}

/// pread all of `buf` at `offset`; false on a short or failed read.
fn read(fd: std.c.fd_t, buf: []u8, offset: u64) bool {
    var done: usize = 0;
    while (done < buf.len) {
        const n = std.c.pread(fd, buf.ptr + done, buf.len - done, @intCast(offset + done));
        if (n <= 0) return false;
        done += @intCast(n);
    }
    return true;
}

fn pause() void {
    const ts: std.c.timespec = .{ .sec = 0, .nsec = poll_ns };
    _ = std.c.nanosleep(&ts, null);
}

/// The chunks to read, in file order: every entry's bytes but those the loader reads whole with one direct read.
fn planOf(gpa: std.mem.Allocator, index: *const rank_cache.Index) ![]Item {
    var out: std.ArrayList(Item) = .empty;
    errdefer out.deinit(gpa);
    const keys = index.entries.keys();
    var dense: std.StringHashMapUnmanaged(void) = .empty;
    defer dense.deinit(gpa);
    for (keys) |k| if (denseShared(k)) |block| {
        if (dense.count() < max_dense) try dense.put(gpa, block, {});
    };
    for (keys, index.entries.values()) |k, e| {
        if (whole(k, &dense)) continue;
        var at = e.offset;
        while (at < e.offset + e.bytes) {
            const n: u64 = @min(chunk, e.offset + e.bytes - at);
            try out.append(gpa, .{ .offset = at, .len = n });
            at += n;
        }
    }
    return out.toOwnedSlice(gpa);
}

/// The block ("layers.7", "mtp.0") when `key` is a dense shared w2: that block's shared expert is read one entry at a
/// time (weights.expertSpan holds the routed experts only), so its entries are worth prefetching.
fn denseShared(key: []const u8) ?[]const u8 {
    const marker = ".ffn.shared_experts.w2|";
    if (!std.mem.endsWith(u8, key, "|dense")) return null;
    const at = std.mem.indexOf(u8, key, marker) orelse return null;
    return key[0..at];
}

/// Whether the loader reads the entry whole in one direct read: weights.expertSpan covers every routed expert's parts,
/// and the shared expert's unless its w2 is dense (EXL3 w2 puts it in the block's span; an edit of its w2 keeps it out,
/// and then its entries are only not prefetched).
fn whole(key: []const u8, dense: *const std.StringHashMapUnmanaged(void)) bool {
    const bar = std.mem.lastIndexOfScalar(u8, key, '|') orelse return false;
    const part = key[bar + 1 ..];
    if (!(std.mem.eql(u8, part, "tr") or std.mem.eql(u8, part, "suh") or std.mem.eql(u8, part, "svh"))) return false;
    const prefix = key[0..bar];
    // ".ffn.experts." never matches inside ".ffn.shared_experts.": the `shared_` comes between
    if (std.mem.indexOf(u8, prefix, ".ffn.experts.") != null) return true;
    const at = std.mem.indexOf(u8, prefix, ".ffn.shared_experts.w") orelse return false;
    return !dense.contains(prefix[0..at]);
}

test "read-ahead: a block's routed experts are skipped, its shared expert only when its w2 is dense" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try rank_cache.writeFake(a, io, tmp.dir, "rank0of1-pf.bin", &.{
        .{ .key = "embed.weight|None", .dtype = "uint8", .shape = &.{1000}, .fill = 1 },
        .{ .key = "layers.0.ffn.experts.0.w1|None|None|tr", .dtype = "uint8", .shape = &.{100}, .fill = 2 },
        .{ .key = "layers.0.ffn.experts.0.w1|None|None|suh", .dtype = "uint8", .shape = &.{10}, .fill = 2 },
        .{ .key = "layers.0.ffn.shared_experts.w1|None|None|tr", .dtype = "uint8", .shape = &.{200}, .fill = 3 },
        .{ .key = "layers.0.attn.wq_a|None|None|tr", .dtype = "uint8", .shape = &.{300}, .fill = 4 },
        .{ .key = "layers.1.ffn.shared_experts.w2|None|None|dense", .dtype = "uint8", .shape = &.{400}, .fill = 5 },
        .{ .key = "layers.1.ffn.shared_experts.w1|None|None|tr", .dtype = "uint8", .shape = &.{500}, .fill = 6 },
        .{ .key = "layers.1.ffn.experts.0.w2|None|None|tr", .dtype = "uint8", .shape = &.{600}, .fill = 7 },
    });
    var ix = try rank_cache.open(std.testing.allocator, io, tmp.dir, "rank0of1-pf.bin");
    defer ix.deinit();
    const items = try planOf(std.testing.allocator, &ix);
    defer std.testing.allocator.free(items);
    const want = [_]Item{
        .{ .offset = 0, .len = 1000 }, // embed
        .{ .offset = 1310, .len = 300 }, // wq_a
        .{ .offset = 1610, .len = 400 }, // block 1's dense w2 puts its shared expert out of the span
        .{ .offset = 2010, .len = 500 }, // block 1's shared w1, read one entry at a time
    };
    try std.testing.expectEqualSlices(Item, &want, items);
}

test "read-ahead: the pool reads the plan's bytes and stops with the loader" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try rank_cache.writeFake(a, io, tmp.dir, "rank0of1-pf.bin", &.{
        .{ .key = "embed.weight|None", .dtype = "uint8", .shape = &.{70000}, .fill = 1 },
        .{ .key = "layers.0.ffn.experts.0.w1|None|None|tr", .dtype = "uint8", .shape = &.{5000}, .fill = 2 },
        .{ .key = "norm.weight|None", .dtype = "uint8", .shape = &.{9000}, .fill = 3 },
    });
    var ix = try rank_cache.open(std.testing.allocator, io, tmp.dir, "rank0of1-pf.bin");
    defer ix.deinit();
    var file = try tmp.dir.openFile(io, "rank0of1-pf.bin", .{});
    defer file.close(io);
    const p = start(std.testing.allocator, file.handle, &ix) orelse return error.SkipZigTest;
    defer p.stop();
    var want: u64 = 0;
    for (p.items) |it| want += it.len;
    try std.testing.expectEqual(@as(u64, 70000 + 9000), want);
    var waited: usize = 0;
    while (p.read_bytes.load(.monotonic) < want and waited < 5000) : (waited += 1) std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
    try std.testing.expectEqual(want, p.read_bytes.load(.monotonic));
}
