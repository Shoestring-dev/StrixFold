//! Whole rounds on the card with no iGPU and no other rank: a host thread answers each published x with a made-up sum.
const std = @import("std");
const dsv41 = @import("dsv41");
const api = dsv41.card;
const slab = api.slab;
const cardz = dsv41.card_cuda;
const cache = cardz.cache;
const sched = cardz.sched;
const Io = std.Io;

pub const most = slab.max_rows;
pub const piece = slab.piece_positions;
const engram_len = slab.engram_layers * most * slab.engram_k;

pub const Opts = struct {
    mode: []const u8 = "",
    kind: []const u8 = "",
    weights: []const u8 = "",
    tables: []const u8 = "",
    kernels: []const u8 = "",
    lib: [:0]const u8 = "libcuda.so.1",
    streams: []const u8 = "4",
    pool: []const u8 = "1048576",
    context: []const u8 = "262144",
    @"wait-ms": []const u8 = "5000",
};

/// Made-up inputs, the same every run: 16 rows at `pos0`, the state before them, one routed sum for every layer.
pub const Case = struct {
    rows: usize = most,
    pos0: usize = 261745,
    state: usize = 262144,
    emb: []const u8,
    eg: []const u8,
    sum: []const u8,
    image: []const u8,
    pool: []const u8,

    pub fn make(a: std.mem.Allocator) !Case {
        var rng: std.Random.DefaultPrng = .init(41);
        const r = rng.random();
        const image = try a.alignedAlloc(u8, .@"8", slab.image_bytes);
        const rings = slab.layers * slab.ring_bytes;
        noise16(r, image[0..rings], 0.55);
        noise32(r, image[rings..], 0.2);
        const emb = try a.alignedAlloc(u8, .@"8", most * slab.x_row);
        noise16(r, emb, 0.1);
        const eg = try a.alignedAlloc(u8, .@"8", engram_len * 2);
        noise16(r, eg, 1);
        const sum = try a.alignedAlloc(u8, .@"8", most * slab.part_row);
        noise32(r, sum, 0.3);
        var c: Case = .{ .emb = emb, .eg = eg, .sum = sum, .image = image, .pool = &.{} };
        const last = c.pieceAt((c.state - 1) / piece);
        const pool = try a.alloc(u8, last.off + last.len);
        r.bytes(pool);
        for (0..(c.state + piece - 1) / piece) |k| {
            const at = c.pieceAt(k);
            var list: [slab.pool_spans]slab.PoolSpan = undefined;
            _ = try slab.poolSpans(0, at.from, at.to, &list);
            // a scale is a byte: any would do for the codes, these ranges are what a model's rows have
            for (list) |x| for (pool[at.off + x.off ..][0..x.len]) |*b| switch (x.plane) {
                1 => b.* = 20 + b.* % 22,
                3 => b.* = 123 + b.* % 4,
                else => {},
            };
        }
        c.pool = pool;
        return c;
    }

    fn noise16(r: std.Random, to: []align(8) u8, by: f32) void {
        for (std.mem.bytesAsSlice(u16, to)) |*x| x.* = @intCast(@as(u32, @bitCast(by * r.floatNorm(f32))) >> 16);
    }

    fn noise32(r: std.Random, to: []align(8) u8, by: f32) void {
        for (std.mem.bytesAsSlice(f32, to)) |*x| x.* = by * r.floatNorm(f32);
    }

    fn sumRow(c: *const Case, row: usize) []const u8 {
        return c.sum[row * slab.part_row ..][0..slab.part_row];
    }

    /// Where piece k lies in `pool`, and its length.
    pub fn pieceAt(c: *const Case, k: usize) struct { off: usize, from: usize, to: usize, len: usize } {
        var list: [slab.pool_spans]slab.PoolSpan = undefined;
        const full = slab.poolSpans(0, 0, piece, &list) catch unreachable;
        const from = k * piece;
        const to = @min(from + piece, c.state);
        return .{ .off = k * full, .from = from, .to = to, .len = slab.poolSpans(0, from, to, &list) catch unreachable };
    }
};

pub fn file(a: std.mem.Allocator, io: Io, dir: []const u8, name: []const u8) ![]align(8) u8 {
    const path = try std.fs.path.join(a, &.{ dir, name });
    errdefer std.log.err("{s}", .{path});
    const f = try Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const out = try a.alignedAlloc(u8, .@"8", @intCast(try f.length(io)));
    if (try f.readPositionalAll(io, out, 0) != out.len) return error.ShortRead;
    return out;
}

/// Rows of one stream in a round: `n` of the case's rows from its first, at positions shifted down by `shift`.
pub const Part = struct { shift: usize = 0, first: usize = 0, n: usize, slot: usize = 0, base: usize = 0 };

pub const Round = struct {
    parts: []const Part,
    /// Rows of the first group; null: slab.split's. All of them: one group.
    a: ?usize = null,
    head: slab.HeadOut = .argmax,
    engram: bool = true,
    bucket: ?usize = null,
    /// The host thread's longest random delay before an answer, us.
    jitter: u32 = 0,
    /// Every answer to group A this much later, us: B's launches of a layer are ready before A's.
    hold_a: u32 = 0,
};

/// What a round leaves for the host, a row after the other.
pub const Result = struct {
    rows: usize = 0,
    logits: []f32,
    x: []u8, // [layers][rows] x, pick, wts as published
    taps: []u8,
    tok: [most]u32 = undefined,
    cand: [most * slab.cand_stride]u8 = undefined,

    const row_len = slab.x_row + 2 * slab.pick_row;

    pub fn init(a: std.mem.Allocator) !Result {
        return .{ .logits = try a.alloc(f32, most * slab.vocab), .x = try a.alloc(u8, slab.layers * most * row_len), .taps = try a.alloc(u8, most * slab.taps_row) };
    }
    pub fn xRow(r: *const Result, l: usize, row: usize) []u8 {
        return r.x[(l * most + row) * row_len ..][0..row_len];
    }
    pub fn logitRow(r: *const Result, row: usize) []f32 {
        return r.logits[row * slab.vocab ..][0..slab.vocab];
    }
    pub fn tapRow(r: *const Result, row: usize) []u8 {
        return r.taps[row * slab.taps_row ..][0..slab.taps_row];
    }
    /// The first thing in which row i of r is not row j of o.
    pub fn differs(r: *const Result, i: usize, o: *const Result, j: usize) ?[]const u8 {
        for (0..slab.layers) |l| if (!cardz.same(r.xRow(l, i), o.xRow(l, j))) return "a published x or choice";
        if (!cardz.same(r.tapRow(i), o.tapRow(j))) return "the taps";
        if (!cardz.same(std.mem.sliceAsBytes(r.logitRow(i)), std.mem.sliceAsBytes(o.logitRow(j)))) return "the logits";
        return null;
    }
};

pub const Host = struct {
    a: std.mem.Allocator,
    io: Io,
    mem: api.Slab,
    c: *cardz.Impl,
    card: api.Card,
    case: *const Case,
    epoch: u32 = 0,
    seed: u64 = 1,
    /// Positions a stream's extent was written at since its pools were loaded: [slot] -> (base, position).
    dirty: [api.max_streams]?struct { base: usize, pos: usize } = @splat(null),
    /// false: the thread gives no answer (the fault tests).
    answer: bool = true,
    /// The Engram layer (0, 1) whose rows never come (a fault test).
    withheld: ?usize = null,

    pub fn open(a: std.mem.Allocator, gpa: std.mem.Allocator, io: Io, o: *const Opts, case: *const Case, selftest: bool) !Host {
        var images: cardz.Images = undefined;
        if (o.kernels.len > 0) for (std.enums.values(sched.Kernel.Mod)) |m| images.set(m, try file(a, io, o.kernels, try std.fmt.allocPrint(a, "{t}.fatbin", .{m})));
        var mem = try api.Slab.map();
        errdefer mem.unmap();
        mem.init(0, try std.fmt.parseInt(u64, o.@"wait-ms", 10) * 1_000_000);
        var why: cache.Why = .{};
        var f = try cache.File.open(gpa, io, o.weights, .{}, &why);
        const own = try std.mem.concat(a, u8, &.{ &f.header.keys[0], &f.header.keys[1] });
        const prints = f.header.prints;
        f.close(io);
        const opts: api.CardOptions = .{ .lib = o.lib, .weights = o.weights, .key = own, .streams = try std.fmt.parseInt(usize, o.streams, 10), .pool = try std.fmt.parseInt(usize, o.pool, 10), .context = try std.fmt.parseInt(usize, o.context, 10), .tables = o.tables, .print = prints[0], .print1 = prints[1] };
        const c: *cardz.Impl = if (o.kernels.len > 0) try cardz.openImpl(gpa, io, mem, &opts, &.{ .images = &images, .selftest = selftest }) else @ptrCast(@alignCast((try cardz.open(gpa, io, mem, &opts)).ptr));
        if (c.s.broken != .no) return error.SchedulerNotWhole;
        return .{ .a = a, .io = io, .mem = mem, .c = c, .card = c.card(), .case = case };
    }

    pub fn close(h: *Host) void {
        h.card.close();
        h.mem.unmap();
    }

    pub fn now(h: *Host) Io.Timestamp {
        return Io.Timestamp.now(h.io, .awake);
    }
    pub fn since(h: *Host, t: Io.Timestamp) f64 {
        return @as(f64, @floatFromInt(t.durationTo(h.now()).nanoseconds)) / 1e3;
    }

    /// A stream's image and pool rows; those from its first position on spoilt: the round must write them.
    pub fn place(h: *Host, p: Part) !void {
        const c = h.case;
        const pos = c.pos0 - p.shift;
        const img = h.mem.span(.{ .off = slab.state_off, .len = slab.image_bytes });
        @memcpy(img, c.image);
        spoilImage(img, pos);
        try h.card.image(.to_card, p.slot, 0);
        const was = h.dirty[p.slot];
        const all = was == null or was.?.base != p.base;
        const n = (c.state + piece - 1) / piece;
        for (0..n) |k| {
            const at = c.pieceAt(k);
            const touched = (all or near(at.from, at.to, was.?.pos) or near(at.from, at.to, pos));
            if (!touched) continue;
            const to = h.mem.span(.{ .off = slab.state_off + slab.state_step, .len = at.len });
            @memcpy(to, c.pool[at.off..][0..at.len]);
            var list: [slab.pool_spans]slab.PoolSpan = undefined;
            _ = try slab.poolSpans(0, at.from, at.to, &list);
            for (list) |s| for (pos..pos + most) |q| {
                const row = q / slab.pool_ratio[s.pool];
                if (row >= s.first and row < s.first + s.n) @memset(to[s.off + (row - s.first) * slab.plane_row[s.plane] ..][0..slab.plane_row[s.plane]], 0x3c);
            };
            try h.card.pool(.to_card, p.base, at.from, at.to, 1);
        }
        h.dirty[p.slot] = .{ .base = p.base, .pos = pos };
    }

    fn near(from: usize, to: usize, pos: usize) bool {
        return pos < to and pos + most > from;
    }

    pub fn spoilImage(img: []u8, pos: usize) void {
        for (pos..pos + most) |q| {
            for (0..slab.layers) |l| @memset(img[l * slab.ring_bytes + q % slab.ring_rows * 1024 ..][0..1024], 0x3c);
            for (0..6) |k| @memset(img[slab.layers * slab.ring_bytes + k * slab.raw_bytes + q % slab.raw_rows * 2048 ..][0..2048], 0x3c);
        }
    }

    pub fn desc(h: *Host, r: *const Round) !api.Desc {
        var n: usize = 0;
        for (r.parts) |p| n += p.n;
        const s = slab.split(n);
        const a = r.a orelse s.count[0];
        h.epoch += 1;
        var d: api.Desc = .{ .epoch = h.epoch, .rows = @intCast(n), .groups = if (a == n) 1 else 2, .start = .{ 0, @intCast(if (a == n) 0 else a) }, .count = .{ @intCast(a), @intCast(n - a) }, .head = @backingInt(r.head), .want = if (r.head == .candidates) 24 else 0, .taps = 1, .engram = if (r.engram) slab.engram_layers else 0, .streams = @intCast(r.parts.len), .bucket = 0 };
        var i: usize = 0;
        var deepest: usize = 0;
        for (r.parts) |p| for (0..p.n) |j| {
            const pos = h.case.pos0 - p.shift + p.first + j;
            d.pos[i] = @intCast(pos);
            d.slot[i] = @intCast(p.slot);
            d.base[i] = @intCast(p.base);
            d.end[i] = @intCast(@min(p.base + 262144, h.c.pool));
            deepest = @max(deepest, pos + 1);
            i += 1;
        };
        d.bucket = @intCast(r.bucket orelse dsv41.round.bucketFor(deepest, h.c.context));
        return d;
    }

    /// Case row of the round's row i.
    fn caseRow(r: *const Round, i: usize) usize {
        var k = i;
        for (r.parts) |p| {
            if (k < p.n) return p.first + k;
            k -= p.n;
        }
        unreachable;
    }

    pub fn run(h: *Host, r: *const Round, out: ?*Result) !void {
        for (r.parts) |p| if (p.first == 0) try h.place(p);
        try h.runOnly(r, out);
    }

    /// The round alone, on the state as it is.
    pub fn runOnly(h: *Host, r: *const Round, out: ?*Result) !void {
        const d = try h.desc(r);
        const m = h.mem;
        for (0..d.rows) |i| @memcpy(m.span(.{ .off = slab.emb_off + i * slab.x_row, .len = slab.x_row }), h.case.emb[caseRow(r, i) * slab.x_row ..][0..slab.x_row]);
        m.publish(d);
        const t = try std.Thread.spawn(.{}, igpu, .{ h, r, &d, out });
        const queued = h.card.queueRound(&d);
        queued catch |err| {
            t.join();
            h.card.finish() catch {};
            h.card.check() catch {};
            return err;
        };
        try h.card.finish();
        t.join();
        try h.card.check();
        const o = out orelse return;
        o.rows = d.rows;
        for (0..d.rows) |i| @memcpy(o.tapRow(i), m.span(.{ .off = slab.taps_off + i * slab.taps_row, .len = slab.taps_row }));
        @memcpy(o.tok[0..d.rows], m.at([most]u32, slab.tok_off)[0..d.rows]);
        @memcpy(o.cand[0 .. d.rows * slab.cand_stride], m.span(.{ .off = slab.cand_off, .len = d.rows * slab.cand_stride }));
        const logits = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(m.span(.{ .off = slab.logits_off, .len = d.rows * slab.logits_row }))));
        if (r.head == .full) @memcpy(o.logits[0..logits.len], logits);
        @memset(logits, -1);
        try h.card.logits(d.rows);
        if (r.head == .full and !cardz.same(std.mem.sliceAsBytes(o.logits[0..logits.len]), std.mem.sliceAsBytes(logits))) return error.LogitsDiffer;
        @memcpy(o.logits[0..logits.len], logits);
    }

    /// The iGPU, the link and rank 1 in one: takes a layer's x, answers with the routed sum.
    fn igpu(h: *Host, r: *const Round, d: *const api.Desc, out: ?*Result) void {
        const m = h.mem;
        if (!h.answer) return;
        h.seed += 1;
        var rng: std.Random.DefaultPrng = .init(h.seed);
        var next: [slab.max_groups]usize = @splat(0);
        var due: ?Io.Timestamp = null;
        var engram: usize = if (d.engram != 0) 0 else slab.engram_layers;
        while (next[0] < slab.layers or (d.groups > 1 and next[1] < slab.layers)) {
            if (m.failed()) return;
            if (engram < slab.engram_layers and h.withheld != engram) {
                if (r.jitter > 0) h.pause(rng.random().uintLessThan(u32, r.jitter));
                for (0..d.rows) |i| @memcpy(m.span(.{ .off = slab.engram_off + engram * slab.engram_step + i * slab.engram_row, .len = slab.engram_row }), h.case.eg[(engram * h.case.rows + caseRow(r, i)) * slab.engram_row ..][0..slab.engram_row]);
                m.raise(slab.flagAt(.engram, 0, engram), d.epoch);
                engram += 1;
            }
            // (sched's broken order: A's stores wait until B is through the layer)
            if (h.c.s.broken == .early) for (slab.pool_layers) |l| if (m.isUp(slab.flagAt(.pub_x, 1, l), d.epoch)) m.raise(slab.flagAt(.r1, 0, l), d.epoch);
            for (0..d.groups) |g| {
                const l = next[g];
                if (l == slab.layers or !m.isUp(slab.flagAt(.pub_x, g, l), d.epoch)) continue;
                const at = d.group(g);
                for (0..at.n) |i| {
                    const row = at.start + i;
                    if (out) |o| {
                        const to = o.xRow(l, row);
                        @memcpy(to[0..slab.x_row], m.span(.{ .off = slab.x_off + g * slab.x_step + i * slab.x_row, .len = slab.x_row }));
                        @memcpy(to[slab.x_row..][0..slab.pick_row], m.span(.{ .off = slab.pick_off + g * slab.x_step + i * slab.pick_row, .len = slab.pick_row }));
                        @memcpy(to[slab.x_row + slab.pick_row ..][0..slab.pick_row], m.span(.{ .off = slab.wts_off + g * slab.x_step + i * slab.pick_row, .len = slab.pick_row }));
                    }
                    @memcpy(m.span(.{ .off = slab.sum_off + g * slab.part_step + i * slab.part_row, .len = slab.part_row }), h.case.sumRow(caseRow(r, row)));
                }
                if (r.jitter > 0) h.pause(rng.random().uintLessThan(u32, r.jitter));
                if (g == 0 and r.hold_a > 0 and next[1] < slab.layers) {
                    // B's answer first when it is due
                    if (due == null) due = h.now();
                    if (h.since(due.?) < @as(f64, @floatFromInt(r.hold_a))) continue;
                    due = null;
                }
                m.raise(slab.flagAt(.ret, g, l), d.epoch);
                next[g] += 1;
            }
            std.atomic.spinLoopHint();
        }
    }

    pub fn pause(h: *Host, us: u32) void {
        const t = h.now();
        while (h.since(t) < @as(f64, @floatFromInt(us))) std.atomic.spinLoopHint();
    }
};
