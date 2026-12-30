//! TF_DS_FORCE, a test: given texts through the decode rounds, their rows' chances to a file (docs/KL-CHECK.md)
const std = @import("std");
const lanes = @import("lanes");
const chances = @import("forced_chances.zig");
const prefill_kl = @import("prefill_kl.zig");

pub const head_bytes = 4096;
/// A stream's widest forced window: its rings hold the window before it and this many rows (prompt.ring_extra).
pub const most_rows = 16;

pub const Text = struct {
    name: []const u8,
    prompt: []const u32,
    tokens: []const u32,
    rows: []const u8,
    from: u32 = 0, // the rows a kept state brings
    // made by open
    at: u32 = 0, // its first record
    asked: u8 = 0,
    ended: u8 = 0,
    got: u32 = 0, // its records written in the pass asked for last, each counted once

    pub fn records(t: *const Text) usize {
        return t.tokens.len - 1;
    }
};

const File = struct { k: u32, full_every: u32, window: u32 = 0, texts: []Text };

/// A request of a text: which one, and in which pass over the file.
pub const At = struct { text: u32, pass: u8 };

const Out = struct { file: std.Io.File, full: std.Io.File, ref: bool };

pub const Meta = extern struct {
    done: u32 = 1, // 0: never written; 1: right; 2: a logit that is not finite, the chances are NaN
    text: u32,
    j: u32, // the row's token in the text
    round: u32, // the server's forced rounds, from 0
    rows: u8, // of the round
    row: u8, // in the round
    width: u8, // of the stream's window
    at: u8, // in the window
    streams: u8, // 0: a prompt's row (rows, row: of its chunk's part of the window; at: in the window)
    pad: [3]u8 = @splat(0),
    ms: f32, // the round's, without the logits' way to the host
    target: u32, // tokens[j + 1]
    target_lp: f32 = std.math.nan(f32),
    top: [2]u32 = @splat(0), // this run's two likeliest
    top_lp: [2]f32 = @splat(std.math.nan(f32)),
    rest: f32 = std.math.nan(f32), // the chance of all tokens without a value below
    resumed: u32 = 0, // the rows a kept state brought to the prompt
    ids: u32 = 0, // the crc32 of the tokens the values are of, in their order
};

comptime {
    // (kl/kl.py and kl/drive.py read these records)
    std.debug.assert(@sizeOf(Meta) == 64 and @offsetOf(Meta, "rows") == 16 and @offsetOf(Meta, "ms") == 24);
    std.debug.assert(@offsetOf(Meta, "target_lp") == 32 and @offsetOf(Meta, "top_lp") == 44 and @offsetOf(Meta, "rest") == 52 and @offsetOf(Meta, "ids") == 60);
}

/// The round a row belongs to.
pub const Round = struct { round: u32, rows: usize, streams: usize, ms: f64 };

pub const Forced = struct {
    arena: std.heap.ArenaAllocator,
    io: std.Io,
    texts: []Text,
    k: usize,
    vocab: usize,
    full_every: usize,
    window: usize,
    outs: []Out,
    ref: []const u8, // REF's records (empty: none)
    now: At = undefined, // the prompt pass in hand (sink)
    seen: []bool, // [records], in the pass asked for last
    listed: []bool, // [vocab], false between two rows
    ids: []u32, // [k]
    record: []align(4) u8,
    rounds: u32 = 0,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, path: []const u8, out: []const u8, ref: ?[]const u8, vocab: usize, round_rows: usize, how: []const u8) !*Forced {
        const x = try gpa.create(Forced);
        errdefer gpa.destroy(x);
        x.arena = .init(gpa);
        errdefer x.arena.deinit();
        const a = x.arena.allocator();
        const cwd = std.Io.Dir.cwd();
        const bytes = try cwd.readFileAlloc(io, path, a, .limited(1 << 28));
        const file = try std.json.parseFromSliceLeaky(File, a, bytes, .{ .ignore_unknown_fields = true });
        if (file.k < 2 or file.k > vocab or file.full_every == 0 or file.texts.len == 0) return error.BadForcedFile;
        var n: usize = 0;
        var sequence: std.hash.Crc32 = .init();
        for (file.texts, 0..) |*t, i| {
            if (t.prompt.len == 0 or t.tokens.len < 2 or t.rows.len == 0) return error.BadForcedFile;
            for (t.rows) |r| if (r == 0 or r > @min(round_rows, most_rows)) return error.BadForcedFile;
            for ([_][]const u32{ t.prompt, t.tokens }) |ids| for (ids) |id| if (id >= vocab) return error.BadForcedFile;
            for (file.texts[0..i]) |o| if (std.mem.eql(u32, o.prompt, t.prompt)) return error.ForcedPromptTwice;
            t.at = @intCast(n);
            if (file.window > 0 and (t.prompt.len < file.window or t.from > t.prompt.len - file.window)) return error.BadForcedFile;
            n += file.window + t.records();
            for (0..file.window + t.records()) |j| {
                const p = t.prompt.len - file.window + j + 1; // (the token after the record's row)
                sequence.update(std.mem.sliceAsBytes(&[3]u32{ @intCast(i), @intCast(j), if (p < t.prompt.len) t.prompt[p] else t.tokens[p - t.prompt.len] }));
            }
        }
        var sha: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(bytes, &sha, .{});
        x.* = .{ .arena = x.arena, .io = io, .texts = file.texts, .k = file.k, .vocab = vocab, .full_every = file.full_every, .window = file.window, .outs = &.{}, .ref = &.{}, .seen = try a.alloc(bool, n), .listed = try a.alloc(bool, vocab), .ids = try a.alloc(u32, file.k), .record = undefined };
        @memset(x.seen, false);
        @memset(x.listed, false);
        const head = try a.alloc(u8, head_bytes);
        const of: Of = .{ .texts_sha256 = &std.fmt.bytesToHex(sha, .lower), .sequence = sequence.final(), .records = n, .k = x.k, .vocab = vocab, .full_every = x.full_every, .window = x.window };
        var a_run: ?[]const u8 = null; // (its number: REF's, or the first file's)
        if (ref) |p| {
            const all = try cwd.readFileAlloc(io, p, a, .limited(1 << 32));
            if (all.len != head_bytes + n * recordBytes(x.k, false)) return error.ForcedRefIsOfAnotherFile;
            const first = std.json.parseFromSliceLeaky(Run, a, std.mem.trimEnd(u8, all[0..head_bytes], " \n"), .{ .ignore_unknown_fields = true }) catch return error.ForcedRefIsOfAnotherFile;
            if (first.run.len != 32) return error.ForcedRefIsOfAnotherFile;
            a_run = first.run;
            try firstLine(head, first, first.run, of, false);
            if (!std.mem.eql(u8, all[0..head_bytes], head)) return error.ForcedRefIsOfAnotherFile;
            x.ref = all[head_bytes..];
            for (0..n) |i| if (!x.whole(x.ref[i * recordBytes(x.k, false) ..][0..recordBytes(x.k, false)])) return error.ForcedRefNotWhole;
        }
        x.record = try a.alignedAlloc(u8, .@"4", recordBytes(x.k, false));
        const outs = try a.alloc(Out, std.mem.countScalar(u8, out, ',') + 1);
        errdefer x.closeOuts();
        var it = std.mem.splitScalar(u8, out, ',');
        var hows = std.mem.splitScalar(u8, how, ',');
        for (outs, 0..) |*o, i| {
            const name = it.next().?;
            if (name.len == 0) return error.BadForcedOut;
            o.ref = ref != null or i > 0;
            o.file = try cwd.createFile(io, name, .{ .read = true });
            o.full = cwd.createFile(io, try std.mem.concat(a, u8, &.{ name, ".full" }), .{}) catch |err| {
                o.file.close(io);
                return err;
            };
            x.outs = outs[0 .. i + 1];
            var random: [16]u8 = undefined;
            io.random(&random);
            const run = std.fmt.bytesToHex(random, .lower);
            if (a_run == null) a_run = try a.dupe(u8, &run);
            try firstLine(head, .{ .run = &run, .how = hows.next() orelse "" }, a_run.?, of, o.ref);
            try o.file.setLength(io, head_bytes + n * recordBytes(x.k, o.ref)); // (a record nobody wrote reads as done = 0)
            try o.file.writePositionalAll(io, head, 0);
            try o.full.writePositionalAll(io, head, 0);
        }
        std.log.warn("dsv41: TF_DS_FORCE={s}: a test: requests with one of its {d} prompts are answered with its text, {d} positions to {s}", .{ path, x.texts.len, n, out });
        return x;
    }

    fn closeOuts(x: *Forced) void {
        for (x.outs) |o| {
            o.full.close(x.io);
            o.file.close(x.io);
        }
        x.outs = &.{};
    }

    pub fn close(x: *Forced) void {
        x.closeOuts();
        const gpa = x.arena.child_allocator;
        x.arena.deinit();
        gpa.destroy(x);
    }

    pub fn recordBytes(k: usize, with_ref: bool) usize {
        return @sizeOf(Meta) + k * @as(usize, if (with_ref) 4 else 8);
    }

    /// Whether a record made without REF can serve as one: written, k different tokens, their crc32.
    fn whole(x: *Forced, rec: []const u8) bool {
        const m = std.mem.bytesToValue(Meta, rec[0..@sizeOf(Meta)]);
        const ids = rec[@sizeOf(Meta)..][0 .. 4 * x.k];
        if (m.done != 1 or m.ids != std.hash.Crc32.hash(ids)) return false;
        var n: usize = 0;
        defer for (0..n) |i| {
            x.listed[std.mem.readInt(u32, ids[4 * i ..][0..4], .little)] = false;
        };
        while (n < x.k) : (n += 1) {
            const id = std.mem.readInt(u32, ids[4 * n ..][0..4], .little);
            if (id >= x.vocab or x.listed[id]) return false;
            x.listed[id] = true;
        }
        return true;
    }

    /// The request's text, its tokens forced on the stream; null: a request like any other.
    pub fn begin(x: *Forced, gpa: std.mem.Allocator, s: *lanes.Stream) !?At {
        const i = for (x.texts, 0..) |*t, i| {
            if (std.mem.eql(u32, t.prompt, s.prompt())) break i;
        } else return null;
        const t = &x.texts[i];
        if (s.max_new != t.tokens.len or s.eos.len > 0 or s.structure != null) {
            std.log.err("dsv41: TF_DS_FORCE: {s} needs max_tokens {d} (not {d}) and ignore_eos", .{ t.name, t.tokens.len, s.max_new });
            return error.BadForcedRequest;
        }
        const pass = if (x.window > 0) t.asked else 0;
        if (pass > 0) for (x.texts) |*o| if (pass >= x.outs.len or o.ended < pass) {
            std.log.warn("dsv41: TF_DS_FORCE: {s} is asked for time {d} before every text of the pass before had its reply, or there is no such pass", .{ t.name, pass + 1 });
            return error.BadForcedRequest;
        };
        s.think_open = false; // (neither its budget nor the loop guard may cut the text)
        s.think_budget = 0;
        s.loop_guard = false;
        s.force_rows = t.rows;
        s.force.clearRetainingCapacity();
        try s.force.appendSlice(gpa, t.tokens);
        t.asked += @intFromBool(x.window > 0);
        t.got = 0;
        @memset(x.seen[t.at..][0 .. x.window + t.records()], false);
        return .{ .text = @intCast(i), .pass = pass };
    }

    /// The admission that `begin` was for failed: the pass is there to be asked for again.
    pub fn giveBack(x: *Forced, at: At) void {
        if (x.window > 0) x.texts[at.text].asked = at.pass;
    }

    /// The text's stream is gone. True when that ends a pass over the file which another follows.
    pub fn ended(x: *Forced, at: At) bool {
        if (x.window == 0) return false;
        const mine = &x.texts[at.text];
        if (mine.got != x.window + mine.records()) { // (cancelled, or failed: never a pass that is through)
            std.log.warn("dsv41: TF_DS_FORCE: {s} ended after {d} of {d} positions: its pass {d} is not over", .{ mine.name, mine.got, x.window + mine.records(), at.pass + 1 });
            mine.asked = at.pass;
            return false;
        }
        mine.ended = at.pass + 1;
        for (x.texts) |*t| if (t.ended != at.pass + 1) return false;
        return at.pass + 1 < x.outs.len;
    }

    /// The prompt pass of a text begins at row `start`: as the file says, or its passes would not compare.
    pub fn resumed(x: *Forced, at: At, start: usize) !void {
        const t = &x.texts[at.text];
        if (t.from == start) return;
        std.log.warn("dsv41: TF_DS_FORCE: {s} is read from row {d}, not from {d} as its file says: a kept state is missing, or one too many is there", .{ t.name, start, t.from });
        return error.ForcedTextReadElsewhere;
    }

    /// What takes the prompt's last rows of `at` (prefill_kl.Run.sink); null when the file does not ask for them.
    pub fn sink(x: *Forced, at: At) ?prefill_kl.Sink {
        if (x.window == 0) return null;
        x.now = at;
        return .{ .ctx = x, .take = takeRows };
    }

    fn takeRows(ctx: *anyopaque, start: usize, n: usize, logits: []const f32) anyerror!void {
        const x: *Forced = @ptrCast(@alignCast(ctx));
        const t = &x.texts[x.now.text];
        const first = t.prompt.len - x.window;
        if (start < first or start + n > t.prompt.len or logits.len != n * x.vocab) return error.KlCheckFailed;
        for (0..n) |r| {
            const p = start + r;
            const i = p - first;
            _ = try x.put(x.now, t.at + i, .{ .text = x.now.text, .j = @intCast(i), .round = std.math.maxInt(u32), .rows = @intCast(n), .row = @intCast(r), .width = @intCast(x.window), .at = @intCast(i), .streams = 0, .ms = 0, .target = if (p + 1 < t.prompt.len) t.prompt[p + 1] else t.tokens[0], .resumed = t.from }, logits[r * x.vocab ..][0..x.vocab]);
        }
    }

    /// One row's record: row `at` of a window whose first row is token `first` of the text. The model's own next token.
    pub fn row(x: *Forced, which: At, first: usize, at: usize, width: usize, id: i32, in_round: usize, r: Round, logits: []const f32) !u32 {
        const t = &x.texts[which.text];
        const j = first + at;
        if (j >= t.tokens.len or id != @as(i64, t.tokens[j])) return error.ForcedRowIsNotTheText;
        if (j + 1 == t.tokens.len) return 0; // (the text's last token: nothing follows)
        const i = x.window + j;
        return x.put(which, t.at + i, .{ .text = which.text, .j = @intCast(i), .round = r.round, .rows = @intCast(r.rows), .row = @intCast(in_round), .width = @intCast(width), .at = @intCast(at), .streams = @intCast(r.streams), .ms = @floatCast(r.ms), .target = t.tokens[j + 1], .resumed = t.from }, logits);
    }

    /// Record n of the pass's file. The likeliest token.
    fn put(x: *Forced, which: At, n: usize, meta: Meta, logits: []const f32) !u32 {
        const o = x.outs[which.pass];
        const size = recordBytes(x.k, false);
        const record = x.record[0..recordBytes(x.k, o.ref)];
        const m: *Meta = @ptrCast(record.ptr);
        const values = record[@sizeOf(Meta)..];
        const lps: []f32 = @alignCast(std.mem.bytesAsSlice(f32, values[values.len - 4 * x.k ..]));
        if (!o.ref) {
            chances.likeliest(logits, x.ids);
            @memcpy(values[0 .. 4 * x.k], std.mem.sliceAsBytes(x.ids));
        } else if (x.ref.len > 0) {
            @memcpy(std.mem.sliceAsBytes(x.ids), x.ref[n * size + @sizeOf(Meta) ..][0 .. 4 * x.k]);
        } else {
            // the file of this server's own first pass
            const have = x.record[0 .. @sizeOf(Meta) + 4 * x.k];
            const read = x.outs[0].file.readPositionalAll(x.io, have, head_bytes + n * size) catch 0;
            if (read != have.len or !x.whole(have)) {
                std.log.warn("dsv41: TF_DS_FORCE_OUT: record {d} of the first pass is not whole: the check is over", .{n});
                return error.KlCheckFailed;
            }
            @memcpy(std.mem.sliceAsBytes(x.ids), have[@sizeOf(Meta)..]);
        }
        m.* = meta;
        m.ids = std.hash.Crc32.hash(std.mem.sliceAsBytes(x.ids));
        chances.measure(logits, x.ids, x.listed, m, lps);
        x.write(o, n, record, logits) catch |err| {
            std.log.warn("dsv41: TF_DS_FORCE_OUT cannot be written ({s}): the check is over", .{@errorName(err)});
            return error.KlCheckFailed;
        };
        x.texts[which.text].got += @intFromBool(!x.seen[n]);
        x.seen[n] = true;
        return m.top[0];
    }

    /// Record n, its `done` last: a record that says 1 has all its values, the whole logits too.
    fn write(x: *Forced, o: Out, n: usize, record: []const u8, logits: []const f32) !void {
        const at = head_bytes + n * record.len;
        if (n % x.full_every == 0) try o.full.writePositionalAll(x.io, std.mem.sliceAsBytes(logits), head_bytes + n / x.full_every * logits.len * 4);
        try o.file.writePositionalAll(x.io, record[4..], at + 4);
        try o.file.writePositionalAll(x.io, record[0..4], at);
    }
};

/// Which run a file is of: a number no other run has, and its nudge.
const Run = struct { run: []const u8, how: []const u8 };

/// What every run of a texts' file has in common.
const Of = struct { texts_sha256: []const u8, sequence: u32, // of each record's text, j and target
    records: usize, k: usize, vocab: usize, full_every: usize, window: usize };

/// OUT's first line, and OUT.full's. a: the run whose tokens it goes by, REF's or itself.
fn firstLine(head: []u8, r: Run, a: []const u8, of: Of, ref: bool) !void {
    @memset(head, ' ');
    head[head.len - 1] = '\n';
    const line = "{{\"forced\": 3, \"run\": \"{s}\", \"a\": \"{s}\", \"how\": \"{s}\", \"texts_sha256\": \"{s}\", \"sequence\": {d}, \"records\": {d}, \"k\": {d}, \"vocab\": {d}, \"full_every\": {d}, \"window\": {d}, \"ref\": {}}}";
    _ = try std.fmt.bufPrint(head[0 .. head.len - 1], line, .{ r.run, a, r.how, of.texts_sha256, of.sequence, of.records, of.k, of.vocab, of.full_every, of.window, ref });
}

// ---- tests ----

const t_ = std.testing;

/// The round loop's fake target behind a verify that hands each window's rows to a Forced, as Lanes.verify does.
const Loop = struct {
    x: *Forced,
    fake: lanes.fake.Fake,
    vtable: lanes.backend.Backend.VTable = undefined,
    inner: *const lanes.backend.Backend.VTable = undefined,
    texts: [4]*lanes.Stream = undefined,
    widths: std.ArrayList([2]u8) = .empty, // each round's rows by stream (0: not in it)

    fn backend(l: *Loop) lanes.backend.Backend {
        const b = l.fake.backend();
        l.inner = b.vtable;
        l.vtable = b.vtable.*;
        l.vtable.verify = verify;
        return .{ .ptr = b.ptr, .vtable = &l.vtable };
    }

    fn verify(ptr: *anyopaque, windows: []const lanes.backend.Window, out: []lanes.backend.Verified) anyerror!void {
        const f: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        const l: *Loop = @alignCast(@fieldParentPtr("fake", f));
        try l.inner.verify(ptr, windows, out);
        var rows: usize = 0;
        for (windows) |w| rows += w.rows();
        var both: [2]u8 = .{ 0, 0 };
        var row0: usize = 0;
        for (windows) |w| {
            const text: u32 = for (l.texts, 0..) |s, i| {
                if (s == w.stream) break @intCast(i);
            } else unreachable;
            both[text] = @intCast(w.rows());
            const first: usize = @intCast(w.stream.cache_len - w.stream.prompt_len);
            for (0..w.rows()) |r| {
                const id = if (r == 0) w.pending else w.tokens[r - 1];
                var logits: [100]f32 = @splat(0);
                logits[id] = 1; // (each record tells its row's token)
                _ = try l.x.row(.{ .text = text, .pass = 0 }, first, r, w.rows(), @intCast(id), row0 + r, .{ .round = l.x.rounds, .rows = rows, .streams = windows.len, .ms = 1 }, &logits);
            }
            row0 += w.rows();
        }
        l.x.rounds += 1;
        try l.widths.append(t_.allocator, both);
    }
};

/// The texts through the round loop with the served geometry; each round's rows by stream. OUT stays in `dir`.
fn through(dir: *std.testing.TmpDir, json: []const u8, ref: bool, widths: *std.ArrayList([2]u8)) !void {
    const gpa = t_.allocator;
    const io = t_.io;
    try dir.dir.writeFile(io, .{ .sub_path = "texts.json", .data = json });
    var pb: [3][128]u8 = undefined;
    var path: [3][]const u8 = undefined;
    for (&path, &pb, [_][]const u8{ "texts.json", if (ref) "b" else "a", "a" }) |*p, *b, name| p.* = try std.fmt.bufPrint(b, ".zig-cache/tmp/{s}/{s}", .{ &dir.sub_path, name });
    const x = try Forced.open(gpa, io, path[0], path[1], if (ref) path[2] else null, 100, 16, "");
    defer x.close();
    var costs: [16]lanes.config.Cost = undefined;
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 30 + 5 * @as(f64, @floatFromInt(w)) };
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 6, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 5, .window_costs = costs[0..6], .shared_costs = &costs, .hidden_rows = true, .batch_rows = 16, .max_streams = 4, .draft_probabilities = true, .draft_streams = true }, 16, 15);
    defer cfg.deinit(gpa);
    var l: Loop = .{ .x = x, .fake = .{ .gpa = gpa } };
    defer l.fake.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var engine = lanes.Engine.init(gpa, &cfg, l.backend(), clock.clock());
    defer engine.deinit();
    var ss: [2]lanes.Stream = undefined;
    for (x.texts, ss[0..x.texts.len], 0..) |t, *s, i| {
        s.* = try .init(gpa, .{ .id = t.name, .prompt = t.prompt, .max_new = @intCast(t.tokens.len), .eos = &.{}, .think_close = &.{ 90, 91 }, .think_end = 91, .think_budget = 5, .loop_guard = true });
        l.texts[i] = s;
        try t_.expectEqual(At{ .text = @intCast(i), .pass = 0 }, (try x.begin(gpa, s)).?);
    }
    defer for (ss[0..x.texts.len]) |*s| s.deinit(gpa);
    for (ss[0..x.texts.len]) |*s| try engine.addStream(s);
    while (engine.activeCount() > 0) try engine.step();
    for (x.texts, ss[0..x.texts.len]) |t, *s| {
        try t_.expectEqualSlices(u32, t.tokens, s.emitted()); // every row kept, whatever the target would have said
        try t_.expect(s.reason == .length);
    }
    widths.* = l.widths;
}

fn readOut(dir: *std.testing.TmpDir, name: []const u8) ![]align(4) u8 {
    return dir.dir.readFileAllocOptions(t_.io, name, t_.allocator, .limited(1 << 20), .@"4", null);
}

test "a forced text: every row kept, windows of the rows asked for, the last one cut by the text's end; a record a position" {
    var dir = t_.tmpDir(.{});
    defer dir.cleanup();
    // 1 + (16 + 3 + 1) + 5 of the next 16: the last window ends with the text; its last row has no record
    var json: std.Io.Writer.Allocating = .init(t_.allocator);
    defer json.deinit();
    try json.writer.writeAll("{\"k\": 4, \"full_every\": 7, \"texts\": [{\"name\": \"one\", \"prompt\": [1, 2, 3], \"rows\": [16, 3, 1], \"tokens\": [5");
    for (1..26) |i| try json.writer.print(", {d}", .{5 + i * 3 % 80});
    try json.writer.writeAll("]}]}");
    var widths: std.ArrayList([2]u8) = .empty;
    try through(&dir, json.written(), false, &widths);
    defer widths.deinit(t_.allocator);
    try t_.expectEqualSlices([2]u8, &.{ .{ 16, 0 }, .{ 3, 0 }, .{ 1, 0 }, .{ 6, 0 } }, widths.items);
    const a = try readOut(&dir, "a");
    defer t_.allocator.free(a);
    const size = Forced.recordBytes(4, false);
    try t_.expectEqual(head_bytes + 25 * size, a.len);
    for (0..25) |j| {
        const m: *const Meta = @ptrCast(@alignCast(a[head_bytes + j * size ..].ptr));
        const token: u32 = @intCast(5 + j * 3 % 80);
        try t_.expect(m.done == 1 and m.j == j and m.top[0] == token and m.target == 5 + (j + 1) * 3 % 80);
        const place: [3]usize = if (j < 16) .{ 0, j, 16 } else if (j < 19) .{ 1, j - 16, 3 } else if (j < 20) .{ 2, 0, 1 } else .{ 3, j - 20, 6 };
        try t_.expect(m.round == place[0] and m.row == place[1] and m.at == place[1] and m.rows == place[2] and m.width == place[2]);
        try t_.expectEqual(token, std.mem.bytesToValue(u32, a[head_bytes + j * size + @sizeOf(Meta) ..][0..4]));
    }
    const full = try readOut(&dir, "a.full");
    defer t_.allocator.free(full);
    try t_.expectEqual(head_bytes + 4 * 100 * 4, full.len); // records 0, 7, 14 and 21
    try t_.expectEqualSlices(u8, a[0..head_bytes], full[0..head_bytes]);
    try t_.expectEqual(@as(f32, 1), std.mem.bytesToValue(f32, full[head_bytes + (2 * 100 + 5 + 14 * 3 % 80) * 4 ..][0..4]));
    // the run compared with it: the first one's tokens, so the same values here
    var again: std.ArrayList([2]u8) = .empty;
    try through(&dir, json.written(), true, &again);
    defer again.deinit(t_.allocator);
    const b = try readOut(&dir, "b");
    defer t_.allocator.free(b);
    const short = Forced.recordBytes(4, true);
    try t_.expectEqual(head_bytes + 25 * short, b.len);
    for (0..25) |j| try t_.expectEqualSlices(u8, a[head_bytes + j * size + @sizeOf(Meta) + 16 ..][0..16], b[head_bytes + j * short + @sizeOf(Meta) ..][0..16]);
    // which run it goes by; the sequence is the one kl.py takes from the records
    const at = std.mem.indexOf(u8, a, "\"run\": \"").? + 8;
    try t_.expect(std.mem.indexOf(u8, b[0..head_bytes], a[at..][0..32]).? == std.mem.indexOf(u8, b, "\"a\": \"").? + 6);
    for ([_][]const u8{ a, b }) |x| try t_.expect(std.mem.indexOf(u8, x[0..head_bytes], "\"sequence\": 394262454,") != null);
    // another file's REF is refused
    try dir.dir.writeFile(t_.io, .{ .sub_path = "texts.json", .data = "{\"k\": 4, \"full_every\": 7, \"texts\": [{\"name\": \"x\", \"prompt\": [1], \"rows\": [1], \"tokens\": [5, 6]}]}" });
    var pb: [2][128]u8 = undefined;
    try t_.expectError(error.ForcedRefIsOfAnotherFile, Forced.open(t_.allocator, t_.io, try std.fmt.bufPrint(&pb[0], ".zig-cache/tmp/{s}/texts.json", .{&dir.sub_path}), "/dev/null", try std.fmt.bufPrint(&pb[1], ".zig-cache/tmp/{s}/a", .{&dir.sub_path}), 100, 16, ""));
}

test "two forced texts at once share rounds of both their rows; one that ends leaves the other its windows" {
    var dir = t_.tmpDir(.{});
    defer dir.cleanup();
    var json: std.Io.Writer.Allocating = .init(t_.allocator);
    defer json.deinit();
    try json.writer.writeAll("{\"k\": 2, \"full_every\": 100, \"texts\": [{\"name\": \"one\", \"prompt\": [1, 2, 3], \"rows\": [8], \"tokens\": [5");
    for (1..40) |i| try json.writer.print(", {d}", .{5 + i * 3 % 80});
    try json.writer.writeAll("]}, {\"name\": \"two\", \"prompt\": [1, 2], \"rows\": [8, 4], \"tokens\": [6");
    for (1..19) |i| try json.writer.print(", {d}", .{6 + i * 7 % 80});
    try json.writer.writeAll("]}]}");
    var widths: std.ArrayList([2]u8) = .empty;
    try through(&dir, json.written(), false, &widths);
    defer widths.deinit(t_.allocator);
    // (39 and 18 records; "two" ends inside its third window of 8, seven rows)
    try t_.expectEqualSlices([2]u8, &.{ .{ 8, 8 }, .{ 8, 4 }, .{ 8, 7 }, .{ 8, 0 }, .{ 8, 0 } }, widths.items);
    const a = try readOut(&dir, "a");
    defer t_.allocator.free(a);
    const size = Forced.recordBytes(2, false);
    for (0..39 + 18) |n| {
        const m: *const Meta = @ptrCast(@alignCast(a[head_bytes + n * size ..].ptr));
        try t_.expect(m.done == 1 and m.text == @intFromBool(n >= 39) and m.j == n - 39 * @as(usize, m.text));
        if (m.text == 1) try t_.expect(m.row == 8 + m.at and m.streams == 2);
    }
}
