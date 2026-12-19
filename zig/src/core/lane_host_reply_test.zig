//! LaneHost.reply_rows: states kept inside replies (the fake draws from its whole history, so a wrong state shows).
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const LaneHost = api.LaneHost;
const Id = api.Id;
const Event = api.Event;
const Request = api.Request;
const Reason = api.Reason;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const gpa = std.testing.allocator;

const think_close = [_]u32{ 190, 191, 192 }; // no token the fake draws (its vocabulary ends at 97)

/// A conversation's first prompt: 16 tokens to cut to length, told apart from the other conversations' by the first.
fn opening(seed: u32) [16]u32 {
    return .{ seed, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3 };
}

/// Token `i` of the fake's greedy reply to `prompt`.
fn drawn(prompt: []const u32, i: usize) u32 {
    var history: [64]u32 = undefined;
    @memcpy(history[0..prompt.len], prompt);
    for (prompt.len..prompt.len + i + 1) |n| history[n] = lanes.fake.next(history[0..n], null, n);
    return history[prompt.len + i];
}

/// `tokens` are what a fresh pass over `prompt` gives, with think_close forced from token `closed_at` on.
fn expectReply(prompt: []const u32, tokens: []const u32, closed_at: ?usize) !void {
    var history: std.ArrayList(u32) = .empty;
    defer history.deinit(gpa);
    try history.appendSlice(gpa, prompt);
    for (tokens, 0..) |t, i| {
        const forced = if (closed_at) |c| i >= c and i < c + think_close.len else false;
        const want: u32 = if (forced) think_close[i - closed_at.?] else lanes.fake.next(history.items, null, history.items.len);
        try expectEqual(want, t);
        try history.append(gpa, t);
    }
}

/// One request's tokens, its cached count and its end; `then` happens on the host's thread once `at` tokens are out.
const Reply = struct {
    rig: *Rig,
    id: Id,
    mutex: std.Io.Mutex = .init,
    tokens: std.ArrayList(u32) = .empty,
    cached: ?u32 = null,
    done: ?Reason = null,
    at: usize = 0,
    then: union(enum) { nothing, cancel, submit: struct { reply: *Reply, request: *const Request } } = .nothing,

    fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
        const q: *Reply = @ptrCast(@alignCast(ctx));
        q.mutex.lockUncancelable(std.testing.io);
        switch (e.*) {
            .prefilled => |c| q.cached = c,
            .tokens => |t| q.tokens.appendSlice(gpa, t) catch {},
            .finished => |f| q.done = f.reason,
        }
        const then = q.then;
        const due = q.done == null and q.tokens.items.len >= q.at;
        if (due) q.then = .nothing;
        const rig = q.rig;
        const id = q.id;
        q.mutex.unlock(std.testing.io);
        if (due) switch (then) {
            .nothing => {},
            .cancel => rig.host.engine().cancel(id),
            .submit => |x| rig.submit(x.reply, x.request) catch unreachable,
        };
    }

    fn wait(q: *Reply) ?Reason {
        for (0..10000) |_| {
            q.mutex.lockUncancelable(std.testing.io);
            const d = q.done;
            q.mutex.unlock(std.testing.io);
            if (d) |reason| return reason;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
        return null;
    }
};

/// One state kept during a reply, as the host and the fake stood at the save.
const Save = struct {
    at: u32,
    prompt_len: usize,
    rows: usize, // in the stream's cache
    reason: lanes.stream.Reason, // the stream's end (none: it goes on)
    in_window: bool, // `at` is inside the round's verify window, past its first row's start
    cut_window: bool, // and that window lost rows after the kept ones
    round: u64,
    hits: u64, // the store had counted by then
    paused: bool, // another request's prompt pass was paused
};

const Setup = struct {
    rows: u32, // LaneHost.reply_rows
    grid: u32 = 0, // and reply_grid
    heads: bool = false, // a draft head's windows (six rows) instead of one-token rounds and copies
    budget: u64 = 1 << 20,
    chunks: usize = 1, // a prompt pass's, one a slice while another stream decodes
    cache_images: bool = false,
};

/// A lane host of three lanes over the fake, its prompt cache, and the states its replies kept.
const Rig = struct {
    cfg: lanes.Config,
    target: lanes.fake.Fake,
    clock: lanes.fake.FixedClock,
    core: lanes.Engine,
    store: pc.Store,
    host: LaneHost,
    saves: std.ArrayList(Save),
    wrong: usize, // reply keeps not at the last boundary their stream's cache passed
    last_id: Id,
    stopped: bool,

    fn start(r: *Rig, o: Setup) !void {
        var costs: [16]lanes.config.Cost = undefined;
        for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 32.0 + 5.0 * @as(f64, @floatFromInt(w)) };
        r.cfg = if (o.heads)
            try lanes.Config.init(gpa, .{ .exact_width = 6, .gpu_tokens = true, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 5, .window_costs = costs[0..6], .shared_costs = &costs, .hidden_rows = true, .batch_rows = 16, .draft_probabilities = true, .draft_streams = true }, 6, 5)
        else
            try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        r.target = .{ .gpa = gpa, .prefill_chunks = o.chunks, .slice_chunks = 1 };
        r.clock = .{};
        r.core = lanes.Engine.init(gpa, &r.cfg, r.target.backend(), r.clock.clock());
        r.store = pc.Store.init(gpa, .{ .ptr = r, .vtable = &.{ .bytes = bytes, .save = save, .restore = restore, .drop = drop } }, .{ .min_gap = 4, .min_prompt = 0 }, o.budget);
        r.host = LaneHost.init(gpa, std.testing.io, &r.core, .{ .lanes = 3, .fill_slice_ns = std.time.ns_per_s });
        r.host.cache = &r.store;
        r.host.cache_images = o.cache_images;
        r.host.reply_rows = o.rows;
        r.host.reply_grid = o.grid;
        r.saves = .empty;
        r.wrong = 0;
        r.last_id = 100; // (the next turns'; a test numbers its own requests below it)
        r.stopped = false;
        try r.host.start();
    }

    fn stop(r: *Rig) void {
        if (!r.stopped) r.host.stop();
        r.stopped = true;
    }

    fn deinit(r: *Rig) void {
        r.stop();
        r.saves.deinit(gpa);
        r.store.deinit();
        r.core.deinit();
        r.target.deinit();
        r.cfg.deinit(gpa);
    }

    /// The host stopped: no lane left, no keep failed or misplaced, and every state's rows are its key's tokens.
    fn finish(r: *Rig) !void {
        r.stop();
        try expectEqual(@as(usize, 0), r.target.lanes.count());
        try expectEqual(@as(u64, 0), r.store.counts.failed);
        try expectEqual(@as(usize, 0), r.wrong);
        for (r.store.entries.items) |e| {
            if (!std.mem.allEqual(u8, &e.seal, 0)) continue; // a picture's positions: key ids, not the rows' tokens
            const kept: *const std.ArrayList(u32) = @ptrCast(@alignCast(e.saved));
            try std.testing.expectEqualSlices(u32, e.tokens, kept.items);
        }
    }

    fn of(ptr: *anyopaque) *Rig {
        return @ptrCast(@alignCast(ptr));
    }

    fn bytes(_: *anyopaque, at: u32) u64 {
        return 64 + 4 * @as(u64, at);
    }

    fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!pc.Saved {
        const r = of(ptr);
        const s: *lanes.Stream = @ptrCast(@alignCast(owner.?));
        if (at >= s.prompt_len) { // a reply's (a prompt pass keeps short of the prompt's end)
            const l = r.target.lanes.getPtr(s) orelse return error.Released;
            const rows = l.history.items.len;
            const every = r.host.reply_rows;
            if (every == 0 or at % every != 0 or rows < at or rows - at >= every or s.cache_len != rows) r.wrong += 1;
            const in_window = l.base < at;
            try r.saves.append(gpa, .{
                .at = at,
                .prompt_len = s.prompt_len,
                .rows = rows,
                .reason = s.reason,
                .in_window = in_window,
                .cut_window = in_window and l.base + l.rows.items.len > rows,
                .round = r.target.rounds,
                .hits = r.store.counts.hits,
                .paused = r.host.filling != null,
            });
        }
        return r.target.save(s, at);
    }

    fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {
        return error.BackendRestores; // lane-core backends restore inside their own prompt pass
    }

    fn drop(ptr: *anyopaque, saved: pc.Saved) void {
        of(ptr).target.drop(saved);
    }

    fn submit(r: *Rig, q: *Reply, request: *const Request) api.SubmitError!void {
        try r.host.engine().submit(q.id, request, .{ .ctx = q, .event = Reply.event });
    }

    /// A request run to its end, which must be `reason`.
    fn turn(r: *Rig, q: *Reply, request: *const Request, reason: Reason) !void {
        try r.submit(q, request);
        try expectEqual(@as(?Reason, reason), q.wait());
    }

    /// The next turn: `before`, the reply, a tool result. Its output must be a fresh pass's; returns where it resumed.
    fn next(r: *Rig, before: []const u32, reply: []const u32, images: []const api.Image) !u32 {
        const prompt = try std.mem.concat(gpa, u32, &.{ before, reply, &.{ 7, 7, 5, 3 } });
        defer gpa.free(prompt);
        r.last_id += 1;
        var q: Reply = .{ .rig = r, .id = r.last_id };
        defer q.tokens.deinit(gpa);
        const request: Request = .{ .prompt = prompt, .images = images, .max_tokens = 5 };
        try r.turn(&q, &request, .length);
        try expectEqual(@as(usize, 5), q.tokens.items.len);
        try expectReply(prompt, q.tokens.items, null);
        return q.cached.?;
    }
};

test "with reply_rows 0 a long reply keeps nothing: the prompt's state alone, and the next turn resumes there" {
    for ([_]bool{ false, true }) |heads| {
        var r: Rig = undefined;
        try r.start(.{ .rows = 0, .heads = heads });
        defer r.deinit();
        const prompt = opening(3)[0..10].*;
        var q: Reply = .{ .rig = &r, .id = 1 };
        defer q.tokens.deinit(gpa);
        try r.turn(&q, &.{ .prompt = &prompt, .max_tokens = 48, .history_len = 8 }, .length);
        try expectReply(&prompt, q.tokens.items, null);
        try expectEqual(pc.Counts{ .misses = 1, .kept = 1 }, r.store.counts);
        try expectEqual(@as(usize, 1), r.store.entries.items.len);
        try expectEqual(@as(u32, 8), r.store.entries.items[0].at);
        try expectEqual(@as(u32, 8), try r.next(&prompt, q.tokens.items, &.{}));
        try expectEqual(pc.Counts{ .hits = 1, .misses = 1, .kept = 1 }, r.store.counts);
        try expectEqual(@as(usize, 0), r.saves.items.len);
        try r.finish();
    }
}

test "a reply keeps a state at each boundary it crosses, one or several, and the next turn resumes at the last" {
    const Case = struct { max_tokens: u32, ats: []const u32 };
    for ([_]bool{ false, true }) |heads| for ([_]Case{ .{ .max_tokens = 12, .ats = &.{16} }, .{ .max_tokens = 48, .ats = &.{ 16, 32, 48 } } }) |c| {
        var r: Rig = undefined;
        try r.start(.{ .rows = 16, .heads = heads });
        defer r.deinit();
        const prompt = opening(3)[0..10].*;
        var q: Reply = .{ .rig = &r, .id = 1 };
        defer q.tokens.deinit(gpa);
        try r.turn(&q, &.{ .prompt = &prompt, .max_tokens = c.max_tokens, .history_len = 8 }, .length);
        try expectReply(&prompt, q.tokens.items, null); // the keeps changed nothing in the reply itself
        try expectEqual(c.ats.len, r.saves.items.len);
        for (c.ats, r.saves.items) |at, s| try expectEqual(at, s.at);
        try expectEqual(pc.Counts{ .misses = 1, .kept = 1 + c.ats.len }, r.store.counts);
        try expectEqual(c.ats[c.ats.len - 1], try r.next(&prompt, q.tokens.items, &.{}));
        try expectEqual(@as(u64, 1), r.store.counts.hits);
        try r.finish();
    };
}

test "with a grid a long reply leaves its newest two states and the grid's; the next turn resumes at the last" {
    var r: Rig = undefined;
    try r.start(.{ .rows = 4, .grid = 16, .heads = true });
    defer r.deinit();
    const prompt = opening(3)[0..10].*;
    var q: Reply = .{ .rig = &r, .id = 1 };
    defer q.tokens.deinit(gpa);
    try r.turn(&q, &.{ .prompt = &prompt, .max_tokens = 48, .history_len = 8 }, .length);
    try expectReply(&prompt, q.tokens.items, null);
    const last = r.saves.items[r.saves.items.len - 1].at;
    try std.testing.expect(last >= 52 and r.saves.items.len > 6);
    r.store.counts.hits = 0;
    for (r.store.entries.items) |e| if (e.reply) try std.testing.expect(e.at % 16 == 0 or e.at + 4 >= last);
    try expectEqual(last, try r.next(&prompt, q.tokens.items, &.{}));
    try r.finish();
}

test "a round that crosses several boundaries keeps one state, at the last of them" {
    var r: Rig = undefined;
    try r.start(.{ .rows = 2, .heads = true });
    defer r.deinit();
    const prompt = opening(3)[0..9].*;
    var q: Reply = .{ .rig = &r, .id = 1 };
    defer q.tokens.deinit(gpa);
    try r.turn(&q, &.{ .prompt = &prompt, .max_tokens = 40 }, .length);
    const last = r.target.released_rows / 2 * 2;
    var skipped = false;
    for (r.saves.items, 0..) |s, i| {
        if (i == 0) continue;
        const before = r.saves.items[i - 1];
        try expect(s.at > before.at and s.round != before.round);
        if (s.at > before.at + 2) skipped = true;
    }
    try expect(skipped); // (Rig.save checks that each stands at the last boundary passed)
    try expectEqual(last, try r.next(&prompt, q.tokens.items, &.{}));
    try r.finish();
}

test "a boundary one token past the prompt is kept after the reply's first round" {
    for ([_]bool{ false, true }) |heads| { // without heads the admission itself feeds that token, before any round
        var r: Rig = undefined;
        try r.start(.{ .rows = 16, .heads = heads });
        defer r.deinit();
        const prompt = opening(3)[0..15].*;
        var q: Reply = .{ .rig = &r, .id = 1 };
        defer q.tokens.deinit(gpa);
        try r.turn(&q, &.{ .prompt = &prompt, .max_tokens = 8 }, .length);
        try expectEqual(@as(u32, 16), try r.next(&prompt, q.tokens.items, &.{}));
        try r.finish();
    }
}

test "a next turn that changes a token of the reply resumes at the last state before it" {
    const Case = struct { token: usize, cached: u32 }; // the changed token's place in the prompt
    for ([_]bool{ false, true }) |heads| {
        var r: Rig = undefined;
        try r.start(.{ .rows = 16, .heads = heads });
        defer r.deinit();
        const prompt = opening(3)[0..10].*;
        var q: Reply = .{ .rig = &r, .id = 1 };
        defer q.tokens.deinit(gpa);
        try r.turn(&q, &.{ .prompt = &prompt, .max_tokens = 48, .history_len = 8 }, .length);
        for ([_]Case{ .{ .token = 36, .cached = 32 }, .{ .token = 32, .cached = 32 }, .{ .token = 31, .cached = 16 }, .{ .token = 12, .cached = 8 } }) |c| {
            const edited = try gpa.dupe(u32, q.tokens.items);
            defer gpa.free(edited);
            const t = &edited[c.token - prompt.len];
            t.* = (t.* + 1) % lanes.fake.vocab;
            try expectEqual(c.cached, try r.next(&prompt, edited, &.{}));
        }
        try expectEqual(@as(u32, 48), try r.next(&prompt, q.tokens.items, &.{})); // the reply as it was
        try r.finish();
    }
}

test "a round that ends the stream exactly at a boundary keeps its state before the release" {
    for ([_]Reason{ .length, .stop }) |reason| {
        var r: Rig = undefined;
        try r.start(.{ .rows = 16 });
        defer r.deinit();
        const prompt = opening(3)[0..10].*;
        const eos = [_]u32{drawn(&prompt, 5)};
        var q: Reply = .{ .rig = &r, .id = 1 };
        defer q.tokens.deinit(gpa);
        const request: Request = if (reason == .length) .{ .prompt = &prompt, .max_tokens = 6 } else .{ .prompt = &prompt, .max_tokens = 40, .eos = &eos };
        try r.turn(&q, &request, reason);
        try expectEqual(@as(usize, 6), q.tokens.items.len);
        try expectEqual(@as(usize, 1), r.saves.items.len);
        try expect(r.saves.items[0].reason != .none);
        try expectEqual(@as(u32, 16), try r.next(&prompt, q.tokens.items, &.{}));
        try r.finish();
    }
}

test "drafted windows across a boundary, ended by EOS or max_tokens or partly rejected, keep the rows they kept" {
    var r: Rig = undefined;
    try r.start(.{ .rows = 4, .heads = true });
    defer r.deinit();
    for ([_]Reason{ .length, .stop }) |reason| for (0..24) |k| {
        const seed: u32 = @intCast(20 + k + if (reason == .stop) @as(usize, 30) else 0);
        const prompt = opening(seed)[0..10].*;
        const eos = [_]u32{drawn(&prompt, 5 + k)};
        var q: Reply = .{ .rig = &r, .id = seed };
        defer q.tokens.deinit(gpa);
        // (history_len is a multiple of 4: a reply that ends before its first boundary resumes there)
        const request: Request = if (reason == .length) .{ .prompt = &prompt, .max_tokens = @intCast(6 + k), .history_len = 8 } else .{ .prompt = &prompt, .max_tokens = 60, .history_len = 8, .eos = &eos };
        try r.turn(&q, &request, reason);
        try expectReply(&prompt, q.tokens.items, null);
        const last = r.target.released_rows / 4 * 4;
        try expectEqual(last, try r.next(&prompt, q.tokens.items, &.{}));
    };
    var ended = [_]usize{ 0, 0 }; // by max_tokens, by EOS: in the crossing round, with drafts kept past the boundary
    var rejected: usize = 0; // the window went on past the boundary, and the target refused its last drafts
    for (r.saves.items) |s| {
        if (s.in_window and s.rows > s.at and s.reason == .length) ended[0] += 1;
        if (s.in_window and s.rows > s.at and s.reason == .stop) ended[1] += 1;
        if (s.cut_window and s.reason == .none) rejected += 1;
    }
    try expect(ended[0] > 0 and ended[1] > 0 and rejected > 0); // the cases did meet what they are here for
    try r.finish();
}

test "a thinking budget's forced close before, across and after a boundary is in the state's key and its rows" {
    for ([_]bool{ false, true }) |heads| {
        var r: Rig = undefined;
        try r.start(.{ .rows = 16, .heads = heads });
        defer r.deinit();
        for (3..9) |budget| { // the close starts at token 12 to 17 of the context
            const prompt = opening(@intCast(20 + budget))[0..10].*;
            var q: Reply = .{ .rig = &r, .id = budget };
            defer q.tokens.deinit(gpa);
            try r.turn(&q, &.{ .prompt = &prompt, .max_tokens = 12, .think_budget = @intCast(budget), .think_close = &think_close, .think_end = think_close[1] }, .length);
            try expectReply(&prompt, q.tokens.items, budget - 1);
            try expectEqual(@as(u32, 16), try r.next(&prompt, q.tokens.items, &.{}));
        }
        try r.finish();
    }
}

test "the loop guard's forced close before, across and after a boundary is in the state's key and its rows" {
    // the fake's greedy reply repeats every 16 tokens (each is 8 times the last plus 3, modulo 97)
    const fires = lanes.stream.loop_warm_in + lanes.stream.loop_min_run + 16;
    for ([_]bool{ false, true }) |heads| {
        var r: Rig = undefined;
        try r.start(.{ .rows = 88, .heads = heads });
        defer r.deinit();
        for (12..17) |len| { // the boundary at 352 comes after 4 to 0 tokens past the loop's last
            const full = opening(@intCast(20 + len));
            const prompt = full[0..len];
            var q: Reply = .{ .rig = &r, .id = len };
            defer q.tokens.deinit(gpa);
            try r.turn(&q, &.{ .prompt = prompt, .max_tokens = fires + 9, .think_close = &think_close, .think_end = think_close[1], .loop_guard = true }, .length);
            try expectEqual(@as(usize, fires + 9), q.tokens.items.len);
            try expectReply(prompt, q.tokens.items, fires);
            try expectEqual(@as(u32, 352), try r.next(prompt, q.tokens.items, &.{}));
        }
        try r.finish();
    }
}

test "a reply cancelled around a boundary leaves the states it kept; the next turns resume at them" {
    for ([_]bool{ false, true }) |heads| {
        var r: Rig = undefined;
        try r.start(.{ .rows = 8, .heads = heads });
        defer r.deinit();
        for (34..44) |at| {
            const prompt = opening(@intCast(at))[0..10].*;
            var q: Reply = .{ .rig = &r, .id = at, .at = at, .then = .cancel };
            defer q.tokens.deinit(gpa);
            try r.turn(&q, &.{ .prompt = &prompt, .max_tokens = 1 << 30 }, .cancelled);
            try expectReply(&prompt, q.tokens.items, null);
            const last = r.target.released_rows / 8 * 8;
            try expectEqual(last, try r.next(&prompt, q.tokens.items, &.{}));
            try expectEqual(@as(u32, 32), try r.next(&prompt, q.tokens.items[0..25], &.{}));
        }
        try r.finish();
    }
}

test "a reply's keep evicting the state a paused pass resumed from: the hit is counted first, and once" {
    for ([_]bool{ false, true }) |heads| for ([_]bool{ true, false }) |tight| {
        var r: Rig = undefined;
        // the first conversation's state is 96 bytes, the reply's at 32 tokens 192: the tight budget holds one of them
        try r.start(.{ .rows = 32, .heads = heads, .chunks = 60, .budget = if (tight) 200 else 1 << 20 });
        defer r.deinit();
        const first = opening(3)[0..10].*;
        var q1: Reply = .{ .rig = &r, .id = 1 };
        defer q1.tokens.deinit(gpa);
        try r.turn(&q1, &.{ .prompt = &first, .max_tokens = 4, .history_len = 8 }, .length);
        // its next turn's long pass starts once another conversation's reply has 4 tokens, and pauses after each chunk
        const longer = try std.mem.concat(gpa, u32, &.{ &first, q1.tokens.items, &.{ 7, 7, 5, 3 } });
        defer gpa.free(longer);
        var paused: Reply = .{ .rig = &r, .id = 2 };
        defer paused.tokens.deinit(gpa);
        const paused_request: Request = .{ .prompt = longer, .max_tokens = 8 };
        const other = opening(40)[0..9].*;
        var q3: Reply = .{ .rig = &r, .id = 3, .at = 4, .then = .{ .submit = .{ .reply = &paused, .request = &paused_request } } };
        defer q3.tokens.deinit(gpa);
        try r.turn(&q3, &.{ .prompt = &other, .max_tokens = 30 }, .length);
        try expectEqual(@as(?Reason, .length), paused.wait());
        try expectReply(&other, q3.tokens.items, null);
        try expectEqual(@as(?u32, 8), paused.cached);
        try expectEqual(@as(usize, 8), paused.tokens.items.len);
        try expectReply(longer, paused.tokens.items, null);
        try expectEqual(@as(usize, 1), r.saves.items.len);
        try expect(r.saves.items[0].paused);
        if (tight) try expectEqual(@as(u64, 1), r.saves.items[0].hits); // reported before its entry was freed
        try expectEqual(pc.Counts{ .hits = 1, .misses = 2, .kept = 2, .evicted = if (tight) 1 else 0 }, r.store.counts);
        try expectEqual(@as(u32, 32), try r.next(&other, q3.tokens.items, &.{}));
        try r.finish();
    };
}

test "a reply to a picture resumes with the same picture, not with another or none" {
    const prompt = [_]u32{ 3, 1, 11, 11, 11, 9, 2, 6, 5, 3 }; // the span's three positions hold the image token
    const picture = [_]api.Image{.{ .at = 2, .tokens = 3, .bytes = "picture A" }};
    const another = [_]api.Image{.{ .at = 2, .tokens = 3, .bytes = "picture B" }};
    for ([_]bool{ true, false }) |keyed| {
        var r: Rig = undefined;
        try r.start(.{ .rows = 16, .cache_images = keyed });
        defer r.deinit();
        var q: Reply = .{ .rig = &r, .id = 1 };
        defer q.tokens.deinit(gpa);
        try r.turn(&q, &.{ .prompt = &prompt, .images = &picture, .max_tokens = 12, .history_len = 8 }, .length);
        // a backend that keys no pictures keeps nothing: the tokens alone would serve any picture
        try expectEqual(@as(usize, if (keyed) 1 else 0), r.saves.items.len);
        try expectEqual(@as(usize, if (keyed) 2 else 0), r.store.entries.items.len);
        try expectEqual(@as(u32, if (keyed) 16 else 0), try r.next(&prompt, q.tokens.items, &picture));
        try expectEqual(@as(u32, 0), try r.next(&prompt, q.tokens.items, &another));
        try expectEqual(@as(u32, 0), try r.next(&prompt, q.tokens.items, &.{}));
        try r.finish();
    }
}

test "two replies in shared rounds cross at different rounds; each state resumes its own conversation only" {
    for ([_]bool{ false, true }) |heads| {
        var r: Rig = undefined;
        try r.start(.{ .rows = 16, .heads = heads });
        defer r.deinit();
        const one = opening(3)[0..10].*;
        const two = opening(40)[0..13].*;
        var q2: Reply = .{ .rig = &r, .id = 2 };
        defer q2.tokens.deinit(gpa);
        const request2: Request = .{ .prompt = &two, .max_tokens = 40, .history_len = 8 };
        var q1: Reply = .{ .rig = &r, .id = 1, .at = 1, .then = .{ .submit = .{ .reply = &q2, .request = &request2 } } };
        defer q1.tokens.deinit(gpa);
        try r.turn(&q1, &.{ .prompt = &one, .max_tokens = 40, .history_len = 8 }, .length);
        try expectEqual(@as(?Reason, .length), q2.wait());
        try expectEqual(@as(usize, 2), r.target.max_verify_streams);
        try expectReply(&one, q1.tokens.items, null);
        try expectReply(&two, q2.tokens.items, null);
        try expectEqual(@as(usize, 6), r.saves.items.len); // 16, 32 and 48 of each
        var apart = false;
        for (r.saves.items) |a| for (r.saves.items) |b| {
            if (a.at == b.at and a.prompt_len != b.prompt_len and a.round != b.round) apart = true;
        };
        try expect(apart);
        try expectEqual(@as(u32, 48), try r.next(&one, q1.tokens.items, &.{}));
        try expectEqual(@as(u32, 48), try r.next(&two, q2.tokens.items, &.{}));
        try expectEqual(@as(u32, 8), try r.next(&one, q2.tokens.items, &.{})); // the other's reply: the prompt's state
        try r.finish();
    }
}
