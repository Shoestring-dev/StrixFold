//! tf-dsv41-card-round check: rounds that must agree bit for bit, however their rows are split, grouped or placed.
const std = @import("std");
const dsv41 = @import("dsv41");
const host = @import("round_host.zig");
const slab = dsv41.card.slab;
const Host = host.Host;
const Part = host.Part;
const Result = host.Result;
const most = host.most;
const piece = host.piece;

/// The kernels' own answer to the head against the logits: the first largest; the 24 best, ties to the lower id.
fn headRight(r: *const Result, head: slab.HeadOut, i: usize) bool {
    const row = r.logitRow(i);
    var best: usize = 0;
    for (row, 0..) |v, j| if (v > row[best]) {
        best = j;
    };
    if (head == .argmax) return r.tok[i] == best;
    const c = r.cand[i * slab.cand_stride ..][0..slab.cand_stride];
    if (std.mem.readInt(u64, c[0..8], .little) != 0) return false;
    var low: f32 = std.math.inf(f32);
    var low_id: u32 = 0;
    var seen: [24]u32 = undefined;
    for (0..24) |j| {
        const v: f32 = @bitCast(std.mem.readInt(u32, c[8 + 8 * j ..][0..4], .little));
        const id = std.mem.readInt(u32, c[12 + 8 * j ..][0..4], .little);
        if (id >= row.len or row[id] != v or std.mem.indexOfScalar(u32, seen[0..j], id) != null) return false;
        seen[j] = id;
        if (v < low or (v == low and id > low_id)) {
            low = v;
            low_id = id;
        }
    }
    // nothing outside the list is before its last
    for (row, 0..) |v, j| if ((v > low or (v == low and j < low_id)) and std.mem.indexOfScalar(u32, &seen, @intCast(j)) == null) return false;
    return true;
}

pub fn check(h: *Host) !bool {
    const say = std.debug.print;
    var bad: usize = 0;
    // a clear is over when it returns: nothing is left on the stream the rounds' streams do not wait for
    for (0..5) |_| {
        try h.c.ctx.makeCurrent();
        try h.c.clear();
        if (h.c.d.api.cuStreamQuery(null) != 0) bad += 1;
        try h.c.zeroStore();
        if (h.c.d.api.cuStreamQuery(null) != 0) bad += 1;
    }
    // no position in its extent's last pair, the open pairs' scratch row
    {
        var d = try h.desc(&.{ .parts = &.{.{ .n = 5 }} });
        d.end[4] = d.base[4] + d.pos[4] + 3;
        if (!h.c.s.accepts(&d, h.c.context, h.c.pool, h.c.streams)) bad += 1;
        d.end[4] -= 1;
        if (h.c.s.accepts(&d, h.c.context, h.c.pool, h.c.streams)) bad += 1;
    }
    say("clears waited for, an extent's last pair refused: {d} failures\n", .{bad});
    var one = try Result.init(h.a);
    var two = try Result.init(h.a);
    for ([_]bool{ false, true }) |engram| {
        var rounds: usize = 0;
        for (1..most + 1) |n| {
            var first = true;
            // every split with at most 8 rows a group for a few sizes, else unsplit, the split of a round and 1 + rest
            for (1..n + 1) |a| {
                if (a > 8 or n - a > 8) continue;
                const usual = a == n or a == (n + 1) / 2 or a == 1 or a + 1 == n;
                if (!usual and n != 7) continue;
                const jitter: u32 = if (a % 2 == 1) 60 else 0;
                try h.run(&.{ .parts = &.{.{ .n = n }}, .a = a, .engram = engram, .jitter = jitter }, &two);
                rounds += 1;
                if (first) std.mem.swap(Result, &one, &two) else for (0..n) |i| if (two.differs(i, &one, i)) |what| {
                    bad += 1;
                    say("{d} rows as {d}+{d}: row {d}: {s} not the first split's\n", .{ n, a, n - a, i, what });
                };
                first = false;
            }
        }
        say("the splits, {s} Engram, 1 to 16 rows: {d} rounds, {d} failures so far\n", .{ if (engram) "with" else "without", rounds, bad });
    }
    // the heads
    var heads: usize = 0;
    for ([_]usize{ 1, 2, 5, 8, 11, 16 }) |n| for ([_]slab.HeadOut{ .full, .argmax, .candidates }) |head| {
        try h.run(&.{ .parts = &.{.{ .n = n }}, .head = head, .jitter = 30 }, &two);
        if (head == .full) std.mem.swap(Result, &one, &two) else for (0..n) |i| {
            if (two.differs(i, &one, i)) |what| {
                bad += 1;
                say("head {t}, {d} rows, row {d}: {s} not the full round's\n", .{ head, n, i, what });
            }
            if (!headRight(&two, head, i)) {
                bad += 1;
                say("head {t}, {d} rows, row {d}: not the logits' best\n", .{ head, n, i });
            }
        }
        heads += 1;
    };
    say("heads: {d} rounds, {d} failures so far\n", .{ heads, bad });
    // streams at their own slots and extents, deep and shallow, each against itself alone at slot 0, base 0
    const shift = [_]usize{ 0, 5001, 230000, 261445 };
    const slot = [_]usize{ 2, 0, 3, 1 };
    const base = [_]usize{ 524288, 0, 786432, 262144 };
    var alone: [4]Result = undefined;
    for (&alone, shift) |*r, s| {
        r.* = try Result.init(h.a);
        try h.run(&.{ .parts = &.{.{ .shift = s, .n = 8 }} }, r);
    }
    const sets = [_][4]usize{ .{ 4, 4, 4, 4 }, .{ 8, 0, 8, 0 }, .{ 1, 7, 3, 2 }, .{ 0, 5, 0, 6 }, .{ 0, 0, 1, 1 }, .{ 0, 0, 0, 8 }, .{ 3, 0, 0, 0 }, .{ 2, 2, 2, 1 }, .{ 0, 3, 5, 8 }, .{ 0, 0, 3, 0 } };
    var streams: usize = 0;
    for (0..2) |turn| for (sets) |set| {
        var parts: [4]Part = undefined;
        var n: usize = 0;
        for (0..4) |k| {
            const s = if (turn == 0) k else 3 - k; // the streams' order in the round
            if (set[s] == 0) continue;
            parts[n] = .{ .shift = shift[s], .n = set[s], .slot = slot[s], .base = base[s] };
            n += 1;
        }
        try h.run(&.{ .parts = parts[0..n], .head = if (turn == 0) .argmax else .candidates, .jitter = 60 }, &two);
        var i: usize = 0;
        for (parts[0..n]) |p| {
            const s = std.mem.indexOfScalar(usize, &shift, p.shift).?;
            for (0..p.n) |j| {
                if (two.differs(i, &alone[s], j)) |what| {
                    bad += 1;
                    say("streams {any}, turn {d}: stream {d} row {d}: {s} not the stream's alone\n", .{ set, turn, s, j, what });
                }
                i += 1;
            }
        }
        streams += 1;
    };
    say("1 to 4 streams at slots {any}, bases {any}, positions down to 300: {d} rounds, {d} failures so far\n", .{ slot, base, streams, bad });
    // the deepest bucket for shallower rows, their extent's end or the pool's far inside it: only visible keys are read
    if (h.c.context > 262144) {
        for (shift, slot, base, 0..) |x, y, z, s| {
            try h.run(&.{ .parts = &.{.{ .shift = x, .n = 7, .slot = y, .base = z }}, .bucket = h.c.context }, &two);
            for (0..7) |i| if (two.differs(i, &alone[s], i)) |what| {
                bad += 1;
                say("bucket {d}, stream {d} row {d}: {s} not its own bucket's\n", .{ h.c.context, s, i, what });
            };
        }
        say("4 streams in a bucket of {d}: {d} failures so far\n", .{ h.c.context, bad });
    }
    // the same rows in two rounds, one after the other: the second reads what the first stored
    {
        try h.run(&.{ .parts = &.{.{ .n = 5, .slot = 1, .base = 262144 }} }, null);
        try h.runOnly(&.{ .parts = &.{.{ .first = 5, .n = 3, .slot = 1, .base = 262144 }} }, &two);
        for (0..3) |i| if (two.differs(i, &alone[0], 5 + i)) |what| {
            bad += 1;
            say("rows 5 to 7 in a round of their own: row {d}: {s}\n", .{ i, what });
        };
        say("a round after a round: {d} failures so far\n", .{bad});
    }
    bad += try pairs(h, &one, &two);
    // the copies: what went to the card comes back
    {
        const back = h.mem.span(.{ .off = slab.state_off, .len = slab.image_bytes });
        const want = try h.a.dupe(u8, h.case.image);
        Host.spoilImage(want, h.case.pos0);
        try h.place(.{ .n = 1, .slot = 3, .base = 786432 });
        @memset(back, 0);
        try h.card.image(.from_card, 3, 0);
        if (!std.mem.eql(u8, back, want)) {
            bad += 1;
            say("a slot's image does not come back\n", .{});
        }
        var pieces: usize = 0;
        for (0..h.case.state / piece - 1) |k| {
            const at = h.case.pieceAt(k);
            const to = h.mem.span(.{ .off = slab.state_off + slab.state_step, .len = at.len });
            @memset(to, 0);
            try h.card.pool(.from_card, 786432, at.from, at.to, 1);
            if (!std.mem.eql(u8, to, h.case.pool[at.off..][0..at.len])) {
                bad += 1;
                say("pool piece {d} does not come back\n", .{k});
            }
            pieces += 1;
        }
        say("copies: an image and {d} pieces there and back, {d} failures so far\n", .{ pieces, bad });
    }
    say("RESULT: {s}\n", .{if (bad == 0) "PASS" else "FAIL"});
    return bad == 0;
}

/// The state's bytes a round at `pos` leaves, of slot 0 and base 0: the image, then its piece's pool rows.
fn stateOf(h: *Host, pos: usize, out: []u8) ![]u8 {
    const img = h.mem.span(.{ .off = slab.state_off, .len = slab.image_bytes });
    try h.card.image(.from_card, 0, 0);
    @memcpy(out[0..img.len], img);
    var list: [slab.pool_spans]slab.PoolSpan = undefined;
    const from = (pos - 4096) / 2 * 2;
    const to = pos + most; // (not the extent's last row: open pairs of both groups write it and nothing reads it)
    const n = try slab.poolSpans(0, from, to, &list);
    try h.card.pool(.from_card, 0, from, to, 1);
    @memcpy(out[img.len..][0..n], h.mem.span(.{ .off = slab.state_off + slab.state_step, .len = n }));
    return out[0 .. img.len + n];
}

/// A pair of positions cut by the groups' boundary: every split against the unsplit round, then the two broken orders.
fn pairs(h: *Host, one: *Result, two: *Result) !usize {
    const say = std.debug.print;
    var bad: usize = 0;
    var cut: usize = 0;
    var rounds: usize = 0;
    const len = slab.image_bytes + slab.state_step;
    const want = try h.a.alloc(u8, len);
    const got = try h.a.alloc(u8, len);
    for ([_]usize{ 0, 1 }) |shift| for (2..10) |n| {
        const pos = h.case.pos0 - shift;
        var state: []u8 = undefined;
        var first = true;
        var a = @min(n, 8) + 1;
        while (a > 1) {
            a -= 1;
            if (n - a > 8) continue;
            try h.run(&.{ .parts = &.{.{ .shift = shift, .n = n }}, .a = a, .hold_a = 200 }, if (first) one else two);
            rounds += 1;
            cut += @intFromBool(a < n and (pos + a) % 2 == 1);
            if (first) {
                state = try stateOf(h, pos, want);
                first = false;
                continue;
            }
            for (0..n) |i| if (two.differs(i, one, i)) |what| {
                bad += 1;
                say("  {d}+{d} rows from {d}, row {d}: {s} not the unsplit round's\n", .{ a, n - a, pos, i, what });
            };
            if (!std.mem.eql(u8, state, try stateOf(h, pos, got))) {
                bad += 1;
                say("  {d}+{d} rows from {d}: the rings, raw or pool rows are not the unsplit round's\n", .{ a, n - a, pos });
            }
        }
    };
    say("pairs: {d} rounds of 2 to 9 rows from an odd and an even position, {d} with a pair cut, B always ready first: {d} failures\n", .{ rounds, cut, bad });
    // broken on purpose; the pair's compressed rows, in B, must come out wrong in every ratio-2 layer
    for ([_]@TypeOf(h.c.s.broken){ .no_wait, .early }) |v| {
        const shift = 1; // an even first position: A = 1 row, the pair's first half
        const pos = h.case.pos0 - shift;
        var hits: usize = 0;
        var layers_hit: [3]usize = @splat(0);
        const tries = 20;
        for (0..tries) |_| {
            try h.run(&.{ .parts = &.{.{ .shift = shift, .n = 2 }}, .a = 2 }, one);
            var good: [3][256]u8 = undefined;
            for (&good, 0..) |*g, p| try pairRow(h, p, pos, g);
            h.c.s.broken = v;
            defer h.c.s.broken = .no;
            try h.run(&.{ .parts = &.{.{ .shift = shift, .n = 2 }}, .a = 1, .hold_a = 200 }, two);
            hits += @intFromBool(two.differs(1, one, 1) != null);
            for (good, 0..) |g, p| {
                var row: [256]u8 = undefined;
                try pairRow(h, p, pos, &row);
                layers_hit[p] += @intFromBool(!std.mem.eql(u8, &g, &row));
            }
        }
        // the state shows it even when no row picks the wrong one; without the wait B may still come late by chance
        const least: usize = if (v == .early) tries else 1;
        const caught = std.mem.min(usize, &layers_hit) >= least;
        if (!caught) bad += 1;
        say("pairs, broken on purpose ({t}): {d} of {d} rounds give another row; the cut pair's compressed row wrong in {d}, {d}, {d} of them at layers 2, 8, 14{s}\n", .{ v, hits, tries, layers_hit[0], layers_hit[1], layers_hit[2], if (caught) "" else "  NOT CAUGHT" });
    }
    return bad;
}

/// The codes of the compressed row that closes at pos + 1, of ratio-2 pool p, at base 0.
fn pairRow(h: *Host, p: usize, pos: usize, out: *[256]u8) !void {
    try h.c.ctx.makeCurrent();
    try h.c.d.check(h.c.d.api.cuMemcpyDtoH_v2(out, h.c.s.st.planes[p][0] + pos / 2 * 256, 256), "cuMemcpyDtoH");
}
