//! The prefill indexer's row split: the plan, not the wiring (docs/INDEXER-SPLIT.md).
//!
//! Today a prompt chunk runs the whole "prompt_keys" indexer loop on every TP2 rank (prompt.zig indexer): the same
//! rows, the same compressed keys, the same selection. The work grows with the history (rows x compressed keys); the
//! proposal is to give each rank one contiguous half of the row blocks and all-gather the int64 selections once a
//! chunk, which pays only at long contexts. This module is the pure arithmetic of that plan: how a prompt is cut into
//! the chunks the engine already runs, when a chunk is eligible (TF_DS_IDX_SPLIT), and which rows each rank owns.
//! It imports nothing but std, so `zig test zig/src/families/dsv41/indexer_split.zig` runs on any host; prompt.zig
//! still issues no collective for it (the spike refuses instead of serving an incomplete selection).
//!
//! Nothing here may disagree with the engine: key_elems and chunk_rows are prompt.zig's and model.zig's constants, and
//! blockRows repeats prompt.zig indexer's rb formula so the tests can drive the same numbers.
const std = @import("std");

/// prompt.zig key_elems: the indexer's [rows, n_comp] int64 keys a row block holds at most (model.py's rb * n_comp <=
/// 2^26 / 4 past 16 rows), and therefore the elements ch.keys holds at most.
pub const key_elems: usize = 1 << 24;

/// The compressed keys a chunk's end must reach before the split pays: the reference recipe's 65,536. The keyed
/// layers of this checkpoint are its ratio-2 ones (compress_ratios [0,0,2,...,2,1,...,1]), so a chunk qualifies from
/// token 131,072 of its context; a ratio-1 keyed layer would qualify from 65,536.
pub const default_min_comp: usize = 65536;

/// model.zig chunk_rows: a prompt runs in chunks that start at its multiples.
pub const chunk_rows: usize = 2048;

/// A half-open range of chunk rows.
pub const Range = struct {
    start: usize = 0,
    end: usize = 0,

    pub fn len(r: Range) usize {
        return r.end - r.start;
    }

    pub fn empty(r: Range) bool {
        return r.start == r.end;
    }
};

/// A prompt chunk of `end - start` rows (a served chunk, at multiples of chunk_rows) and whether its indexer rows
/// split. `split` is a property of the token range and the threshold only: the per-layer eligibility (keyed, buffer
/// fit, world) is splitOf's.
pub const Chunk = struct {
    start: usize,
    end: usize,
    split: bool,

    pub fn rows(c: Chunk) usize {
        return c.end - c.start;
    }
};

/// The prompt and threshold planChunks's convenience form assumes: the served chunk and this checkpoint's keyed
/// layers' ratio. planChunksWith takes other rules (tests, a ratio-1 keyed layer).
pub const Rules = struct {
    chunk_rows: usize = chunk_rows,
    /// The smallest ratio among the keyed indexer layers: their compressed keys end at chunk_end / ratio.
    ratio: usize = 2,
    /// Compressed keys a chunk's end must reach (default_min_comp).
    threshold: usize = default_min_comp,
};

/// The row block prompt.zig indexer runs: rows so [rows, n_comp] keys stay under key_elems (model.py: rb =
/// 2^26 / (4 n_comp) past 16 rows, at most the chunk's rows).
pub fn blockRows(n: usize, n_comp: usize) usize {
    return @max(16, @min(n, key_elems / @max(n_comp, 1)));
}

/// The rows each rank owns for a chunk of `n` rows split at a row-block boundary: rank 0 [0, h0), rank 1 [h0, n), h0
/// a multiple of `block_rows` (the last rank's part may leave the last block short). The boundary is the one that
/// evens the two parts' rows most (ties to the lower h0), as the replicated loop's blocks are the same rows, offsets
/// and launches either side. One block or none: rank 0 alone, rank 1 empty.
///
/// The ranges always cover [0, n) with no gap or overlap, and are block aligned except at n; the test proves the
/// boundary is the minimum of max(s * rb, n - s * rb) over s in [1, ceil(n / rb)).
pub fn partitionRows(n: usize, block_rows: usize) [2]Range {
    const rb = @max(block_rows, 1);
    const nb = if (n == 0) 0 else 1 + (n - 1) / rb;
    if (nb < 2) return .{ .{ .start = 0, .end = n }, .{ .start = n, .end = n } };
    var best: usize = 1;
    var best_max: usize = @max(rb, n - rb);
    var s: usize = 2;
    while (s < nb) : (s += 1) {
        const m = @max(s * rb, n - s * rb);
        if (m < best_max) {
            best = s;
            best_max = m;
        }
    }
    const h0 = best * rb;
    return .{ .{ .start = 0, .end = h0 }, .{ .start = h0, .end = n } };
}

/// What the indexer knows when it decides: the switch, the ranks, the path, and the chunk's shapes.
pub const Request = struct {
    /// TF_DS_IDX_SPLIT (default off; both ranks alike).
    enabled: bool = false,
    /// e.world (the collectives' world): the split is TP2's.
    world: usize = 2,
    /// The prompt_keys path (layers before the candidate source, a power-of-two selection width): the only one split.
    keyed: bool = true,
    /// The chunk's rows.
    n: usize = 0,
    /// The compressed keys the chunk's end is at for this layer ((start + n) / ratio).
    n_comp_end: usize = 0,
    /// prompt.zig indexer's rb (blockRows(n, n_comp_end)).
    block_rows: usize = 0,
    /// The selection width, min(index_topk, n_comp_end).
    kk: usize = 0,
    /// The elements ch.keys holds (key_elems at long contexts): the gather reuses it for [2, big, kk] int64.
    capacity: usize = key_elems,
    /// default_min_comp, unless a run lowers it.
    threshold: usize = default_min_comp,
};

/// Whether this chunk's rows split, and the rows each rank then owns. `rows` is the replicated whole chunk for rank 0
/// ({[0, n), [n, n)}) whenever `split` is false.
pub const Decision = struct {
    split: bool,
    rows: [2]Range,
};

/// The reference recipe's eligibility, in one place: the switch on, TP2, the keyed path, a chunk whose end reaches
/// `threshold` compressed keys, at least two row blocks, and a [2, big, kk] int64 gather that fits the keys buffer.
pub fn splitOf(r: Request) Decision {
    const whole: Decision = .{ .split = false, .rows = .{ .{ .start = 0, .end = r.n }, .{ .start = r.n, .end = r.n } } };
    if (!r.enabled or r.world != 2 or !r.keyed or r.kk == 0 or r.n_comp_end < r.threshold) return whole;
    const parts = partitionRows(r.n, r.block_rows);
    if (parts[1].empty()) return whole;
    const big = @max(parts[0].len(), parts[1].len());
    if (2 * big * r.kk > r.capacity) return whole;
    return .{ .split = true, .rows = parts };
}

/// Every served prompt chunk of a `tokens`-row prompt, and whether its indexer rows split. The chunks are the engine's:
/// [k * chunk_rows, min(tokens, (k + 1) * chunk_rows)). The caller frees the slice.
pub fn planChunksWith(gpa: std.mem.Allocator, tokens: usize, rules: Rules) error{ BadRules, OutOfMemory }![]Chunk {
    if (rules.chunk_rows == 0 or rules.ratio == 0) return error.BadRules;
    const count = if (tokens == 0) 0 else 1 + (tokens - 1) / rules.chunk_rows;
    const out = try gpa.alloc(Chunk, count);
    errdefer gpa.free(out);
    for (out, 0..) |*c, i| {
        const start = i * rules.chunk_rows;
        const end = @min(tokens, start + rules.chunk_rows);
        c.* = .{ .start = start, .end = end, .split = end / rules.ratio >= rules.threshold };
    }
    return out;
}

/// planChunksWith with the served chunk and this checkpoint's keyed ratio (Rules).
pub fn planChunks(gpa: std.mem.Allocator, tokens: usize, threshold: usize) error{ BadRules, OutOfMemory }![]Chunk {
    return planChunksWith(gpa, tokens, .{ .threshold = threshold });
}

// ---- tests: the partition math, the threshold, eligibility and determinism (no GPU work)

test "partitionRows covers the chunk, splits only at block boundaries, and the boundary evens the parts most" {
    const blocks = [_]usize{ 1, 2, 3, 7, 16, 33, 64, 256 };
    for (blocks) |rb| {
        var n: usize = 0;
        while (n <= 300) : (n += 1) {
            const p = partitionRows(n, rb);
            try std.testing.expectEqual(@as(usize, 0), p[0].start);
            try std.testing.expectEqual(n, p[1].end);
            try std.testing.expectEqual(p[0].end, p[1].start); // no gap, no overlap
            if (n == 0) {
                try std.testing.expect(p[0].empty() and p[1].empty());
                continue;
            }
            try std.testing.expect(p[0].end % rb == 0 or p[0].end == n);
            const nb = 1 + (n - 1) / rb;
            if (nb < 2) {
                try std.testing.expectEqual(@as(usize, n), p[0].len());
                try std.testing.expect(p[1].empty());
                continue;
            }
            try std.testing.expect(p[0].len() > 0 and p[1].len() > 0);
            // the chosen boundary minimizes the larger part over every block boundary
            var want: usize = std.math.maxInt(usize);
            var s: usize = 1;
            while (s < nb) : (s += 1) want = @min(want, @max(s * rb, n - s * rb));
            try std.testing.expectEqual(want, @max(p[0].len(), p[1].len()));
        }
    }
}

test "partitionRows at the served widths: 2,048 rows and rb 33 gives rank 0 1,023 rows, rank 1 1,025" {
    // a 2,048-row chunk ending at 500,000 compressed keys: rb = 2^24 / 500,000 = 33, nb = 63
    try std.testing.expectEqual(@as(usize, 33), blockRows(2048, 500_000));
    const p = partitionRows(2048, 33);
    try std.testing.expectEqual(@as(usize, 1023), p[0].end);
    try std.testing.expectEqual(@as(usize, 1023), p[0].len());
    try std.testing.expectEqual(@as(usize, 1025), p[1].len());
    // 1,025 rows a rank of 512 int64 selections: under the proxy's 4.25 MiB slot
    try std.testing.expect(1025 * 512 * 8 <= 4352 << 10);
}

test "blockRows: 16 rows at least, the chunk's rows at most, and 2^24 / n_comp between" {
    try std.testing.expectEqual(@as(usize, 16), blockRows(0, 1 << 20));
    try std.testing.expectEqual(@as(usize, 16), blockRows(100, 1 << 20));
    try std.testing.expectEqual(@as(usize, 100), blockRows(100, 1));
    try std.testing.expectEqual(@as(usize, 256), blockRows(2048, 65536));
    try std.testing.expectEqual(@as(usize, 33), blockRows(2048, 500_000));
    try std.testing.expectEqual(@as(usize, 2048), blockRows(2048, 8192));
}

test "planChunks: chunks cover the prompt at the served boundaries and split from the threshold's crossing" {
    const a = std.testing.allocator;
    {
        const plan = try planChunks(a, 0, default_min_comp);
        defer a.free(plan);
        try std.testing.expectEqual(@as(usize, 0), plan.len);
    }
    {
        const plan = try planChunks(a, 1, default_min_comp);
        defer a.free(plan);
        try std.testing.expectEqualDeep(Chunk{ .start = 0, .end = 1, .split = false }, plan[0]);
    }
    {
        const plan = try planChunks(a, 2049, default_min_comp);
        defer a.free(plan);
        try std.testing.expectEqual(@as(usize, 2), plan.len);
        try std.testing.expectEqual(@as(usize, 2048), plan[1].start);
        try std.testing.expectEqual(@as(usize, 2049), plan[1].end);
    }
    {
        // ratio 2: token 131,072 is compressed key 65,536, the first chunk end that qualifies; the chunk before it
        // ends at 129,024 (64,512 keys) and stays replicated
        const plan = try planChunks(a, 131_071, default_min_comp);
        defer a.free(plan);
        try std.testing.expect(!plan[plan.len - 1].split);
    }
    {
        const plan = try planChunks(a, 131_072, default_min_comp);
        defer a.free(plan);
        try std.testing.expectEqual(@as(usize, 64), plan.len);
        for (plan[0..63]) |c| try std.testing.expect(!c.split);
        try std.testing.expect(plan[63].split);
        try std.testing.expectEqual(@as(usize, 131_072), plan[63].end);
    }
    {
        // 1M tokens: 489 chunks, the first 63 replicated, all the rest split
        const plan = try planChunks(a, 1_000_000, default_min_comp);
        defer a.free(plan);
        try std.testing.expectEqual(@as(usize, 489), plan.len);
        try std.testing.expectEqual(@as(usize, 1_000_000), plan[plan.len - 1].end);
        for (plan, 0..) |c, i| try std.testing.expectEqual(i >= 63, c.split);
        for (plan, 0..) |c, i| {
            if (i != 0) try std.testing.expectEqual(plan[i - 1].end, c.start);
            try std.testing.expect(c.rows() >= 1 and c.rows() <= chunk_rows);
        }
    }
    {
        // a ratio-1 keyed layer crosses at token 65,536 (chunk 31 ends at 65,536)
        const plan = try planChunksWith(a, 65_536, .{ .ratio = 1 });
        defer a.free(plan);
        try std.testing.expectEqual(@as(usize, 32), plan.len);
        try std.testing.expect(!plan[30].split);
        try std.testing.expect(plan[31].split);
    }
    {
        // a threshold above the prompt, and the planner's own refusals
        const plan = try planChunksWith(a, 100_000, .{ .ratio = 2, .threshold = 1 << 20 });
        defer a.free(plan);
        for (plan) |c| try std.testing.expect(!c.split);
        try std.testing.expectError(error.BadRules, planChunksWith(a, 1, .{ .chunk_rows = 0 }));
        try std.testing.expectError(error.BadRules, planChunksWith(a, 1, .{ .ratio = 0 }));
    }
}

test "splitOf: the reference's eligibility, and the rows each rank owns" {
    // 2,048 rows ending at 65,536 compressed keys: rb 256, eight blocks, an even 1,024-row split
    const base: Request = .{ .enabled = true, .n = 2048, .n_comp_end = 65536, .block_rows = 256, .kk = 512 };
    {
        const d = splitOf(base);
        try std.testing.expect(d.split);
        try std.testing.expectEqual(@as(usize, 1024), d.rows[0].end);
        try std.testing.expectEqual(@as(usize, 1024), d.rows[1].len());
    }
    {
        // the switch off, a world that is not TP2, a non-keyed path, a chunk below the threshold, no selection
        const off = [_]Request{
            .{ .n = base.n, .n_comp_end = base.n_comp_end, .block_rows = base.block_rows, .kk = base.kk },
            .{ .enabled = true, .world = 4, .n = base.n, .n_comp_end = base.n_comp_end, .block_rows = base.block_rows, .kk = base.kk },
            .{ .enabled = true, .keyed = false, .n = base.n, .n_comp_end = base.n_comp_end, .block_rows = base.block_rows, .kk = base.kk },
            .{ .enabled = true, .n = base.n, .n_comp_end = base.n_comp_end - 1, .block_rows = base.block_rows, .kk = base.kk },
            .{ .enabled = true, .n = base.n, .n_comp_end = base.n_comp_end, .block_rows = base.block_rows, .kk = 0 },
            .{ .enabled = true, .n = 100, .n_comp_end = base.n_comp_end, .block_rows = 100, .kk = 512 },
            .{ .enabled = true, .n = 0, .n_comp_end = base.n_comp_end, .block_rows = 0, .kk = 512 },
        };
        for (off) |r| {
            const d = splitOf(r);
            try std.testing.expect(!d.split);
            try std.testing.expectEqual(@as(usize, 0), d.rows[0].start);
            try std.testing.expectEqual(r.n, d.rows[0].end);
            try std.testing.expect(d.rows[1].empty());
        }
    }
    {
        // the gather's fit: 2 * big * kk int64 elements at most in ch.keys; one element less loses the split
        const big = 1025; // 2,048 rows at rb 33: 1,023 and 1,025
        const need = 2 * big * 512;
        try std.testing.expect(splitOf(.{ .enabled = true, .n = 2048, .n_comp_end = 500_000, .block_rows = 33, .kk = 512, .capacity = need }).split);
        try std.testing.expect(!splitOf(.{ .enabled = true, .n = 2048, .n_comp_end = 500_000, .block_rows = 33, .kk = 512, .capacity = need - 1 }).split);
        try std.testing.expect(need <= key_elems);
    }
    {
        // the 300-row case: rb 16, 19 blocks, the boundary at 144 (not 160) because it evens the parts most
        const d = splitOf(.{ .enabled = true, .n = 300, .n_comp_end = 65536, .block_rows = 16, .kk = 512 });
        try std.testing.expect(d.split);
        try std.testing.expectEqual(@as(usize, 144), d.rows[0].end);
        try std.testing.expectEqual(@as(usize, 156), d.rows[1].len());
    }
}

test "the plan is deterministic and the decisions repeat bit for bit" {
    const a = std.testing.allocator;
    const one = try planChunksWith(a, 1_000_000, .{});
    defer a.free(one);
    const two = try planChunksWith(a, 1_000_000, .{});
    defer a.free(two);
    try std.testing.expectEqual(one.len, two.len);
    for (one, two) |x, y| try std.testing.expectEqualDeep(x, y);
    // and no allocation-shaped state can change a decision: the same request, twice
    const r: Request = .{ .enabled = true, .n = 2048, .n_comp_end = 65536, .block_rows = 256, .kk = 512 };
    try std.testing.expectEqualDeep(splitOf(r), splitOf(r));
    try std.testing.expectEqualDeep(partitionRows(2048, 256), partitionRows(2048, 256));
}
