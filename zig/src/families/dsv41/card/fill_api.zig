//! Prompt chunks with the card: the types and calls its parts build against. fill_slab.zig has the memory they share.

// Card: fill_card.zig, over the rounds' card. Link: link.zig, over the rounds' connection. igpu: fill_igpu.zig.

// state: fill_state.zig. What Model holds and calls: fill.zig's Join.

// THREADS: as in api.zig, one host thread a rank makes every call. The card's launch thread queues beside it.

// ORDER of a chunk, both ranks (Join.run):

// 1. what can be refused is refused, the same on both: fill_slab.describe, a failed slab (fill_slab.carry)

// 2. state.lend, then Fill.publish: from here on an error ends the pair

// 3. Link.begin; rank 0: Card.begin

// 4. the host's rows, a flag a part, as they are read: rank 0 emb and eg0, rank 1 eg1. They may come after 5 began

// 5. the iGPU's stream, layers 0 to 19, each part: take, router and experts, give. Then layer 20's takes, then back

// 6. Link.finish, Card.finish, Card.check, the stream past its last take, give or back

// 7. state.mirror; then, with back_count > 0, layers 20 to 39 as after prompt.replayCut

// ERRORS: before publish (error.BadChunk) nothing has changed. No chunk falls back to HIP half way.

const std = @import("std");
const gpu = @import("gpu");
const coll = @import("../coll.zig");
const prompt = @import("../prompt.zig");
const api = @import("api.zig");
pub const slab = @import("fill_slab.zig");
pub const Chunk = slab.Chunk;
pub const Fill = slab.Fill;

/// The card's side of prompt chunks, rank 0 only.

/// Each call makes the card's context current itself and leaves none behind.

/// Only while no decode round is in flight, and no round while a chunk is.
pub const Card = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        /// After publish and Link.begin: hands the whole chunk to the card's launch thread and returns at once.

        /// The rows of emb, eg0 and eg1 may still be on their way: the card's kernels poll their flags. c is copied.

        /// Nothing may be loaded or allocated here.

        /// A launch refused later is a fault of the host's line in the FILL slab, and check's error.
        begin: *const fn (ptr: *anyopaque, c: *const Chunk) anyerror!void,
        /// Blocks until everything is queued and the card's streams are idle. Bounded: every kernel's wait is.
        finish: *const fn (ptr: *anyopaque) anyerror!void,
        /// After finish: a driver error, a refused launch or a kernel's err word since the last check, each on a line.
        check: *const fn (ptr: *anyopaque) coll.Error!void,
        /// Slot `slot`'s rings 0 to 19 and raw stores between the card and the DECODE slab's staging buffer. Blocks.

        /// Blocks. Rings 20 to 39 on the card stay as they are.
        image: *const fn (ptr: *anyopaque, dir: api.Card.Dir, slot: usize, buf: usize) anyerror!void,
        /// The rows fill_slab.encoderPoolSpans(base, from, to) lists (pools 2, 8, 14), the same way. Blocks.
        pool: *const fn (ptr: *anyopaque, dir: api.Card.Dir, base: usize, from: usize, to: usize, buf: usize) anyerror!void,
        /// Frees its scratch, its modules and the fill slab's CUDA registration. Before api.Card.close.
        close: *const fn (ptr: *anyopaque) void,
    };

    pub fn begin(c: Card, x: *const Chunk) !void {
        return c.vtable.begin(c.ptr, x);
    }
    pub fn finish(c: Card) !void {
        return c.vtable.finish(c.ptr);
    }
    pub fn check(c: Card) coll.Error!void {
        return c.vtable.check(c.ptr);
    }
    pub fn image(c: Card, dir: api.Card.Dir, slot: usize, buf: usize) !void {
        return c.vtable.image(c.ptr, dir, slot, buf);
    }
    pub fn pool(c: Card, dir: api.Card.Dir, base: usize, from: usize, to: usize, buf: usize) !void {
        return c.vtable.pool(c.ptr, dir, base, from, to, buf);
    }
    pub fn close(c: Card) void {
        c.vtable.close(c.ptr);
    }
};

/// fill_card.zig's `open`, given to the model by the server's root beside api.OpenCard.

/// `card` is the open decode card. `mem` is initialised and registered with HIP; open registers it with CUDA.

/// Refuses with one line when the card lacks the memory or the build the kernels. Runs a small chunk as a check.

/// No round is in flight; the slab is as init left it afterwards.
pub const OpenCard = *const fn (gpa: std.mem.Allocator, io: std.Io, card: api.Card, mem: Fill) anyerror!Card;

/// The ranks' second connection for a chunk, on both ranks.

/// Between its finish and the next begin of either kind the connection is api.Link's as before (rounds, push and pull).
pub const Link = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        /// After Fill.publish: the threads run the chunk.

        /// Senders take fill_slab.toRank1 (rank 1: toRank0), each message after its flag; receivers raise the flags.

        /// Faults: the FILL slab's link line.
        begin: *const fn (ptr: *anyopaque, c: *const Chunk) anyerror!void,
        /// Blocks until both lists are done, or a fault. After it no thread touches the slab or the sockets.
        finish: *const fn (ptr: *anyopaque) coll.Error!void,
    };

    pub fn begin(l: Link, c: *const Chunk) !void {
        return l.vtable.begin(l.ptr, c);
    }
    pub fn finish(l: Link) coll.Error!void {
        return l.vtable.finish(l.ptr);
    }
};

/// link.zig's opener: `link` is the open connection.

/// Nothing to close: api.Link.close ends the threads, with either's work in flight.
pub const OpenLink = *const fn (link: api.Link, mem: Fill) anyerror!Link;

/// What the card holds of a slot's encoder rows below a chunk's start.
pub const Lent = struct {
    /// The card's state of layers 0 to 19 is current for the extent at `base` up to position `upto` (0: nothing).

    /// HIP's are too, by mirror: HIP is always the one that counts between chunks.
    base: usize = 0,
    upto: usize = 0,
};

/// One rank's part of the card's prompt chunks.
pub const Side = struct {
    /// The decode rounds' part: rank, allocator, the decode slab (its staging buffers), api.Link for push and pull.
    base: *api.Side,
    mem: Fill,
    hip: u64, // mem's address for HIP kernels
    kernels: igpu.Kernels,
    link: Link,
    card: ?Card, // rank 0
    epoch: u32 = 0, // the last chunk published (not the rounds' epoch)
    lent: [api.max_streams]Lent = @splat(.{}), // both ranks alike
};

/// The iGPU's side of a chunk (fill_igpu.zig).

/// Every kernel reads the epoch and head.wait_ns from the slab and touches no data once a fault is set.

/// fill_igpu.zig also has `load`, as igpu.zig has (not here: a CUDA build has no gpu.Kit).
pub const igpu = struct {
    pub const Kernels = struct {
        /// (slab, part, layer, first, x): waits xf(part, layer), copies the part's rows; grid: its rows
        take: gpu.Function,
        /// (slab, part, layer, first, off, flag, own): own fp32 to the partials at `off`, then own0's or own1's flag
        give: gpu.Function,
        /// (slab, h, pre): waits back, copies the streams' rows and pre; grid: back_count
        back: gpu.Function,
    };

    /// Part `part`'s x of layer `layer` (0 to 20) to x, bf16 [n, 5120]: the part's own rows from 0 on.

    /// Queued on s; does not block.
    pub fn take(k: *const Kernels, s: gpu.Stream, hip: u64, c: *const Chunk, part: usize, layer: usize, x: u64) anyerror!void {
        _ = .{ k, s, hip, c, part, layer, x };
        return error.NotBuilt;
    }

    /// This rank's partial of (part, layer), fp32 [n, 5120], for the card: own0 on rank 0, own1 on rank 1.
    pub fn give(k: *const Kernels, s: gpu.Stream, hip: u64, c: *const Chunk, rank: u32, part: usize, layer: usize, own: u64) anyerror!void {
        _ = .{ k, s, hip, c, rank, part, layer, own };
        return error.NotBuilt;
    }

    /// The rows from back_first on: h bf16 [back_count, 4, 5120], pre fp32 [back_count, 4]. Not with back_count 0.
    pub fn back(k: *const Kernels, s: gpu.Stream, hip: u64, c: *const Chunk, h: u64, pre: u64) anyerror!void {
        _ = .{ k, s, hip, c, h, pre };
        return error.NotBuilt;
    }
};

/// The encoder's half of a stream's state around a chunk.

/// Both ranks call each at the same place; rank 0 moves, rank 1 only keeps Side.lent (lend) or pulls (mirror).

/// Bytes pass through the decode slab's two staging buffers. e.s is synchronized by the callee where it must be.

/// A failure ends the pair.
pub const state = struct {
    /// Model.fillBegin: HIP's state of the slot is about to be written by something else.
    pub fn forget(s: *Side, slot: usize) void {
        s.lent[slot] = .{};
    }

    /// Before a chunk at `upto`: HIP to card, the encoder's image and pool rows [what the card has, upto).

    /// Nothing when the card is current.

    /// After a chunk on HIP (a short one) the card lacks that chunk's rows, and gets them here.
    pub fn lend(s: *Side, e: *const prompt.Engine, cs: *const prompt.Caches, rings: []const u64, slot: usize, base: usize, upto: usize) anyerror!void {
        _ = .{ s, e, cs, rings, slot, base, upto };
        return error.NotBuilt;
    }

    /// After a chunk of positions [from, to): card to HIP on both ranks, the encoder's image and those pool rows.

    /// Must leave pool 20 and rings 20 to 39 of HIP alone: they hold this chunk's rows already.
    pub fn mirror(s: *Side, e: *const prompt.Engine, cs: *const prompt.Caches, rings: []const u64, slot: usize, base: usize, from: usize, to: usize) anyerror!void {
        _ = .{ s, e, cs, rings, slot, base, from, to };
        return error.NotBuilt;
    }
};

test "the fill slab's shapes are the engine's" {
    const c = @import("../config.zig");
    const model = @import("../model.zig");
    var why: c.Why = .{};
    const k = try c.parse(std.testing.allocator, c.test_config, &why);
    try std.testing.expect(k.layers == 2 * slab.layers and k.hc == slab.hc and k.window == slab.back_rows and slab.max_rows == model.chunk_rows);
    // Engram's rows are the projection's input; a rank has half the columns
    try std.testing.expectEqual(2 * slab.eg_k, (k.engram_ngram - 1) * k.engram_heads * k.engram_head_dim);
    // no drafter tap in the card's layers: nothing of theirs has to come back
    for (k.dspark_taps.slice()) |l| try std.testing.expect(l >= slab.layers);
    for (slab.engram_at, k.engram_layers.slice()) |a, b| try std.testing.expectEqual(@as(usize, b), a);
}

test "stubs answer NotBuilt, and take their real files' types" {
    comptime api.same(igpu, igpu);
    comptime api.same(state, state);
    var s: Side = undefined;
    s.lent[3] = .{ .base = 4, .upto = 9 };
    state.forget(&s, 3);
    try std.testing.expectEqual(Lent{}, s.lent[3]);
    const c = try slab.describe(0, 0, 0, 2048, 1 << 20);
    try std.testing.expectError(error.NotBuilt, igpu.back(undefined, undefined, 0, &c, 0, 0));
}
