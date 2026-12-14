//! Recurrent-depth loop adapter (`sushi-dsv41-loop-v1`: R5-A@300 / R4-B'@200) and LoopCD-Hidden
//! (arXiv:2610.02185) state, after the reference fork's `0069`/`0070`/`0073` patches.
//!
//! This file is a skeleton: the config surface, the state's shape, and the pass-selection rules the port map
//! (docs/LOOP-PORT.md) fixes. Loading `loop.json` and the two safetensors adapters, allocating per-pass window rings,
//! and every GPU op are still to land; `State.open` refuses instead of returning a half-loaded state.
//!
//! Environment (must match across ranks; off by default, stock execution unchanged):
//!   TF_DS_LOOP           total core passes: unset/0/1 = stock, 2 or 3 = the core runs that many times (max 4).
//!   TF_DS_LOOP_DIR       directory holding loop.json, entry.safetensors, core/adapter.safetensors,
//!                        coda/adapter.safetensors (see `adapter_files`).
//!   TF_DS_LOOP_CD_OMEGA  LoopCD-Hidden strength omega (f32, default 0: no contrast step).
//!
//! The reference's TF_DS_LOOP_CD_REF, TF_DS_LOOP_ZERO and TF_DS_LOOP_REPLAY are not part of this surface yet.
const std = @import("std");

/// The most core passes the reference supports (passes 0 .. max_depth - 1).
pub const max_depth: usize = 4;
/// The epsilon LoopCD-Hidden's and WorkspaceEntry's RMS reductions use (math_ops.py).
pub const entry_eps: f32 = 1e-6;
/// WorkspaceEntry / LoRA rows one tile (decode runs untiled: max_rows is 48).
pub const tile_rows: usize = 128;

/// The four files a `TF_DS_LOOP_DIR` holds, relative to it.
pub const adapter_files = struct {
    pub const meta = "loop.json";
    pub const entry = "entry.safetensors";
    pub const core = "core/adapter.safetensors";
    pub const coda = "coda/adapter.safetensors";
};

/// LoopCD-Hidden's reference pass: the pass before the last ("prev", s_{T-2}) or the first ("first", s_0).
pub const CdRef = enum { prev, first };

/// What TF_DS_LOOP accepts: 0/1 (or unset) are stock, 2 .. max_depth loop, anything else is refused.
pub fn depthFrom(value: ?[]const u8) error{BadDepth}!usize {
    const text = value orelse return 0;
    if (text.len == 0) return 0;
    const n = std.fmt.parseInt(usize, text, 10) catch return error.BadDepth;
    if (n <= 1) return 0;
    if (n > max_depth) return error.BadDepth;
    return n;
}

/// LoopCD-Hidden's omega: unset or unparseable is 0 (off); a non-finite value is refused as 0.
pub fn omegaFrom(value: ?[]const u8) f32 {
    const text = value orelse return 0;
    const w = std.fmt.parseFloat(f32, text) catch return 0;
    return if (std.math.isFinite(w)) w else 0;
}

/// TF_DS_LOOP, TF_DS_LOOP_DIR and TF_DS_LOOP_CD_OMEGA as the process has them.
pub const Config = struct {
    depth: usize = 0,
    dir: ?[]const u8 = null,
    omega: f32 = 0.0,

    /// T >= 2: the core layers run more than once (stock is a single pass).
    pub fn enabled(cfg: Config) bool {
        return cfg.depth >= 2;
    }

    pub fn fromEnv() Config {
        var cfg: Config = .{};
        if (std.c.getenv("TF_DS_LOOP")) |v| {
            const s = std.mem.span(v);
            cfg.depth = depthFrom(s) catch blk: {
                std.log.err("dsv41-loop: TF_DS_LOOP={s} is not 0/1 (stock) or 2..{d}; stock", .{ s, max_depth });
                break :blk 0;
            };
        }
        if (std.c.getenv("TF_DS_LOOP_DIR")) |v| {
            const s = std.mem.span(v);
            if (s.len > 0) cfg.dir = s;
        }
        if (std.c.getenv("TF_DS_LOOP_CD_OMEGA")) |v| cfg.omega = omegaFrom(std.mem.span(v));
        return cfg;
    }
};

/// What `State.open` needs from the model: the checkpoint's shape and the pool/prompt layout, no pointers to it.
pub const Open = struct {
    layers: usize,
    hidden: usize,
    hc: usize,
    o_groups: usize,
    expert_width: usize,
    streams: usize,
    ring_bytes: usize, // (window + ring_extra) * head_dim * 2
    chunk_cap: usize, // the prompt chunk buffers' rows
    round_rows: usize, // a decode round's rows at most
    rank: u32 = 0,
    world: u32 = 2,
};

/// The loaded adapter: the checkpoint-independent shape `loop.json` declares, plus what the port must allocate.
/// `core_start`/`core_end` and the ranks come from loop.json; the per-pass rings and adapter buffers do not exist yet.
pub const State = struct {
    gpa: std.mem.Allocator,
    cfg: Config,
    core_start: usize,
    core_end: usize,
    trained_passes: usize, // the passes the adapter was trained for (2 .. max_depth)
    entry_rank: usize,
    lora_rank: usize,
    lora_scale: f32 = 2.0,
    streams: usize,
    ring_bytes: usize,
    chunk_cap: usize,
    round_rows: usize,
    adapter_bytes: usize = 0,

    /// Opens and shards the adapter for this rank; null when off (stock). The reference loads loop.json, the entry
    /// gates and both adapter safetensors, then allocates rings and scratch; this skeleton validates only.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, cfg: Config, o: Open) !?*State {
        // Unused until the loader lands; the arena, streams and chunk caps are the port's own allocations below.
        _ = gpa;
        _ = io;
        if (!cfg.enabled()) return null;
        if (cfg.depth > max_depth) return error.UnsupportedLoopDepth;
        const dir = cfg.dir orelse {
            std.log.err("dsv41-loop: TF_DS_LOOP={d} needs TF_DS_LOOP_DIR", .{cfg.depth});
            return error.MissingLoopDir;
        };
        if (o.world != 2) return error.UnsupportedWorld; // the reference ports TP2 only
        if (o.hidden == 0 or o.hc == 0 or o.streams == 0 or o.ring_bytes == 0 or o.chunk_cap == 0) return error.BadLoopShape;
        std.log.info("dsv41-loop: TF_DS_LOOP={d} dir={s} omega={d:.3} rank {d}/{d}: adapter loading not implemented", .{ cfg.depth, dir, cfg.omega, o.rank, o.world });
        return error.NotImplemented;
    }

    pub fn deinit(st: *State) void {
        const gpa = st.gpa;
        st.* = undefined;
        gpa.destroy(st);
    }

    /// The passes a forward runs: the configured T (entryForPass clamps entries past the trained ones).
    pub fn passCount(st: *const State) usize {
        return st.cfg.depth;
    }

    /// Which entry gates a pass uses: entry[min(pass, trained_passes - 1)], as math_ops.py tiles them.
    pub fn entryForPass(st: *const State, pass: usize) usize {
        if (st.trained_passes == 0) return 0;
        return @min(pass, st.trained_passes - 1);
    }

    /// Whether a pass runs the core LoRA: every pass but the first; coda LoRA is on for the whole loop.
    pub fn coreLoraActive(st: *const State, pass: usize) bool {
        _ = st; // the reference's `control` adapter (LoRA on pass 0 too) is not ported
        return pass >= 1;
    }

    pub fn codaLoraActive(st: *const State) bool {
        return st.cfg.depth > 1;
    }

    pub fn isCoreLayer(st: *const State, layer: usize) bool {
        return layer >= st.core_start and layer < st.core_end;
    }

    /// The per-pass window-ring copies a loop needs (pass 0 uses the base rings): (T - 1) x core layers.
    pub fn ringCopies(st: *const State) usize {
        if (st.cfg.depth < 2) return 0;
        return (st.cfg.depth - 1) * (st.core_end - st.core_start);
    }

    /// A ring slot index when the pass rings share one buffer per layer: pass p's copy of stream `stream` sits at
    /// slot `p * streams + stream`, so wbase = slot * (window + ring_extra) and wslot = wbase + pos % (window +
    /// ring_extra) as round.zig's glue already computes them. Pass 0 is the stream's own base slot.
    pub fn ringSlot(st: *const State, pass: usize, stream: usize) usize {
        return pass * st.streams + stream;
    }
};

test "depthFrom: 0/1 stock, 2..4 loop, the rest refused" {
    try std.testing.expectEqual(@as(usize, 0), try depthFrom(null));
    try std.testing.expectEqual(@as(usize, 0), try depthFrom(""));
    try std.testing.expectEqual(@as(usize, 0), try depthFrom("0"));
    try std.testing.expectEqual(@as(usize, 0), try depthFrom("1"));
    try std.testing.expectEqual(@as(usize, 2), try depthFrom("2"));
    try std.testing.expectEqual(@as(usize, 3), try depthFrom("3"));
    try std.testing.expectEqual(@as(usize, 4), try depthFrom("4"));
    for ([_][]const u8{ "5", "16", "-2", "two", "2 " }) |v| try std.testing.expectError(error.BadDepth, depthFrom(v));
}

test "omegaFrom: unset, bad and non-finite are off" {
    try std.testing.expectEqual(@as(f32, 0), omegaFrom(null));
    try std.testing.expectEqual(@as(f32, 0), omegaFrom(""));
    try std.testing.expectEqual(@as(f32, 0), omegaFrom("nope"));
    try std.testing.expectEqual(@as(f32, 0), omegaFrom("nan"));
    try std.testing.expectEqual(@as(f32, 0), omegaFrom("inf"));
    try std.testing.expectEqual(@as(f32, 0.15), omegaFrom("0.15"));
}

test "pass selection clamps entries, LoRA and rings by pass" {
    const st = try std.testing.allocator.create(State);
    st.* = .{
        .gpa = std.testing.allocator,
        .cfg = .{ .depth = 3 },
        .core_start = 24,
        .core_end = 36,
        .trained_passes = 2,
        .entry_rank = 64,
        .lora_rank = 32,
        .streams = 4,
        .ring_bytes = 144 * 512 * 2,
        .chunk_cap = 2048,
        .round_rows = 48,
    };
    defer st.deinit();
    try std.testing.expectEqual(@as(usize, 3), st.passCount());
    try std.testing.expectEqual(@as(usize, 0), st.entryForPass(0));
    try std.testing.expectEqual(@as(usize, 1), st.entryForPass(1));
    try std.testing.expectEqual(@as(usize, 1), st.entryForPass(2));
    try std.testing.expect(!st.coreLoraActive(0));
    try std.testing.expect(st.coreLoraActive(1) and st.coreLoraActive(2));
    try std.testing.expect(st.codaLoraActive());
    try std.testing.expect(st.isCoreLayer(24) and st.isCoreLayer(35));
    try std.testing.expect(!st.isCoreLayer(23) and !st.isCoreLayer(36));
    try std.testing.expectEqual(@as(usize, 24), st.ringCopies());
    try std.testing.expectEqual(@as(usize, 1), st.ringSlot(0, 1));
    try std.testing.expectEqual(@as(usize, 9), st.ringSlot(2, 1));
}
