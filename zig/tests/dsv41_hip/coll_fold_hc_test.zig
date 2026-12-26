//! GPU bitwise test for coll.collect_hc_mix_part and coll.collect_hc_post (h_in != h_out) vs unfused Triton references.
const std = @import("std");
const gpu = @import("gpu");
const dsv41 = @import("dsv41");
const aot = gpu.aot;
const Tri = dsv41.tri.Tri;

const D: usize = 5120;
const WIDE: usize = 4 * D;
const NB: usize = 40;
const KB: usize = WIDE / NB;
const MAX_R: usize = 20;
const NSLOT: u32 = 4;
const SLOT_BYTES: u64 = MAX_R * D * 4;
const Shared = gpu.kernel_abi.tf_ds_coll_shared;

const CollectParams = extern struct { s: u64, rx: u64, peer: u64, bytes: u64, slot_bytes: u64, nslot: u32, deadline: u64 };
const CollectHcPostParams = extern struct { s: u64, rx: u64, own: u64, h_in: u64, h_out: u64, post: u64, comb: u64, rows: u32, d: u32, slot_bytes: u64, nslot: u32, rank: u32, deadline: u64 };
const CollectHcMixPartParams = extern struct { s: u64, rx: u64, own: u64, h_in: u64, h_out: u64, post: u64, comb: u64, fn_w: u64, part: u64, rows: u32, d: u32, slot_bytes: u64, nslot: u32, rank: u32, deadline: u64 };

const CollectK = gpu.Kernel("coll.collect", CollectParams);
const CollectHcPostK = gpu.Kernel("coll.collect_hc_post", CollectHcPostParams);
const CollectHcMixPartK = gpu.Kernel("coll.collect_hc_mix_part", CollectHcMixPartParams);

fn nextU64(s: *u64) u64 {
    var x = s.*;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    s.* = x;
    return x;
}

fn fillF32(dst: []f32, seed: *u64, scale: f32) void {
    for (dst) |*v| {
        const u: i32 = @intCast(@as(u32, @truncate(nextU64(seed) & 0xFFFF)) );
        v.* = (@as(f32, @floatFromInt(u)) / 32768.0 - 1.0) * scale;
    }
}

fn fillBf16(dst: []u16, seed: *u64, scale: f32) void {
    for (dst) |*v| {
        const u: i32 = @intCast(@as(u32, @truncate(nextU64(seed) & 0xFFFF)));
        const f: f32 = (@as(f32, @floatFromInt(u)) / 32768.0 - 1.0) * scale;
        const bits: u32 = @bitCast(f);
        v.* = @truncate(bits >> 16);
    }
}

fn hcRb(rows: usize) usize {
    const tbl = [_]usize{ 1, 2, 3, 2, 3, 2, 4, 4 };
    if (rows >= 1 and rows <= tbl.len) return tbl[rows - 1];
    return if (rows <= 12) 4 else 8;
}

fn collBlocks(bytes: usize) u32 {
    const n = (bytes + 16383) / 16384;
    return @intCast(@min(@max(n, 1), 64));
}

fn ci(name: []const u8, v: usize) aot.Const {
    return aot.ci(name, @intCast(v));
}

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(gpa);
    var kit_dir: ?[]const u8 = null;
    var receipt_path: ?[]const u8 = null;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--kit") and i + 1 < args.len) {
            i += 1;
            kit_dir = args[i];
        } else if (std.mem.eql(u8, args[i], "--receipt") and i + 1 < args.len) {
            i += 1;
            receipt_path = args[i];
        }
    }
    const dir = kit_dir orelse {
        std.debug.print("usage: tf-dsv41-coll-fold-hc-test --kit DIR\n", .{});
        return 2;
    };

    var d = gpu.Driver.open() catch |e| {
        std.debug.print("SKIP coll_fold_hc_test: no HIP driver ({s})\n", .{@errorName(e)});
        return 0;
    };
    defer d.close();
    if ((d.deviceCount() catch 0) == 0) {
        std.debug.print("SKIP coll_fold_hc_test: no HIP GPU\n", .{});
        return 0;
    }

    var ctx = try gpu.Context.init(&d, 0);
    defer ctx.deinit();
    const caps = try ctx.caps();
    var stream = try gpu.Stream.init(&d, true);
    defer stream.deinit();
    const kit = try gpu.Kit.open(gpa, io, &d, dir, caps.archName(), .{ .profile = true, .drafts = true });
    defer kit.deinit();
    var set = try aot.Set.fromKit(gpa, kit);
    defer set.deinit();

    const k_collect = try CollectK.bind(kit, &.{});
    const k_hc_post = try CollectHcPostK.bind(kit, &.{});
    const k_hc_mix = try CollectHcMixPartK.bind(kit, &.{});
    const deadline_ticks: u64 = @as(u64, caps.wall_clock_hz) * 10;

    const rx_off: u64 = 4096;
    var slab = try gpu.HostBuffer.allocFlags(&d, rx_off + @as(u64, NSLOT) * SLOT_BYTES, .{ .mapped = true, .coherent = true });
    defer slab.free();
    const shared: *Shared = @ptrCast(@alignCast(slab.bytes.ptr));
    const slab_dev = try slab.device();

    var b_own = try gpu.DeviceBuffer.alloc(&d, MAX_R * D * 4);
    defer b_own.free();
    var b_gathered = try gpu.DeviceBuffer.alloc(&d, 2 * MAX_R * D * 4);
    defer b_gathered.free();
    var b_h_in = try gpu.DeviceBuffer.alloc(&d, MAX_R * WIDE * 2);
    defer b_h_in.free();
    var b_h_ref = try gpu.DeviceBuffer.alloc(&d, MAX_R * WIDE * 2);
    defer b_h_ref.free();
    var b_h_got = try gpu.DeviceBuffer.alloc(&d, MAX_R * WIDE * 2);
    defer b_h_got.free();
    var b_post = try gpu.DeviceBuffer.alloc(&d, MAX_R * 4 * 4);
    defer b_post.free();
    var b_comb = try gpu.DeviceBuffer.alloc(&d, MAX_R * 16 * 4);
    defer b_comb.free();
    var b_fn = try gpu.DeviceBuffer.alloc(&d, 24 * WIDE * 4);
    defer b_fn.free();
    var b_part_ref = try gpu.DeviceBuffer.alloc(&d, MAX_R * NB * 32 * 4);
    defer b_part_ref.free();
    var b_part_got = try gpu.DeviceBuffer.alloc(&d, MAX_R * NB * 32 * 4);
    defer b_part_got.free();

    const h_own = try gpa.alloc(f32, MAX_R * D);
    const h_peer = try gpa.alloc(f32, MAX_R * D);
    const h_in = try gpa.alloc(u16, MAX_R * WIDE);
    const h_post = try gpa.alloc(f32, MAX_R * 4);
    const h_comb = try gpa.alloc(f32, MAX_R * 16);
    const h_fn = try gpa.alloc(f32, 24 * WIDE);
    const h_ref_bytes = try gpa.alloc(u8, MAX_R * WIDE * 2);
    const h_got_bytes = try gpa.alloc(u8, MAX_R * WIDE * 2);
    const p_ref_bytes = try gpa.alloc(u8, MAX_R * NB * 32 * 4);
    const p_got_bytes = try gpa.alloc(u8, MAX_R * NB * 32 * 4);

    var seed: u64 = 0x9e3779b97f4a7c15;
    fillF32(h_own, &seed, 1.5);
    fillF32(h_peer, &seed, 1.7);
    fillBf16(h_in, &seed, 1.25);
    fillF32(h_post, &seed, 1.0);
    fillF32(h_comb, &seed, 0.5);
    fillF32(h_fn, &seed, 0.25);

    try gpu.copyH2D(&d, b_own.ptr, std.mem.sliceAsBytes(h_own));
    try gpu.copyH2D(&d, b_h_in.ptr, std.mem.sliceAsBytes(h_in));
    try gpu.copyH2D(&d, b_post.ptr, std.mem.sliceAsBytes(h_post));
    try gpu.copyH2D(&d, b_comb.ptr, std.mem.sliceAsBytes(h_comb));
    try gpu.copyH2D(&d, b_fn.ptr, std.mem.sliceAsBytes(h_fn));

    const tri: Tri = .{ .set = &set, .stream = stream, .pdl = true };
    const row_cases = [_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20 };
    var seq: u64 = 0;

    // Test 1: coll.collect_hc_mix_part vs unfused coll.collect + Triton _hc_mix_part (POSTED=1, WORLD=2)
    for (row_cases) |rows| {
        const bytes = rows * D * 4;
        const h_bytes = rows * WIDE * 2;
        const p_bytes = rows * NB * 32 * 4;
        for ([_]u32{ 0, 1 }) |rank| {
            const peer_rank: u64 = 1 - rank;
            try gpu.copyH2D(&d, b_gathered.ptr + @as(u64, rank) * bytes, std.mem.sliceAsBytes(h_own[0 .. rows * D]));

            // Unfused reference: coll.collect + Triton _hc_mix_part
            seq += 1;
            const slot_ref: u32 = @intCast(seq % NSLOT);
            @memset(slab.bytes[0..@sizeOf(Shared)], 0);
            shared.seq = seq;
            shared.slot[slot_ref].done = seq;
            @memcpy(slab.bytes[rx_off + @as(u64, slot_ref) * SLOT_BYTES ..][0..bytes], std.mem.sliceAsBytes(h_peer[0 .. rows * D]));
            try gpu.fill8Async(&d, stream.handle, b_part_ref.ptr, 0, p_bytes);
            try gpu.fill8Async(&d, stream.handle, b_h_ref.ptr, 0, h_bytes);
            const c_cfg: gpu.Config = .{ .grid = .{ .x = collBlocks(bytes), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } };
            try k_collect.launch(stream, c_cfg, .{ .s = slab_dev, .rx = slab_dev + rx_off, .peer = b_gathered.ptr + peer_rank * bytes, .bytes = bytes, .slot_bytes = SLOT_BYTES, .nslot = NSLOT, .deadline = deadline_ticks });
            const rb = hcRb(rows);
            try tri.run("_hc_mix_part", .{ dsv41.tri.cdiv(rows, rb), NB, 3 }, &.{
                aot.ptr("X", "*bf16", b_h_in.ptr),   aot.ptr("XO", "*bf16", b_h_ref.ptr), aot.ptr("G", "*fp32", b_gathered.ptr),
                aot.int("RS", @intCast(rows * D)),   aot.ptr("POST", "*fp32", b_post.ptr), aot.ptr("COMB", "*fp32", b_comb.ptr),
                aot.ptr("FN", "*fp32", b_fn.ptr),    aot.ptr("PART", "*fp32", b_part_ref.ptr), aot.int("rows", @intCast(rows)),
            }, &.{ ci("WIDE", WIDE), ci("D", D), ci("NB", NB), ci("SUB", 128), ci("MB", 8), ci("RB", rb), tri.pdlConst(), ci("WORLD", 2), ci("POSTED", 1), ci("XPF", 1) });
            try stream.synchronize();
            if (shared.slot[slot_ref].consumed != seq) {
                std.debug.print("FAIL test1 ref slot not consumed (R={d} rank={d})\n", .{ rows, rank });
                return 1;
            }

            // Fused candidate: coll.collect_hc_mix_part
            seq += 1;
            const slot_got: u32 = @intCast(seq % NSLOT);
            @memset(slab.bytes[0..@sizeOf(Shared)], 0);
            shared.seq = seq;
            shared.slot[slot_got].done = seq;
            @memcpy(slab.bytes[rx_off + @as(u64, slot_got) * SLOT_BYTES ..][0..bytes], std.mem.sliceAsBytes(h_peer[0 .. rows * D]));
            try gpu.fill8Async(&d, stream.handle, b_part_got.ptr, 0, p_bytes);
            try gpu.fill8Async(&d, stream.handle, b_h_got.ptr, 0, h_bytes);
            const m_cfg: gpu.Config = .{ .grid = .{ .x = @intCast(((rows + 7) / 8) * NB), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } };
            try k_hc_mix.launch(stream, m_cfg, .{ .s = slab_dev, .rx = slab_dev + rx_off, .own = b_own.ptr, .h_in = b_h_in.ptr, .h_out = b_h_got.ptr, .post = b_post.ptr, .comb = b_comb.ptr, .fn_w = b_fn.ptr, .part = b_part_got.ptr, .rows = @intCast(rows), .d = D, .slot_bytes = SLOT_BYTES, .nslot = NSLOT, .rank = rank, .deadline = deadline_ticks });
            try stream.synchronize();
            if (shared.slot[slot_got].consumed != seq) {
                std.debug.print("FAIL test1 fused slot not consumed (R={d} rank={d})\n", .{ rows, rank });
                return 1;
            }

            try gpu.copyD2H(&d, h_ref_bytes[0..h_bytes], b_h_ref.ptr);
            try gpu.copyD2H(&d, h_got_bytes[0..h_bytes], b_h_got.ptr);
            try gpu.copyD2H(&d, p_ref_bytes[0..p_bytes], b_part_ref.ptr);
            try gpu.copyD2H(&d, p_got_bytes[0..p_bytes], b_part_got.ptr);
            if (!std.mem.eql(u8, h_ref_bytes[0..h_bytes], h_got_bytes[0..h_bytes])) {
                std.debug.print("FAIL test1 XO byte mismatch (R={d} rank={d})\n", .{ rows, rank });
                return 1;
            }
            if (!std.mem.eql(u8, p_ref_bytes[0..p_bytes], p_got_bytes[0..p_bytes])) {
                std.debug.print("FAIL test1 PART byte mismatch (R={d} rank={d})\n", .{ rows, rank });
                return 1;
            }
        }
    }
    std.debug.print("PASS test1 coll.collect_hc_mix_part vs coll.collect + _hc_mix_part: 34/34 cases (R=1..16,20, rank=0..1) XO & PART 0-byte diff\n", .{});

    // Test 2: coll.collect_hc_post vs unfused coll.collect + Triton _hc_post_only with h_in != h_out
    for (row_cases) |rows| {
        const bytes = rows * D * 4;
        const h_bytes = rows * WIDE * 2;
        for ([_]u32{ 0, 1 }) |rank| {
            const peer_rank: u64 = 1 - rank;
            try gpu.copyH2D(&d, b_gathered.ptr + @as(u64, rank) * bytes, std.mem.sliceAsBytes(h_own[0 .. rows * D]));

            // Unfused reference: coll.collect + Triton _hc_post_only (h_in != h_out)
            seq += 1;
            const slot_ref: u32 = @intCast(seq % NSLOT);
            @memset(slab.bytes[0..@sizeOf(Shared)], 0);
            shared.seq = seq;
            shared.slot[slot_ref].done = seq;
            @memcpy(slab.bytes[rx_off + @as(u64, slot_ref) * SLOT_BYTES ..][0..bytes], std.mem.sliceAsBytes(h_peer[0 .. rows * D]));
            try gpu.fill8Async(&d, stream.handle, b_h_ref.ptr, 0, h_bytes);
            const c_cfg: gpu.Config = .{ .grid = .{ .x = collBlocks(bytes), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } };
            try k_collect.launch(stream, c_cfg, .{ .s = slab_dev, .rx = slab_dev + rx_off, .peer = b_gathered.ptr + peer_rank * bytes, .bytes = bytes, .slot_bytes = SLOT_BYTES, .nslot = NSLOT, .deadline = deadline_ticks });
            try tri.run("_hc_post_only", .{ @intCast(rows), NB, 1 }, &.{
                aot.ptr("X", "*bf16", b_h_in.ptr), aot.ptr("XO", "*bf16", b_h_ref.ptr), aot.ptr("G", "*fp32", b_gathered.ptr),
                aot.int("RS", @intCast(rows * D)), aot.ptr("POST", "*fp32", b_post.ptr), aot.ptr("COMB", "*fp32", b_comb.ptr),
            }, &.{ ci("WIDE", WIDE), ci("D", D), ci("KB", KB), ci("WORLD", 2), tri.pdlConst() });
            try stream.synchronize();

            // Fused candidate: coll.collect_hc_post with h_in != h_out
            seq += 1;
            const slot_got: u32 = @intCast(seq % NSLOT);
            @memset(slab.bytes[0..@sizeOf(Shared)], 0);
            shared.seq = seq;
            shared.slot[slot_got].done = seq;
            @memcpy(slab.bytes[rx_off + @as(u64, slot_got) * SLOT_BYTES ..][0..bytes], std.mem.sliceAsBytes(h_peer[0 .. rows * D]));
            try gpu.fill8Async(&d, stream.handle, b_h_got.ptr, 0, h_bytes);
            try k_hc_post.launch(stream, c_cfg, .{ .s = slab_dev, .rx = slab_dev + rx_off, .own = b_own.ptr, .h_in = b_h_in.ptr, .h_out = b_h_got.ptr, .post = b_post.ptr, .comb = b_comb.ptr, .rows = @intCast(rows), .d = D, .slot_bytes = SLOT_BYTES, .nslot = NSLOT, .rank = rank, .deadline = deadline_ticks });
            try stream.synchronize();
            if (shared.slot[slot_got].consumed != seq) {
                std.debug.print("FAIL test2 fused slot not consumed (R={d} rank={d})\n", .{ rows, rank });
                return 1;
            }

            try gpu.copyD2H(&d, h_ref_bytes[0..h_bytes], b_h_ref.ptr);
            try gpu.copyD2H(&d, h_got_bytes[0..h_bytes], b_h_got.ptr);
            if (!std.mem.eql(u8, h_ref_bytes[0..h_bytes], h_got_bytes[0..h_bytes])) {
                std.debug.print("FAIL test2 h_out byte mismatch (R={d} rank={d})\n", .{ rows, rank });
                return 1;
            }
        }
    }
    std.debug.print("PASS test2 coll.collect_hc_post (h_in != h_out) vs coll.collect + _hc_post_only: 34/34 cases (R=1..16,20, rank=0..1) 0-byte diff\n", .{});
    if (receipt_path) |rp| {
        const body = "{\n  \"passed\": 68,\n  \"failed\": 0,\n  \"cases\": \"R=1..16,20 rank=0..1 (34 test1 + 34 test2, 0-byte diff)\"\n}\n";
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = rp, .data = body });
    }
    return 0;
}
