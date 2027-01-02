//! kit_card KIT PLAIN OUT ARCH: the card's objects matter with the card on only; PLAIN, without it, has the old form.
const std = @import("std");
const gpu = @import("gpu");
const Dir = std.Io.Dir;

var loads: usize = 0;
var functions: usize = 0;

fn load(m: *gpu.abi.Module, _: ?*const anyopaque) callconv(.c) gpu.abi.Result {
    loads += 1;
    m.* = @ptrFromInt(0x1000 * loads);
    return 0;
}
fn unload(_: gpu.abi.Module) callconv(.c) gpu.abi.Result {
    return 0;
}
fn function(f: *gpu.abi.Function, _: gpu.abi.Module, _: [*:0]const u8) callconv(.c) gpu.abi.Result {
    functions += 1;
    f.* = @ptrFromInt(0x100000 + 0x10 * functions);
    return 0;
}

/// The manifest's fields before the card's: std.json refuses any other, as that loader does.
const Old = struct {
    schema: []const u8,
    kit: []const u8,
    abi_version: u32,
    arch: []const u8,
    wave: u32,
    inputs: std.json.Value,
    toolchain: std.json.Value,
    objects: std.json.Value,
    kernels: std.json.Value,
    required: struct { always: []const []const u8 = &.{}, drafts: []const []const u8 = &.{}, engram: []const []const u8 = &.{}, profile: []const []const u8 = &.{}, graphs: []const []const u8 = &.{} } = .{},
};

const Want = union(enum) { modules: usize, err: anyerror };

pub fn main(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 5) return error.Usage;
    var driver: gpu.Driver = undefined;
    driver.api.hipModuleLoadData = load;
    driver.api.hipModuleUnload = unload;
    driver.api.hipModuleGetFunction = function;

    const text = try Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ args[1], "manifest.json" }), a, .limited(64 << 20));
    const m = try gpu.manifest.Manifest.parse(a, text);
    const all = m.objects.len;
    var bad: usize = 0;
    for ([_][]const u8{ "whole", "missing", "damaged", "cut" }) |state| {
        const dir = try std.fs.path.join(a, &.{ args[3], state });
        try Dir.cwd().createDirPath(io, try std.fs.path.join(a, &.{ dir, "objects" }));
        try Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ dir, "manifest.json" }), .data = text });
        var cards: usize = 0;
        for (m.objects) |o| {
            var bytes = try Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ args[1], o.file }), a, .limited(1 << 30));
            if (std.mem.startsWith(u8, o.origin, "card")) {
                cards += 1;
                if (std.mem.eql(u8, state, "missing")) continue;
                if (std.mem.eql(u8, state, "damaged")) bytes[bytes.len / 2] ^= 1;
                if (std.mem.eql(u8, state, "cut")) bytes = bytes[0 .. bytes.len / 2];
            }
            try Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ dir, o.file }), .data = bytes });
        }
        if (cards != 2) return error.NoCardObject;
        const on: Want = if (std.mem.eql(u8, state, "whole")) .{ .modules = all } else if (std.mem.eql(u8, state, "missing")) .{ .err = error.FileNotFound } else .{ .err = error.HashMismatch };
        for ([_]Want{ .{ .modules = all - 2 }, on }, [_]bool{ false, true }) |want, card| {
            loads = 0;
            const got: anyerror!usize = if (gpu.Kit.open(init.gpa, io, &driver, dir, args[4], .{ .card = card })) |k| n: {
                defer k.deinit();
                for (k.entries) |e| if (!card and std.mem.startsWith(u8, e.k.id, "card.")) return error.CardEntry;
                for ([_][]const u8{ "card.take", "card.fill_take" }) |id| if ((k.find(id, &.{}) != null) != card) return error.CardKernel;
                break :n loads;
            } else |e| e;
            const same = switch (want) {
                .modules => |n| (got catch 0) == n,
                .err => |e| if (got) |_| false else |x| x == e,
            };
            std.debug.print("{s}: the card's objects {s}, card {s}: {any}\n", .{ if (same) "PASS" else "FAIL", state, if (card) "on" else "off", got });
            if (!same) bad += 1;
        }
    }
    const plain = try Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ args[2], "manifest.json" }), a, .limited(64 << 20));
    for ([_][]const u8{ plain, text }, [_]bool{ true, false }) |x, want| {
        const got = if (std.json.parseFromSliceLeaky(Old, a, x, .{})) |_| true else |e| if (e == error.UnknownField) false else return e;
        std.debug.print("{s}: a loader from before the card {s} the kit {s} it\n", .{ if (got == want) "PASS" else "FAIL", if (got) "reads" else "refuses", if (want) "without" else "with" });
        if (got != want) bad += 1;
    }
    for ([_]Want{ .{ .modules = all - 2 }, .{ .err = error.MissingKernel } }, [_]bool{ false, true }) |want, card| {
        loads = 0;
        const got: anyerror!usize = if (gpu.Kit.open(init.gpa, io, &driver, args[2], args[4], .{ .card = card })) |k| n: {
            k.deinit();
            break :n loads;
        } else |e| e;
        const same = if (got) |n| want == .modules and n == want.modules else |e| want == .err and e == want.err;
        std.debug.print("{s}: the kit without the card's objects, card {s}: {any}\n", .{ if (same) "PASS" else "FAIL", if (card) "on" else "off", got });
        if (!same) bad += 1;
    }
    return if (bad == 0) 0 else 1;
}
