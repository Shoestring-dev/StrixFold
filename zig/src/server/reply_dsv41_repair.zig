//! TF_DSV41_REPAIR_CALLS: V4.1 parameter tags written wrong (after TensorFold #13277 by lxman, #12571 by volfco).
const std = @import("std");
const json = @import("json.zig");
const reply = @import("reply_dsv41.zig");
const tool_params = @import("tool_params.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;

/// How a value is written: a string as it stands, JSON as it stands, or unsaid (`argument` decides).
pub const Kind = enum { string, json, unsaid };
/// `wait`: the tag can still become one of them.
pub const Flag = union(enum) { ok: struct { kind: Kind, len: usize }, wait, no };

const attr = " string=\"";
const max_attrs = 4;
const max_len = 128;

/// Reads `text`, which starts at the quote closing the parameter's `name`, up to the tag's ">".
pub fn flag(text: []const u8, name: []const u8) Flag {
    if (text.len == 0) return .wait;
    if (text[0] != '"') return .no;
    if (text.len > 1 and text[1] == '>') return .{ .ok = .{ .kind = .unsaid, .len = 2 } };
    var at: usize = 1;
    var first: []const u8 = "";
    var all_true = true;
    var all_false = true;
    for (0..max_attrs) |n| {
        const rest = text[at..];
        if (!std.mem.startsWith(u8, rest, attr)) return if (std.mem.startsWith(u8, attr, rest)) .wait else .no;
        const from = at + attr.len;
        at = from;
        while (at < text.len and text[at] != '"') : (at += 1) switch (text[at]) {
            '<', '>', '\r', '\n' => return .no,
            else => if (at >= max_len) return .no,
        };
        if (at >= text.len) return .wait;
        const v = text[from..at];
        if (v.len == 0) return .no;
        if (n == 0) first = v;
        all_true = all_true and std.mem.eql(u8, v, "true");
        all_false = all_false and std.mem.eql(u8, v, "false");
        at += 1;
        if (at >= text.len) return .wait;
        if (text[at] != '>') continue;
        const kind: Kind = if (all_true) .string else if (all_false) .json else .unsaid;
        // one value that is neither true nor false says nothing unless it echoes the name
        if (kind == .unsaid and n == 0 and !std.mem.eql(u8, first, name)) return .no;
        return .{ .ok = .{ .kind = kind, .len = at + 1 } };
    }
    return .no;
}

/// The parameter in `s`, its tag's text up to the closer's "/"; null where the encoder's reading stands.
pub fn param(a: Allocator, tools: []const Value, call: []const u8, s: []const u8) Allocator.Error!?reply.Param {
    if (!std.mem.startsWith(u8, s, reply.key_open)) return null;
    const r = s[reply.key_open.len..];
    const q = std.mem.indexOfScalar(u8, r, '"') orelse return null;
    const f = switch (flag(r[q..], r[0..q])) {
        .ok => |f| f,
        else => return null,
    };
    const v = reply.valueOf(r[q + f.len ..]) orelse return null;
    const unsaid = f.kind == .unsaid;
    return .{
        .name = r[0..q],
        .string = f.kind == .string,
        .value = if (unsaid) try argument(a, tools, call, r[0..q], v) else v,
        .mended = unsaid or f.len > reply.json_flag.len,
    };
}

/// An unsaid value as JSON: of the type `call`'s schema gives `key`, text where that is a string or `value` no JSON.
pub fn argument(
    a: Allocator,
    tools: []const Value,
    call: []const u8,
    key: []const u8,
    value: []const u8,
) Allocator.Error![]const u8 {
    const schemas = try tool_params.schemas(a, tools);
    const schema = try tool_params.schemaOf(&schemas, call, key, a);
    const v: Value = switch (try json.parseText(a, value)) {
        .ok => |v| if (tool_params.finite(v) and allows(schema, v)) v else .{ .string = value },
        .err => .{ .string = value },
    };
    return json.stringify(a, v, .{ .ascii = false });
}

/// Whether `schema` lets `v` be more than text: a string's text is the value as written, never JSON to read.
fn allows(schema: Value, v: Value) bool {
    if (schema.get("type")) |t| return switch (t) {
        .string => |name| typed(name, v),
        .array => |names| for (names) |n| {
            if (n == .string and typed(n.string, v)) break true;
        } else false,
        else => true,
    };
    for ([_][]const u8{ "anyOf", "oneOf" }) |k| if (schema.get(k)) |any| if (any == .array) return for (any.array) |s| {
        if (allows(s, v)) break true;
    } else false;
    return true; // no type given
}

fn typed(name: []const u8, v: Value) bool {
    const Type = enum { array, object, boolean, integer, number, null };
    return switch (std.meta.stringToEnum(Type, name) orelse return false) {
        .array => v == .array,
        .object => v == .object,
        .boolean => v == .bool,
        .integer => v == .int,
        .number => v == .int or v == .float,
        .null => v == .null,
    };
}
