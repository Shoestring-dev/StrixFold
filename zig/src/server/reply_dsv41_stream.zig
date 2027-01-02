//! DeepSeek-V4.1 calls sent as they are written (TF_DSV41_STREAM_CALLS): reply_dsv41.parse's reading, piece by piece.
const std = @import("std");
const json = @import("json.zig");
const ids = @import("ids.zig");
const reply = @import("reply_dsv41.zig");
const reply_text = @import("reply_text.zig");
const repair = @import("reply_dsv41_repair.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;

/// How a value may end; the bare tag is an error, found only while none of it has been passed.
const value_ends = [_][]const u8{ "<" ++ reply.param_end, "<\n" ++ reply.param_end, reply.param_end };

/// Where the reading stands: before the block, between calls, in a name, a key or a value, past one, after the block.
const Stage = enum { thinking, content, block, name, param, key, value, gap, done, broken };

pub const Streamer = struct {
    a: Allocator,
    stage: Stage,
    at: usize = 0, // where the stage's text starts (a value's: its first byte not sent)
    seen: usize = 0, // text already searched for the stage's tags: never searched twice
    index: i64 = -1, // the open call's; -1 until a call's name went out
    whole: usize = 0, // calls sent to their last byte
    kind: repair.Kind = .json, // the open value's
    keys: std.ArrayList([]const u8) = .empty, // the open call's
    name: []const u8 = "", // the open call's, kept for a repair
    tools: ?[]const Value = null, // reply_dsv41.parseWith's

    pub fn init(a: Allocator, thinking: bool) Streamer {
        return .{ .a = a, .stage = if (thinking) .thinking else .content };
    }

    /// Whether a call's name went out: the client has it, so the block is no longer text.
    pub fn streamed(s: *const Streamer) bool {
        return s.index >= 0;
    }

    /// Whether every call that went out is whole.
    pub fn closed(s: *const Streamer) bool {
        return s.streamed() and s.whole == @as(usize, @intCast(s.index)) + 1;
    }

    /// The deltas the reply's `text` (all of it so far, whole characters) adds to `out`.
    pub fn feed(s: *Streamer, text: []const u8, out: *std.ArrayList(Value)) Allocator.Error!void {
        while (true) switch (s.stage) {
            .thinking => {
                const t = s.next(text, &.{ reply.think_end, reply.calls_start }) orelse return;
                s.stage = if (t.which == 0) .content else .block;
            },
            .content => {
                _ = s.next(text, &.{reply.calls_start}) orelse return;
                s.stage = .block;
            },
            .block => {
                const t = s.next(text, &.{ reply.invoke_start, reply.calls_end }) orelse return;
                s.stage = if (!std.mem.eql(u8, t.before, ">\n")) .broken else if (t.which == 0) .name else .done;
            },
            .name => {
                const t = s.next(text, &.{ reply.param_start, reply.invoke_end }) orelse return;
                const name = reply.toolName(t.before) orelse return s.fail();
                s.index += 1;
                s.keys.clearRetainingCapacity();
                if (s.tools != null) s.name = try s.a.dupe(u8, name);
                try out.append(s.a, try s.head(name));
                if (t.which == 0) s.stage = .param else try s.endCall(out);
            },
            .param => {
                const rest = text[s.at..];
                const n = @min(rest.len, reply.key_open.len);
                if (!std.mem.eql(u8, rest[0..n], reply.key_open[0..n])) return s.fail();
                if (n < reply.key_open.len) return;
                s.at += n;
                s.stage = .key;
            },
            .key => {
                const t = s.nextKey(text) orelse return;
                s.kind = t.kind orelse return s.fail();
                for (s.keys.items) |k| if (std.mem.eql(u8, k, t.before)) return s.fail(); // a duplicate parameter
                const key = try json.stringify(s.a, .{ .string = t.before }, .{ .ascii = false });
                try s.send(out, &.{ if (s.keys.items.len == 0) "{" else ", ", key, if (s.kind == .string) ": \"" else ": " });
                try s.keys.append(s.a, try s.a.dupe(u8, t.before));
                s.stage = .value;
            },
            .value => {
                const from = s.at;
                const t = s.next(text, &.{reply.param_end}) orelse {
                    if (s.kind == .unsaid) return; // text or JSON: known once it is whole
                    var held: usize = 0; // an end that could still begin the closer
                    for (value_ends) |tag| held = @max(held, reply_text.partialTag(text[from..], tag));
                    try s.value(out, text[from .. text.len - held]);
                    s.at = text.len - held;
                    return;
                };
                const v = reply.valueOf(t.before);
                if (s.kind != .unsaid) try s.value(out, v orelse t.before);
                const whole = v orelse return s.fail();
                if (s.kind == .unsaid) try s.send(out, &.{try repair.argument(s.a, s.tools.?, s.name, s.keys.getLast(), whole)});
                if (s.kind == .string) try s.send(out, &.{"\""});
                s.stage = .gap;
            },
            .gap => {
                const t = s.next(text, &.{ reply.param_start, reply.invoke_end }) orelse return;
                if (!std.mem.eql(u8, t.before, ">\n")) return s.fail();
                if (t.which == 0) s.stage = .param else try s.endCall(out);
            },
            .done, .broken => return,
        };
    }

    const Found = struct { before: []const u8, which: usize };

    /// The earliest of `tags` past `at`, which moves behind it; null (more text needed) while there is none.
    fn next(s: *Streamer, text: []const u8, tags: []const []const u8) ?Found {
        var longest: usize = 0;
        for (tags) |t| longest = @max(longest, t.len);
        const from = @max(s.at, s.seen -| (longest - 1));
        var best: ?usize = null;
        var which: usize = 0;
        for (tags, 0..) |t, i| if (std.mem.indexOfPos(u8, text, from, t)) |p| if (best == null or p < best.?) {
            best = p;
            which = i;
        };
        const p = best orelse {
            s.seen = text.len;
            return null;
        };
        defer s.at = p + tags[which].len;
        s.seen = 0;
        return .{ .before = text[s.at..p], .which = which };
    }

    const Key = struct { before: []const u8, kind: ?repair.Kind };

    /// The open parameter's name and how its value is written (null: unreadable); null while more text is needed.
    fn nextKey(s: *Streamer, text: []const u8) ?Key {
        if (s.tools != null) {
            const tag = text[s.at .. std.mem.indexOfPos(u8, text, s.at, reply.param_end) orelse text.len];
            if (std.mem.indexOfScalar(u8, tag, '"')) |q| switch (repair.flag(tag[q..], tag[0..q])) {
                .ok => |f| {
                    s.at += q + f.len;
                    s.seen = 0;
                    return .{ .before = tag[0..q], .kind = f.kind };
                },
                .wait => if (s.at + tag.len == text.len) return null,
                .no => {},
            };
        }
        const t = s.next(text, &.{ reply.string_flag, reply.json_flag, reply.param_end }) orelse return null;
        return .{ .before = t.before, .kind = ([_]?repair.Kind{ .string, .json, null })[t.which] };
    }

    /// The encoder cannot read this block: nothing more goes out.
    fn fail(s: *Streamer) void {
        s.stage = .broken;
    }

    fn endCall(s: *Streamer, out: *std.ArrayList(Value)) Allocator.Error!void {
        try s.send(out, &.{if (s.keys.items.len == 0) "{}" else "}"});
        s.whole += 1;
        s.stage = .block;
    }

    fn value(s: *Streamer, out: *std.ArrayList(Value), written: []const u8) Allocator.Error!void {
        if (written.len == 0) return;
        if (s.kind != .string) return s.send(out, &.{written});
        const quoted = try json.stringify(s.a, .{ .string = written }, .{ .ascii = false });
        return s.send(out, &.{quoted[1 .. quoted.len - 1]});
    }

    /// The call's first delta: its id and name, no arguments yet.
    fn head(s: *Streamer, name: []const u8) Allocator.Error!Value {
        const function = try json.newObject(s.a);
        try function.put(s.a, "name", .{ .string = try s.a.dupe(u8, name) });
        try function.put(s.a, "arguments", .{ .string = "" });
        const call = try json.newObject(s.a);
        try call.put(s.a, "index", try json.intValue(s.a, s.index));
        try call.put(s.a, "id", .{ .string = try ids.make(s.a, "call_", 24) });
        try call.put(s.a, "type", .{ .string = "function" });
        try call.put(s.a, "function", .{ .object = function });
        return wrap(s.a, call);
    }

    /// The open call's arguments, grown by `pieces`.
    fn send(s: *Streamer, out: *std.ArrayList(Value), pieces: []const []const u8) Allocator.Error!void {
        const function = try json.newObject(s.a);
        try function.put(s.a, "arguments", .{ .string = try std.mem.concat(s.a, u8, pieces) });
        const call = try json.newObject(s.a);
        try call.put(s.a, "index", try json.intValue(s.a, s.index));
        try call.put(s.a, "function", .{ .object = function });
        try out.append(s.a, try wrap(s.a, call));
    }
};

fn wrap(a: Allocator, call: *json.Object) Allocator.Error!Value {
    return @import("tool_parse.zig").wrapCalls(a, .{ .object = call });
}
