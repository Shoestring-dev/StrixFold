//! DeepSeek-V4.1 calls sent as they are written (TF_DSV41_STREAM_CALLS): reply_dsv41.parse's reading, piece by piece.
const std = @import("std");
const json = @import("json.zig");
const ids = @import("ids.zig");
const reply = @import("reply_dsv41.zig");
const reply_text = @import("reply_text.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;

const string_flag = "\" string=\"true\">";
const json_flag = "\" string=\"false\">";
const key_open = " name=\"";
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
    string: bool = false, // the open value is a string, else JSON as written
    keys: std.ArrayList([]const u8) = .empty, // the open call's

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
                try out.append(s.a, try s.head(name));
                if (t.which == 0) s.stage = .param else try s.endCall(out);
            },
            .param => {
                const rest = text[s.at..];
                const n = @min(rest.len, key_open.len);
                if (!std.mem.eql(u8, rest[0..n], key_open[0..n])) return s.fail();
                if (n < key_open.len) return;
                s.at += n;
                s.stage = .key;
            },
            .key => {
                const t = s.next(text, &.{ string_flag, json_flag, reply.param_end }) orelse return;
                if (t.which == 2) return s.fail();
                for (s.keys.items) |k| if (std.mem.eql(u8, k, t.before)) return s.fail(); // a duplicate parameter
                const key = try json.stringify(s.a, .{ .string = t.before }, .{ .ascii = false });
                try s.send(out, &.{ if (s.keys.items.len == 0) "{" else ", ", key, if (t.which == 0) ": \"" else ": " });
                try s.keys.append(s.a, try s.a.dupe(u8, t.before));
                s.string = t.which == 0;
                s.stage = .value;
            },
            .value => {
                const from = s.at;
                const t = s.next(text, &.{reply.param_end}) orelse {
                    var held: usize = 0; // an end that could still begin the closer
                    for (value_ends) |tag| held = @max(held, reply_text.partialTag(text[from..], tag));
                    try s.value(out, text[from .. text.len - held]);
                    s.at = text.len - held;
                    return;
                };
                const v = t.before;
                const cut: usize = if (std.mem.endsWith(u8, v, "<")) 1 else if (std.mem.endsWith(u8, v, "<\n")) 2 else 0;
                try s.value(out, v[0 .. v.len - cut]);
                if (cut == 0) return s.fail();
                if (s.string) try s.send(out, &.{"\""});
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
        if (!s.string) return s.send(out, &.{written});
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
