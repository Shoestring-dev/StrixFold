//! TF_DSV41_STREAM_CALLS: the deltas join to what reply_dsv41.parse reads, wherever the text was cut on its way.
const std = @import("std");
const assets = @import("dsv41_assets");
const server = @import("root.zig");
const json = server.json;
const openai = @import("openai.zig");
const reply = @import("reply_dsv41.zig");
const Streamer = @import("reply_dsv41_stream.zig").Streamer;
const Conn = @import("http_conn.zig").Conn;
const Rig = @import("dsv41_schema_prompt_test.zig").Rig;
const none_test = @import("tool_choice_none_test.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;

const D = "\u{ff5c}DSML\u{ff5c}";
const open = "\n\n<" ++ D ++ " calls>\n";
const close = "</" ++ D ++ " calls>";

fn invoke(comptime name: []const u8, comptime params: []const u8) []const u8 {
    return "<" ++ D ++ " invoke name=\"" ++ name ++ "\">\n" ++ (if (params.len == 0) "\n" else params) ++ "</" ++ D ++ " invoke>\n";
}

fn param(comptime key: []const u8, comptime string: []const u8, comptime value: []const u8) []const u8 {
    return "<" ++ D ++ " parameter name=\"" ++ key ++ "\" string=\"" ++ string ++ "\">" ++ value ++ "</" ++ D ++ " parameter>\n";
}

const write = invoke("write", param("path", "true", "a/b.zig") ++ param("text", "true", "if (a < b) {\n\t\"\u{e9}\u{1f600}\\\" </x>\n}<") ++ param("mode", "false", "[1e22, null, {\"k\": \"<\"}]"));
/// Blocks the encoder reads, with values that look like markup, quotes to escape and empty ones.
pub const whole = [_][]const u8{
    open ++ write ++ close,
    open ++ invoke("ping", "") ++ write ++ invoke("ns1::look", param("q", "true", "")) ++ close,
    "Checking.\n\n<b>" ++ open ++ invoke("f", param("a", "true", "</" ++ D ++ " invoke></" ++ D ++ " calls>\n\n<" ++ D ++ " calls>") ++ param("b", "false", "true")) ++ close,
};
/// Blocks it refuses: a repeated key, no flag, a value without its closer's "<", text between calls or after them.
const refused = [_][]const u8{
    open ++ invoke("f", param("a", "true", "1") ++ param("a", "true", "2")) ++ close,
    open ++ invoke("f", "<" ++ D ++ " parameter name=\"a\">1</" ++ D ++ " parameter>\n") ++ close,
    open ++ invoke("f", "<" ++ D ++ " parameter name=\"a\" string=\"true\">1/" ++ D ++ " parameter>\n") ++ close,
    open ++ invoke("f", "") ++ "and" ++ invoke("g", "") ++ close,
    open ++ write ++ close ++ " more",
    open ++ "<" ++ D ++ " invoke named=\"f\">\n" ++ close,
};

/// Each call sent, as "\nname:arguments", from the deltas of `text` in pieces of `step` characters.
pub fn sent(a: Allocator, s: *Streamer, text: []const u8, step: usize) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var deltas: std.ArrayList(Value) = .empty;
    var at: usize = 0;
    while (at < text.len) {
        for (0..step) |_| if (at < text.len) {
            at += try std.unicode.utf8ByteSequenceLength(text[at]);
        };
        // a fresh copy, scribbled over after: the decode buffer moves, so nothing may be kept from it
        const now = try a.dupe(u8, text[0..at]);
        try s.feed(now, &deltas);
        @memset(now, '#');
    }
    var index: i64 = -1;
    for (deltas.items) |d| {
        const call = d.get("tool_calls").?.array[0];
        const f = call.get("function").?;
        if (call.get("id") != null) {
            index += 1;
            try out.appendSlice(a, try std.fmt.allocPrint(a, "\n{s}:", .{f.get("name").?.string}));
        }
        try std.testing.expectEqual(index, call.get("index").?.int64().?);
        try out.appendSlice(a, f.get("arguments").?.string);
    }
    return out.items;
}

pub fn parsed(a: Allocator, calls: []const reply.Call) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for (calls) |c| try out.appendSlice(a, try std.fmt.allocPrint(a, "\n{s}:{s}", .{ c.name, c.arguments }));
    return out.items;
}

test "in pieces of any size, a block's deltas join to the calls the whole reply reads" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (whole) |block| for ([_]bool{ false, true }) |thinking| {
        const text = if (thinking) try std.mem.concat(a, u8, &.{ "Hm </think", ">x</think>", block }) else block;
        const p = try reply.parse(a, text, thinking);
        try std.testing.expect(p.calls.len > 0);
        for (1..60) |step| {
            var s: Streamer = .init(a, thinking);
            try std.testing.expectEqualStrings(try parsed(a, p.calls), try sent(a, &s, text, step));
            try std.testing.expect(s.closed());
        }
    };
}

test "a reply cut anywhere has sent a prefix of its calls, and never the closer of a value" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (whole) |block| {
        const all = try parsed(a, (try reply.parse(a, block, false)).calls);
        var at: usize = 0;
        while (at < block.len) : (at += try std.unicode.utf8ByteSequenceLength(block[at])) {
            var s: Streamer = .init(a, false);
            const got = try sent(a, &s, block[0..at], 7);
            try std.testing.expect(std.mem.startsWith(u8, all, got));
            try std.testing.expectEqual(got.len > 0, s.streamed());
        }
    }
}

test "a refused block sends nothing past the fault, the same in pieces of any size" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const before = [_][]const u8{ "\nf:{\"a\": \"1\"", "\nf:", "\nf:{\"a\": \"1", "\nf:{}", try parsed(a, (try reply.parse(a, whole[0], false)).calls), "" };
    const closed = [_]bool{ false, false, false, true, true, false };
    for (refused, before, closed) |block, want, is_closed| {
        try std.testing.expectEqual(@as(usize, 0), (try reply.parse(a, block, false)).calls.len);
        for (1..60) |step| {
            var s: Streamer = .init(a, false);
            try std.testing.expectEqualStrings(want, try sent(a, &s, block, step));
            try std.testing.expectEqual(is_closed, s.closed());
        }
    }
}

const Ask = struct {
    on: bool = true,
    stream: bool = true,
    choice: []const u8 = "auto",
    parallel: bool = true,
    length: bool = false,
    repair: bool = false,
    tools: []const u8 = "[{\"type\":\"function\",\"function\":{\"name\":\"write\"}}]",
};

pub fn ask(a: Allocator, answer: []const u8, o: Ask) !none_test.Seen {
    var rig = try Rig.init(a, assets.chat_template);
    var e: none_test.Engine = .{ .answer = answer, .reason = if (o.length) .length else .stop };
    var srv = try server.Server.init(std.testing.allocator, std.testing.io, e.engine(), rig.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .use_drafts = false, .enable_thinking = false, .dsv41_stream_calls = o.on, .dsv41_repair_calls = o.repair }, null);
    defer srv.deinit();
    const body = try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"messages\":[{{\"role\":\"user\",\"content\":\"x\"}}],\"tools\":{s},\"tool_choice\":\"{s}\",\"stream\":{},\"parallel_tool_calls\":{}}}", .{ o.tools, o.choice, o.stream, o.parallel });
    var conn: Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
    var seen: none_test.Seen = .{ .a = a };
    openai.run(srv, a, seen.out(), .{ .conn = &conn }, true, (try json.parse(a, body)).ok);
    return seen;
}

test "the chat route: on, a call comes in many deltas and once; its text, name and arguments are those of off" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (whole) |block| {
        const off = try ask(a, block, .{ .on = false });
        const on = try ask(a, block, .{});
        const body = try ask(a, block, .{ .stream = false });
        try std.testing.expect(on.pieces > off.pieces);
        for ([_]none_test.Seen{ on, body }) |got| {
            try std.testing.expectEqual(off.calls, got.calls);
            try std.testing.expectEqualStrings(off.arguments.items, got.arguments.items);
            try std.testing.expectEqualStrings(off.content.items, got.content.items);
            try std.testing.expectEqualStrings("tool_calls", got.finish);
        }
    }
}

test "the chat route: one call only, tool_choice none and a plain answer are as with it off" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_]struct { text: []const u8, o: Ask }{
        .{ .text = whole[1], .o = .{ .parallel = false } },
        .{ .text = whole[1], .o = .{ .choice = "none" } },
        .{ .text = "Just text.\n\n<", .o = .{} },
        .{ .text = refused[5], .o = .{} }, // nothing went out before the fault: the block is text
    };
    for (cases) |c| {
        var o = c.o;
        const on = try ask(a, c.text, o);
        o.on = false;
        const off = try ask(a, c.text, o);
        try std.testing.expectEqual(off.calls, on.calls);
        try std.testing.expectEqualStrings(off.arguments.items, on.arguments.items);
        try std.testing.expectEqualStrings(off.content.items, on.content.items);
        try std.testing.expectEqualStrings(off.finish, on.finish);
    }
}

test "the chat route: a call the length cuts off stays unfinished, and its block is not text as well" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cut = "Now.\n\n<" ++ D ++ " calls>\n<" ++ D ++ " invoke name=\"write\">\n<" ++ D ++ " parameter name=\"text\" string=\"true\">half";
    const on = try ask(a, cut, .{ .length = true });
    try std.testing.expectEqualStrings("Now.", on.content.items);
    try std.testing.expectEqualStrings("\nwrite:{\"text\": \"half", on.arguments.items);
    try std.testing.expectEqualStrings("length", on.finish);
    const off = try ask(a, cut, .{ .length = true, .on = false });
    try std.testing.expectEqualStrings(cut, off.content.items);
    try std.testing.expectEqual(@as(usize, 0), off.calls);
    // whole calls with text after them were already sent: calls to make
    const more = try ask(a, refused[4], .{});
    try std.testing.expectEqual(@as(usize, 1), more.calls);
    try std.testing.expectEqualStrings("tool_calls", more.finish);
    try std.testing.expectEqualStrings("", more.content.items);
}
