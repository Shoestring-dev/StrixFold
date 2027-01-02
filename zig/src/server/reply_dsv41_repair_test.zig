//! TF_DSV41_REPAIR_CALLS: calls with a badly written string="..." are read, whole and in pieces alike; the rest as off.
const std = @import("std");
const assets = @import("dsv41_assets");
const server = @import("root.zig");
const json = server.json;
const openai = @import("openai.zig");
const repair = @import("reply_dsv41_repair.zig");
const reply = @import("reply_dsv41.zig");
const stream_test = @import("reply_dsv41_stream_test.zig");
const Streamer = @import("reply_dsv41_stream.zig").Streamer;
const Value = json.Value;
const Allocator = std.mem.Allocator;

const D = "\u{ff5c}DSML\u{ff5c}";
const tools_text =
    \\[{"type":"function","function":{"name":"shell","parameters":{"type":"object","properties":{"command":{"type":"string"},
    \\"lines":{"type":"integer"},"env":{"type":"object"},"limit":{"anyOf":[{"type":"integer"},{"type":"null"}]},
    \\"note":{"type":["string","null"]},"extra":{}}}}}]
;

/// A block of one call to shell, each parameter's tag after its name's text as given.
fn block(comptime params: []const u8) []const u8 {
    return "Now.\n\n<" ++ D ++ " calls>\n<" ++ D ++ " invoke name=\"shell\">\n" ++ params ++ "</" ++ D ++ " invoke>\n</" ++ D ++ " calls>";
}

fn param(comptime tag: []const u8, comptime value: []const u8) []const u8 {
    return "<" ++ D ++ " parameter name=\"" ++ tag ++ ">" ++ value ++ "</" ++ D ++ " parameter>\n";
}

const Case = struct { text: []const u8, arguments: []const u8, mended: usize = 1 };
const mended = [_]Case{
    // what DeepSeek-V4.1 was seen to write: the flag twice, the name in it, both, none
    .{ .text = block(param("command\" string=\"true\" string=\"true\"", "ls \"a\"\n")), .arguments = "{\"command\": \"ls \\\"a\\\"\\n\"}" },
    .{ .text = block(param("command\" string=\"command\"", "ls")), .arguments = "{\"command\": \"ls\"}" },
    .{ .text = block(param("command\" string=\"command\" string=\"cmd\"", "ls -force") ++ param("lines\" string=\"false\" string=\"false\"", "42")), .arguments = "{\"command\": \"ls -force\", \"lines\": 42}", .mended = 2 },
    .{ .text = block(param("lines\"", "42") ++ param("command\" string=\"true\"", "ls")), .arguments = "{\"lines\": 42, \"command\": \"ls\"}" },
    // the schema decides what an unsaid value is: a string stays the text it is, even when it reads as JSON
    .{ .text = block(param("command\"", "{\"name\": \"x\"}")), .arguments = "{\"command\": \"{\\\"name\\\": \\\"x\\\"}\"}" },
    .{ .text = block(param("command\"", "42")), .arguments = "{\"command\": \"42\"}" },
    .{ .text = block(param("env\"", "{\"A\": [1, null]}") ++ param("limit\"", "null")), .arguments = "{\"env\": {\"A\": [1, null]}, \"limit\": null}", .mended = 2 },
    .{ .text = block(param("limit\"", "7") ++ param("note\"", "7") ++ param("extra\"", "7") ++ param("unknown\"", "x<y")), .arguments = "{\"limit\": 7, \"note\": \"7\", \"extra\": 7, \"unknown\": \"x<y\"}", .mended = 4 },
    // no JSON a client could read: text
    .{ .text = block(param("extra\"", "1e400") ++ param("lines\"", "many") ++ param("env\"", "")), .arguments = "{\"extra\": \"1e400\", \"lines\": \"many\", \"env\": \"\"}", .mended = 3 },
};
/// Refused all the same (`sent`: what a live stream had sent by then): flags that say something else, a repeated key.
const Refused = struct { text: []const u8, sent: []const u8 = "\nshell:" };
const refused = [_]Refused{
    .{ .text = block(param("command\" string=\"yes\"", "x")) },
    .{ .text = block(param("command\" string=\"\"", "x")) },
    .{ .text = block(param("command\" string=", "x")) },
    .{ .text = block(param("command\" type=\"true\"", "x")) },
    .{ .text = block(param("command\" string=\"a\" string=\"b\" string=\"c\" string=\"d\" string=\"e\"", "x")) },
    .{ .text = block(param("command\" string=\"" ++ &@as([200]u8, @splat('a')) ++ "\" string=\"b\"", "x")) },
    .{ .text = block(param("command\" string=\"a/" ++ D ++ " parameter\" string=\"b\"", "x")) },
    .{ .text = block(param("command\"", "x") ++ param("command\" string=\"true\"", "y")), .sent = "\nshell:{\"command\": \"x\"" },
    .{ .text = block("<" ++ D ++ " parameter name=\"command\">x/" ++ D ++ " parameter>\n"), .sent = "\nshell:{\"command\": " },
};

fn offered(a: Allocator) ![]const Value {
    return (try json.parse(a, tools_text)).ok.array;
}

fn streamed(a: Allocator, text: []const u8, tools: ?[]const Value, step: usize) ![]const u8 {
    var s: Streamer = .init(a, false);
    s.tools = tools;
    return stream_test.sent(a, &s, text, step);
}

test "a badly written tag is read, whole and in pieces of any size, and refused without the repair" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try offered(a);
    for (mended) |c| {
        const p = try reply.parseWith(a, c.text, false, tools);
        try std.testing.expectEqualStrings("Now.", p.content);
        try std.testing.expectEqual(@as(usize, 1), p.calls.len);
        try std.testing.expectEqualStrings(c.arguments, p.calls[0].arguments);
        try std.testing.expectEqual(c.mended, p.mended);
        try std.testing.expect((try json.parse(a, p.calls[0].arguments)) == .ok);
        for (1..60) |step| try std.testing.expectEqualStrings(try std.mem.concat(a, u8, &.{ "\nshell:", c.arguments }), try streamed(a, c.text, tools, step));
    }
    // off, every one without a whole flag somewhere is text, as the encoder reads it
    for (mended[1..]) |c| try std.testing.expectEqual(@as(usize, 0), (try reply.parse(a, c.text, false)).calls.len);
}

test "what the repair does not know is refused as before, and nothing past the fault goes out" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try offered(a);
    for (refused) |c| {
        const p = try reply.parseWith(a, c.text, false, tools);
        try std.testing.expectEqual(@as(usize, 0), p.calls.len);
        try std.testing.expectEqualStrings(c.text, p.content);
        for (1..60) |step| try std.testing.expectEqualStrings(c.sent, try streamed(a, c.text, tools, step));
    }
}

test "a well written block reads the same with the repair on, and a cut reply has sent a prefix" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try offered(a);
    for (stream_test.whole) |text| {
        const on = try reply.parseWith(a, text, false, tools);
        try std.testing.expectEqual(@as(usize, 0), on.mended);
        try std.testing.expectEqualStrings(try stream_test.parsed(a, (try reply.parse(a, text, false)).calls), try stream_test.parsed(a, on.calls));
        for (1..60) |step| try std.testing.expectEqualStrings(try streamed(a, text, null, step), try streamed(a, text, tools, step));
    }
    // a name with a quote in it is the encoder's to read
    const quoted = block(param("a\"b\" string=\"true\"", "x"));
    try std.testing.expectEqualStrings("{\"a\\\"b\": \"x\"}", (try reply.parseWith(a, quoted, false, tools)).calls[0].arguments);
    for (mended) |c| {
        const all = try streamed(a, c.text, tools, c.text.len);
        var at: usize = 0;
        while (at < c.text.len) : (at += try std.unicode.utf8ByteSequenceLength(c.text[at]))
            try std.testing.expect(std.mem.startsWith(u8, all, try streamed(a, c.text[0..at], tools, 7)));
    }
}

test "a tag's text read byte by byte says wait until it is settled" {
    for ([_][]const u8{ "\">", "\" string=\"true\">", "\" string=\"q\">", "\" string=\"x\" string=\"yy\">" }) |tag| {
        for (0..tag.len) |n| try std.testing.expect(repair.flag(tag[0..n], "q") == .wait);
        try std.testing.expectEqual(tag.len, repair.flag(tag, "q").ok.len);
    }
    for ([_][]const u8{ "x", "\" string=\"yes\">", "\" strung", "\"  " }) |tag| try std.testing.expect(repair.flag(tag, "q") == .no);
}

test "the chat route: off, such a call is text; on, it is a call, streamed or not, live or at the end" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const text = mended[4].text;
    for ([_]bool{ false, true }) |stream| for ([_]bool{ false, true }) |live| {
        const off = try stream_test.ask(a, text, .{ .on = false, .stream = stream, .tools = tools_text });
        try std.testing.expectEqual(@as(usize, 0), off.calls);
        try std.testing.expectEqualStrings(text, off.content.items);
        const on = try stream_test.ask(a, text, .{ .on = live, .stream = stream, .tools = tools_text, .repair = true });
        try std.testing.expectEqual(@as(usize, 1), on.calls);
        try std.testing.expectEqualStrings("Now.", on.content.items);
        try std.testing.expectEqualStrings("tool_calls", on.finish);
        try std.testing.expect(std.mem.endsWith(u8, on.arguments.items, mended[4].arguments));
    };
}
