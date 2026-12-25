//! ``chat_template_kwargs.drop_thinking``: DeepSeek's encoder's prompts (cases.json), thinking kept and dropped.
const std = @import("std");
const server = @import("root.zig");
const json = server.json;
const errors = @import("errors.zig");
const fields = @import("fields.zig");
const prompt = @import("prompt.zig");
const Served = @import("dsv41_schema_routes_test.zig").Served;
const Value = json.Value;

const cases_json = @embedFile("fixtures/dsv41_kept_thinking/cases.json");
const chat_path = "/v1/chat/completions";

/// A chat body over `messages` with `kwargs` as its chat_template_kwargs (none: absent), effort high.
fn bodyOf(a: std.mem.Allocator, messages: Value, kwargs: ?[]const u8) !Value {
    const o = try json.newObject(a);
    try o.put(a, "model", .{ .string = "m" });
    try o.put(a, "messages", messages);
    try o.put(a, "reasoning_effort", .{ .string = "high" });
    if (kwargs) |k| try o.put(a, "chat_template_kwargs", (try json.parse(a, k)).ok);
    return .{ .object = o };
}

/// The prompt the engine got.
fn promptOf(s: *Served, a: std.mem.Allocator, path: []const u8, body: Value) ![]u8 {
    _ = try s.post(a, path, body);
    return s.decoded(a);
}

test "drop_thinking false renders every earlier turn's thinking as DeepSeek's encoder does; true, null and absent drop it" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var s: Served = undefined;
    try s.start(a, false, false);
    defer s.stop();
    var differ: usize = 0;
    for ((try json.parse(a, cases_json)).ok.array, 0..) |c, i| {
        const messages = c.get("messages").?;
        const kept = c.get("kept").?.string;
        const dropped = c.get("dropped").?.string;
        for ([_]bool{ true, false }, [_][]const u8{ kept, dropped }) |keep, want| {
            var cx: errors.Cx = .{ .a = a, .keep_thinking = keep };
            const ids = try prompt.renderIds(s.srv, &cx, messages, &.{}, true, "high", true, null);
            try std.testing.expectEqualStrings(want, try s.rig.text().decode(a, ids));
        }
        if (!std.mem.eql(u8, kept, dropped)) differ += 1;
        if (i >= 2) continue; // the routes: one body each way
        try std.testing.expectEqualStrings(kept, try promptOf(&s, a, chat_path, try bodyOf(a, messages, "{\"drop_thinking\":false,\"enable_thinking\":true}")));
        for ([_]?[]const u8{ "{\"drop_thinking\":true,\"enable_thinking\":true}", "{\"drop_thinking\":null}", null }) |k|
            try std.testing.expectEqualStrings(dropped, try promptOf(&s, a, chat_path, try bodyOf(a, messages, k)));
        const counted = try s.post(a, "/tokenize", try bodyOf(a, messages, "{\"drop_thinking\":false}"));
        try std.testing.expectEqual(@as(?i64, @intCast(kept.len)), counted.get("count").?.int64());
    }
    try std.testing.expectEqual(@as(usize, 20), differ);
}

test "drop_thinking false adds nothing without thinking or without an earlier reply" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var s: Served = undefined;
    try s.start(a, false, false);
    defer s.stop();
    const talk = (try json.parse(a, "[{\"role\":\"user\",\"content\":\"u1\"},{\"role\":\"assistant\",\"content\":\"a1\",\"reasoning_content\":\"r1\"},{\"role\":\"user\",\"content\":\"u2\"}]")).ok;
    const off = try promptOf(&s, a, chat_path, try bodyOf(a, talk, "{\"drop_thinking\":false,\"enable_thinking\":false}"));
    try std.testing.expect(std.mem.indexOf(u8, off, "r1") == null and std.mem.indexOf(u8, off, "<think>") == null);
    // offered tools keep the thinking already
    const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"look\",\"parameters\":{\"type\":\"object\"}}}]")).ok;
    var offered: [2][]u8 = undefined;
    for (&offered, [_]?[]const u8{ "{\"enable_thinking\":true}", "{\"enable_thinking\":true,\"drop_thinking\":false}" }) |*out, kwargs| {
        const body = try bodyOf(a, talk, kwargs);
        try body.object.put(a, "tools", tools);
        out.* = try promptOf(&s, a, chat_path, body);
    }
    try std.testing.expect(std.mem.indexOf(u8, offered[0], "<think>r1</think>a1") != null);
    try std.testing.expectEqualStrings(offered[0], offered[1]);
    const first: Value = .{ .array = talk.array[0..1] };
    const plain = try promptOf(&s, a, chat_path, try bodyOf(a, first, null));
    try std.testing.expectEqualStrings(plain, try promptOf(&s, a, chat_path, try bodyOf(a, first, "{\"drop_thinking\":false}")));
}

test "a drop_thinking that is no boolean is a request error naming it" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "\"false\"", "0", "{}", "[]" }) |bad| {
        var cx: errors.Cx = .{ .a = a };
        const body = (try json.parse(a, try std.fmt.allocPrint(a, "{{\"chat_template_kwargs\":{{\"drop_thinking\":{s}}}}}", .{bad}))).ok;
        try std.testing.expectError(error.Refused, fields.keepThinking(&cx, body));
        try std.testing.expect(std.mem.indexOf(u8, cx.message, "drop_thinking") != null);
    }
    var s: Served = undefined;
    try s.start(a, false, false);
    defer s.stop();
    const head = "{\"model\":\"m\",\"max_tokens\":16,\"chat_template_kwargs\":{\"drop_thinking\":\"false\"},";
    for ([_][]const u8{ chat_path, "/v1/messages", "/v1/messages/count_tokens", "/tokenize", "/v1/responses" }) |path| {
        const turn = if (std.mem.eql(u8, path, "/v1/responses")) "\"input\":\"u1\"}" else "\"messages\":[{\"role\":\"user\",\"content\":\"u1\"}]}";
        const reply = try s.reply(a, path, (try json.parse(a, try std.mem.concat(a, u8, &.{ head, turn }))).ok);
        try std.testing.expect(std.mem.startsWith(u8, reply, "HTTP/1.1 400") and std.mem.indexOf(u8, reply, "drop_thinking") != null);
    }
}

test "drop_thinking false reaches the messages and responses routes and the token count" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var s: Served = undefined;
    try s.start(a, false, false);
    defer s.stop();
    const messages_head = "{\"model\":\"m\",\"max_tokens\":4096,\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":1024},\"messages\":[{\"role\":\"user\",\"content\":\"u1\"}," ++
        "{\"role\":\"assistant\",\"content\":[{\"type\":\"thinking\",\"thinking\":\"r1\",\"signature\":\"s\"},{\"type\":\"text\",\"text\":\"a1\"}]},{\"role\":\"user\",\"content\":\"u2\"}]";
    const responses_head = "{\"model\":\"m\",\"reasoning\":{\"effort\":\"high\"},\"input\":[{\"role\":\"user\",\"content\":\"u1\"},{\"type\":\"reasoning\",\"content\":[{\"type\":\"reasoning_text\",\"text\":\"r1\"}]}," ++
        "{\"role\":\"assistant\",\"content\":\"a1\"},{\"role\":\"user\",\"content\":\"u2\"}]";
    const kept_tail = "<think>r1</think>a1";
    for ([_][]const u8{ "/v1/messages", "/v1/responses" }, [_][]const u8{ messages_head, responses_head }) |path, head| {
        const plain = try promptOf(&s, a, path, (try json.parse(a, try std.fmt.allocPrint(a, "{s}}}", .{head}))).ok);
        try std.testing.expect(std.mem.indexOf(u8, plain, "</think>a1") != null and std.mem.indexOf(u8, plain, "r1") == null);
        const kept = try promptOf(&s, a, path, (try json.parse(a, try std.fmt.allocPrint(a, "{s},\"chat_template_kwargs\":{{\"drop_thinking\":false}}}}", .{head}))).ok);
        try std.testing.expect(std.mem.indexOf(u8, kept, kept_tail) != null);
        try std.testing.expectEqual(plain.len + "<think>r1".len, kept.len);
        if (head.ptr != messages_head.ptr) continue;
        const counted = try s.post(a, "/v1/messages/count_tokens", (try json.parse(a, try std.fmt.allocPrint(a, "{s},\"chat_template_kwargs\":{{\"drop_thinking\":false}}}}", .{head}))).ok);
        try std.testing.expectEqual(@as(?i64, @intCast(kept.len)), counted.get("input_tokens").?.int64());
    }
}
