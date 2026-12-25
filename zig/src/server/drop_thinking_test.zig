//! DeepSeek-V4.1's `drop_thinking` switch in chat_template.jinja and via chat_template_kwargs.
const std = @import("std");
const api = @import("engine_api");
const assets = @import("dsv41_assets");
const server = @import("root.zig");
const json = server.json;
const routes = @import("routes.zig");
const Conn = @import("http_conn.zig").Conn;
const Rig = @import("dsv41_schema_prompt_test.zig").Rig;
const Value = json.Value;

const Capture = struct {
    prompt: []u32 = &.{},
    submits: usize = 0,

    fn engine(e: *Capture) api.Engine {
        return .{ .ctx = e, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }

    fn info(_: *anyopaque) api.Info {
        return .{};
    }

    fn submit(ctx: *anyopaque, id: api.Id, request: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const e: *Capture = @ptrCast(@alignCast(ctx));
        const gpa = std.testing.allocator;
        gpa.free(e.prompt);
        e.prompt = gpa.dupe(u32, request.prompt) catch return error.Busy;
        e.submits += 1;
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .stop } });
    }

    fn cancel(_: *anyopaque, _: api.Id) void {}

    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }

    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }

    fn deinit(e: *Capture) void {
        std.testing.allocator.free(e.prompt);
    }
};

const Reply = struct { status: u16, body: Value };

const Served = struct {
    rig: Rig,
    capture: Capture,
    srv: *server.Server = undefined,

    fn start(s: *Served, a: std.mem.Allocator) !void {
        s.rig = try Rig.init(a, assets.chat_template);
        s.capture = .{};
        s.srv = try server.Server.init(std.testing.allocator, std.testing.io, s.capture.engine(), s.rig.text(), .{
            .served_name = "m",
            .model_ids = &.{"m"},
            .use_drafts = false,
            .enable_thinking = true,
        }, null);
    }

    fn stop(s: *Served) void {
        s.srv.deinit();
        s.capture.deinit();
    }

    fn post(s: *Served, a: std.mem.Allocator, path: []const u8, body: Value) !Reply {
        const text = try json.stringify(a, body, .{});
        var pair: [2]std.c.fd_t = undefined;
        if (std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &pair) != 0) return error.SocketPair;
        defer _ = std.c.close(pair[0]);
        defer _ = std.c.close(pair[1]);
        const head = try std.fmt.allocPrint(a, "POST {s} HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n", .{ path, text.len });
        for ([_][]const u8{ head, text }) |part| {
            var sent: usize = 0;
            while (sent < part.len) {
                const n = std.c.write(pair[0], part[sent..].ptr, part.len - sent);
                if (n <= 0) return error.Closed;
                sent += @intCast(n);
            }
        }
        var conn = try Conn.init(std.testing.allocator, pair[1], "test");
        defer conn.deinit();
        conn.timeouts = .{ .idle_ms = 2000, .read_ms = 2000, .write_ms = 2000 };
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        if (try conn.readRequest(arena.allocator(), false) != .ready) return error.NotReady;
        routes.dispatch(s.srv, &conn, arena.allocator());
        var got: std.ArrayList(u8) = .empty;
        var tmp: [8192]u8 = undefined;
        var pollfd = [_]std.posix.pollfd{.{ .fd = pair[0], .events = std.posix.POLL.IN, .revents = 0 }};
        while (try std.posix.poll(&pollfd, 200) > 0) {
            const n = try std.posix.read(pair[0], &tmp);
            if (n == 0) break;
            try got.appendSlice(a, tmp[0..n]);
        }
        const at = std.mem.indexOf(u8, got.items, "\r\n\r\n") orelse return error.BadReply;
        const status_line_end = std.mem.indexOf(u8, got.items, "\r\n") orelse return error.BadReply;
        const sp = std.mem.indexOfScalar(u8, got.items[0..status_line_end], ' ') orelse return error.BadReply;
        const code = try std.fmt.parseInt(u16, got.items[sp + 1 .. sp + 4], 10);
        const parsed = switch (try json.parse(a, got.items[at + 4 ..])) {
            .ok => |v| v,
            .err => return error.BadJson,
        };
        return .{ .status = code, .body = parsed };
    }

    fn decoded(s: *Served, a: std.mem.Allocator) ![]u8 {
        return s.rig.text().decode(a, s.capture.prompt);
    }
};

test "chat_template.jinja honors drop_thinking while preserving default behavior" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var rig = try Rig.init(a, assets.chat_template);
    const msgs = (try json.parse(
        a,
        \\[{"role":"user","content":"Part 1 (key=K111111)"},{"role":"assistant","reasoning_content":"prior thought","content":"ok K111111"},{"role":"user","content":"Key of part 1?"}]
    )).ok;
    const tools = (try json.parse(
        a,
        \\[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}]
    )).ok;
    var problem: []const u8 = "";

    // Default without tools: drops earlier <think>.
    const no_tools_default = try rig.text().render(a, msgs, .{ .enable_thinking = true }, &problem);
    try std.testing.expect(std.mem.indexOf(u8, no_tools_default, "prior thought") == null);
    try std.testing.expect(std.mem.indexOf(u8, no_tools_default, "<\u{ff5c}Assistant\u{ff5c}></think>ok K111111") != null);

    // drop_thinking = false without tools: keeps earlier <think>.
    const no_tools_keep = try rig.text().render(a, msgs, .{ .enable_thinking = true, .drop_thinking = false }, &problem);
    try std.testing.expect(std.mem.indexOf(u8, no_tools_keep, "<\u{ff5c}Assistant\u{ff5c}><think>prior thought</think>ok K111111") != null);

    // Default with tools: keeps earlier <think>.
    const tools_default = try rig.text().render(a, msgs, .{ .tools = tools, .enable_thinking = true }, &problem);
    try std.testing.expect(std.mem.indexOf(u8, tools_default, "<\u{ff5c}Assistant\u{ff5c}><think>prior thought</think>ok K111111") != null);

    // drop_thinking = true with tools: drops earlier <think>.
    const tools_drop = try rig.text().render(a, msgs, .{ .tools = tools, .enable_thinking = true, .drop_thinking = true }, &problem);
    try std.testing.expect(std.mem.indexOf(u8, tools_drop, "prior thought") == null);
    try std.testing.expect(std.mem.indexOf(u8, tools_drop, "<\u{ff5c}Assistant\u{ff5c}></think>ok K111111") != null);
}

test "drop_thinking via chat_template_kwargs on /v1/chat/completions, /tokenize, and /v1/responses" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var s: Served = undefined;
    try s.start(a);
    defer s.stop();

    const base_chat =
        \\{"model":"m","messages":[{"role":"user","content":"Part 1 (key=K111111)"},{"role":"assistant","reasoning_content":"prior thought","content":"ok K111111"},{"role":"user","content":"Key of part 1?"}],"reasoning_effort":"high"}
    ;
    const null_chat =
        \\{"model":"m","messages":[{"role":"user","content":"Part 1 (key=K111111)"},{"role":"assistant","reasoning_content":"prior thought","content":"ok K111111"},{"role":"user","content":"Key of part 1?"}],"reasoning_effort":"high","chat_template_kwargs":{"drop_thinking":null}}
    ;
    const keep_chat =
        \\{"model":"m","messages":[{"role":"user","content":"Part 1 (key=K111111)"},{"role":"assistant","reasoning_content":"prior thought","content":"ok K111111"},{"role":"user","content":"Key of part 1?"}],"reasoning_effort":"high","chat_template_kwargs":{"drop_thinking":false}}
    ;
    const tools_drop_chat =
        \\{"model":"m","messages":[{"role":"user","content":"Part 1 (key=K111111)"},{"role":"assistant","reasoning_content":"prior thought","content":"ok K111111"},{"role":"user","content":"Key of part 1?"}],"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}],"reasoning_effort":"high","chat_template_kwargs":{"drop_thinking":true}}
    ;
    const bad_chat =
        \\{"model":"m","messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"drop_thinking":"no"}}
    ;

    // Default and null drop prior <think> without tools.
    const r_default = try s.post(a, "/v1/chat/completions", (try json.parse(a, base_chat)).ok);
    try std.testing.expectEqual(@as(u16, 200), r_default.status);
    try std.testing.expect(std.mem.indexOf(u8, try s.decoded(a), "prior thought") == null);

    const r_null = try s.post(a, "/v1/chat/completions", (try json.parse(a, null_chat)).ok);
    try std.testing.expectEqual(@as(u16, 200), r_null.status);
    try std.testing.expect(std.mem.indexOf(u8, try s.decoded(a), "prior thought") == null);

    // drop_thinking=false keeps prior <think> without tools.
    const r_keep = try s.post(a, "/v1/chat/completions", (try json.parse(a, keep_chat)).ok);
    try std.testing.expectEqual(@as(u16, 200), r_keep.status);
    try std.testing.expect(std.mem.indexOf(u8, try s.decoded(a), "<\u{ff5c}Assistant\u{ff5c}><think>prior thought</think>ok K111111") != null);
    const chat_keep_ids = try a.dupe(u32, s.capture.prompt);

    // drop_thinking=true drops prior <think> even with tools declared.
    const r_tools_drop = try s.post(a, "/v1/chat/completions", (try json.parse(a, tools_drop_chat)).ok);
    try std.testing.expectEqual(@as(u16, 200), r_tools_drop.status);
    try std.testing.expect(std.mem.indexOf(u8, try s.decoded(a), "prior thought") == null);

    // Non-boolean drop_thinking is rejected with HTTP 400.
    const r_bad = try s.post(a, "/v1/chat/completions", (try json.parse(a, bad_chat)).ok);
    try std.testing.expectEqual(@as(u16, 400), r_bad.status);

    // /tokenize produces identical token IDs to /v1/chat/completions.
    const r_tok = try s.post(a, "/tokenize", (try json.parse(a, keep_chat)).ok);
    try std.testing.expectEqual(@as(u16, 200), r_tok.status);
    const tok_arr = r_tok.body.get("tokens").?.array;
    const tok_ids = try a.alloc(u32, tok_arr.len);
    for (tok_arr, tok_ids) |v, *slot| slot.* = @intCast(v.int64().?);
    try std.testing.expectEqualSlices(u32, chat_keep_ids, tok_ids);

    // /v1/responses forwards chat_template_kwargs.drop_thinking.
    const resp_body =
        \\{"model":"m","input":[{"role":"user","content":"Part 1 (key=K111111)"},{"type":"reasoning","content":[{"type":"reasoning_text","text":"prior thought"}]},{"role":"assistant","content":"ok K111111"},{"role":"user","content":"Key of part 1?"}],"chat_template_kwargs":{"drop_thinking":false}}
    ;
    const r_resp = try s.post(a, "/v1/responses", (try json.parse(a, resp_body)).ok);
    try std.testing.expectEqual(@as(u16, 200), r_resp.status);
    try std.testing.expect(std.mem.indexOf(u8, try s.decoded(a), "<\u{ff5c}Assistant\u{ff5c}><think>prior thought</think>ok K111111") != null);
}
