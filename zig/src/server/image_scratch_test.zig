//! A request's pictures are prepared one at a time: each preparation's scratch is freed before the next picture, and
//! the request's arena keeps only the payloads its prompt carries. Counted with an allocator, not a timing heuristic.
const std = @import("std");
const api = @import("engine_api");
const server = @import("root.zig");
const json = server.json;
const prompt = @import("prompt.zig");
const chat = @import("chat.zig");
const errors = @import("errors.zig");
const Rig = @import("text_rig_test.zig").Rig;

/// A chat template that only joins the messages (the placeholders are in their text).
const chat_template = "{% for message in messages %}<{{ message['role'] }}>{{ message['content'] }}{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}";

/// An allocator that counts the bytes live at any moment and the most it ever held, so a test can say what a request
/// retains rather than guess from a timing or a memory reading.
const Counted = struct {
    child: std.mem.Allocator,
    live: usize = 0,
    peak: usize = 0,

    fn allocator(c: *Counted) std.mem.Allocator {
        return .{ .ptr = c, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    /// The peak from here on (server start-up is not part of a request's bound).
    fn resetPeak(c: *Counted) void {
        c.peak = c.live;
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const c: *Counted = @ptrCast(@alignCast(ctx));
        const p = c.child.rawAlloc(len, alignment, ra) orelse return null;
        c.live += len;
        c.peak = @max(c.peak, c.live);
        return p;
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ra: usize) bool {
        const c: *Counted = @ptrCast(@alignCast(ctx));
        if (!c.child.rawResize(memory, alignment, new_len, ra)) return false;
        c.live = c.live - memory.len + new_len;
        c.peak = @max(c.peak, c.live);
        return true;
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ra: usize) ?[*]u8 {
        const c: *Counted = @ptrCast(@alignCast(ctx));
        const p = c.child.rawRemap(memory, alignment, new_len, ra) orelse return null;
        c.live = c.live - memory.len + new_len;
        c.peak = @max(c.peak, c.live);
        return p;
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ra: usize) void {
        const c: *Counted = @ptrCast(@alignCast(ctx));
        c.live -= memory.len;
        c.child.rawFree(memory, alignment, ra);
    }
};

/// A fake vision family that prepares as an engine may: its decode, resize, padding and patchify scratch in the
/// allocator it is handed, then the payload there. A source starting "bad" is refused, its problem in the scratch.
const Fake = struct {
    source_prepare: bool = false,
    payload_bytes: usize = 64 << 10,
    scratch_bytes: usize = 4 << 20, // a 1024x650 screenshot's decoded and padded pixels, in the sibling's numbers
    tokens: u32 = 3,
    pixels: u64 = 100,
    prepares: usize = 0,

    fn engine(f: *Fake) api.Engine {
        return .{ .ctx = f, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }

    fn info(ctx: *anyopaque) api.Info {
        const f: *Fake = @ptrCast(@alignCast(ctx));
        return .{ .context_window = 1 << 16, .vision = .{ .ctx = f, .placeholder = Rig.image_placeholder, .token = Rig.image_id, .prepare = prepare, .max_tokens = 0, .max_pixels = 0, .source_prepare = f.source_prepare } };
    }

    fn prepare(ctx: *anyopaque, a: std.mem.Allocator, bytes: []const u8, problem: *[]const u8) api.Vision.PrepareError!api.Vision.Prepared {
        const f: *Fake = @ptrCast(@alignCast(ctx));
        f.prepares += 1;
        _ = try a.alloc(u8, f.scratch_bytes); // the decode, resize, padding and patches while it prepares
        if (std.mem.startsWith(u8, bytes, "bad")) {
            problem.* = try std.fmt.allocPrint(a, "image input: cannot read {s}", .{bytes});
            return error.BadImage;
        }
        const payload = try a.alignedAlloc(u8, .@"16", f.payload_bytes);
        for (payload, 0..) |*b, i| b.* = bytes[i % bytes.len]; // a payload the source decides, checked after the request
        return .{ .tokens = f.tokens, .payload = payload, .pixels = f.pixels };
    }

    fn submit(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
        return error.Busy;
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

/// A server over the deployed template and `fake`'s vision, every allocation counted.
const Rigged = struct {
    rig: *Rig, // the server's text points into it
    srv: *server.Server,

    fn start(a: std.mem.Allocator, fake: *Fake, memo: u32, counted: *Counted) !Rigged {
        const rig = try a.create(Rig);
        rig.* = try Rig.init(a, chat_template);
        return .{ .rig = rig, .srv = try server.Server.init(counted.allocator(), std.testing.io, fake.engine(), rig.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .use_drafts = false, .enable_thinking = false, .image_memo = memo }, null) };
    }

    fn stop(r: *Rigged) void {
        r.srv.deinit();
    }
};

/// One user message with a placeholder for each of `images`, through prompt.prepare (the chat route's).
fn ask(r: *Rigged, a: std.mem.Allocator, cx: *errors.Cx, images: []const []const u8) errors.Refused!prompt.Rendered {
    var text: std.ArrayList(u8) = .empty;
    try text.appendSlice(a, "look:");
    for (images) |_| try text.print(a, " {s}", .{Rig.image_placeholder});
    const message = try json.newObject(a);
    try message.put(a, "role", .{ .string = "user" });
    try message.put(a, "content", .{ .string = text.items });
    const list = try a.alloc(json.Value, 1);
    list[0] = .{ .object = message };
    const input: chat.Input = .{ .messages = .{ .array = list }, .fields = .{ .object = try json.newObject(a) }, .images = images };
    return prompt.prepare(r.srv, cx, input, false, null);
}

/// The payload `Fake` makes of `source`, for comparing what the span carries.
fn fakePayload(a: std.mem.Allocator, source: []const u8, payload_bytes: usize) ![]u8 {
    const out = try a.alloc(u8, payload_bytes);
    for (out, 0..) |*b, i| b.* = source[i % source.len];
    return out;
}

test "a request with N pictures retains N payloads and one picture's scratch, not N pictures' scratch" {
    var counted: Counted = .{ .child = std.testing.allocator };
    // the request's arena, as a route makes it: freed whole when the request ends
    var arena: std.heap.ArenaAllocator = .init(counted.allocator());
    defer arena.deinit();
    const a = arena.allocator();
    var fake: Fake = .{};
    var r = try Rigged.start(a, &fake, 0, &counted);
    defer r.stop();
    try std.testing.expect(r.srv.memo == null);

    const pictures = [_][]const u8{ "one", "two", "three", "four", "five", "six" };
    const n = pictures.len;
    const payload = fake.payload_bytes;
    const scratch = fake.scratch_bytes;
    const before = counted.live;
    counted.resetPeak();
    var cx: errors.Cx = .{ .a = a };
    const got = try ask(&r, a, &cx, &pictures);
    const retained = counted.live - before;
    const peak = counted.peak - before;

    // the expectations' own buffers, outside the counted allocator
    var check: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer check.deinit();
    try std.testing.expectEqual(@as(usize, n), fake.prepares);
    try std.testing.expectEqual(@as(usize, n), got.images.len);
    for (got.images, pictures) |img, p| {
        try std.testing.expectEqual(fake.tokens, img.tokens);
        const want = try fakePayload(check.allocator(), p, payload);
        try std.testing.expectEqualSlices(u8, want, img.bytes); // the payload is untouched by leaving the scratch
        try std.testing.expectEqualSlices(u8, &api.prompt_cache.imageDigest(want), &img.digest.?);
    }
    // the prompt keeps every payload (its spans carry them) and one picture's preparation, not every picture's
    try std.testing.expect(retained >= n * payload);
    try std.testing.expect(retained < n * payload + scratch / 2);
    try std.testing.expect(peak < n * payload + 2 * scratch);
    // the bound the sibling fork missed: N pictures' scratch would be N * scratch
    try std.testing.expect(peak < n * scratch / 2);

    // the same pictures on a later turn: prepared again (no memo), the same ids and payloads, the same bound
    counted.resetPeak();
    const before_turn = counted.live;
    const again = try ask(&r, a, &cx, &pictures);
    const peak_turn = counted.peak - before_turn;
    try std.testing.expectEqualSlices(u32, got.ids, again.ids);
    try std.testing.expectEqual(@as(usize, 2 * n), fake.prepares);
    try std.testing.expect(peak_turn < n * payload + 2 * scratch);
    try std.testing.expect(counted.live - before_turn < 2 * (n * payload + scratch / 2));
}

test "memo on: N pictures retain one picture's scratch at most, a repeated one prepares once" {
    var counted: Counted = .{ .child = std.testing.allocator };
    var arena: std.heap.ArenaAllocator = .init(counted.allocator());
    defer arena.deinit();
    const a = arena.allocator();
    var fake: Fake = .{ .source_prepare = true };
    var r = try Rigged.start(a, &fake, 8, &counted);
    defer r.stop();
    try std.testing.expect(r.srv.memo != null);

    const pictures = [_][]const u8{ "one", "two", "one", "three", "four", "five" };
    const before = counted.live;
    counted.resetPeak();
    var cx: errors.Cx = .{ .a = a };
    const got = try ask(&r, a, &cx, &pictures);
    const encoded = fake.prepares;
    // the spans carry their sources; the memo keys only (tokens, pixels, digest) are kept
    try std.testing.expectEqual(@as(usize, 5), encoded); // "one" twice: one preparation
    for (got.images, pictures) |img, p| {
        try std.testing.expectEqual(@as(usize, 0), img.bytes.len);
        try std.testing.expectEqualStrings(p, img.source);
    }
    try std.testing.expect(counted.live - before < fake.scratch_bytes / 2);
    // the scratch arena's own growth (1.5x when it has no node big enough) is still one picture's, not N's
    try std.testing.expect(counted.peak - before < 2 * fake.scratch_bytes);

    // every picture remembered now: no preparation and no scratch at all on the next turn
    counted.resetPeak();
    const settled = counted.live;
    const again = try ask(&r, a, &cx, &pictures);
    try std.testing.expectEqual(encoded, fake.prepares);
    try std.testing.expectEqualSlices(u32, got.ids, again.ids);
    try std.testing.expect(counted.peak - settled < fake.scratch_bytes / 2);
}

test "a picture refused during preparation is still refused, and its request's scratch is freed" {
    var counted: Counted = .{ .child = std.testing.allocator };
    var arena: std.heap.ArenaAllocator = .init(counted.allocator());
    defer arena.deinit();
    const a = arena.allocator();
    var fake: Fake = .{};
    var r = try Rigged.start(a, &fake, 0, &counted);
    defer r.stop();

    const pictures = [_][]const u8{ "one", "bad-two" };
    const before = counted.live;
    var cx: errors.Cx = .{ .a = a };
    try std.testing.expectError(error.Refused, ask(&r, a, &cx, &pictures));
    try std.testing.expectEqualStrings("image input: cannot read bad-two", cx.message);
    try std.testing.expect(cx.kind == .request);
    // the first picture's payload and the second's problem text: not the two pictures' scratch (2 * scratch)
    try std.testing.expect(counted.live - before < fake.payload_bytes + fake.scratch_bytes / 2);
    try std.testing.expectEqual(@as(usize, 2), fake.prepares);

    // the scratch went with the refusal: the next request prepares both its pictures within the one-picture bound
    counted.resetPeak();
    const next = counted.live;
    _ = try ask(&r, a, &cx, &.{ "three", "four" });
    try std.testing.expect(counted.peak - next < 2 * fake.payload_bytes + 2 * fake.scratch_bytes);
    try std.testing.expectEqual(@as(usize, 4), fake.prepares);
}
