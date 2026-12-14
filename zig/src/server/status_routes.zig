//! GET /health, /v1/models, /metrics, and the opt-in dashboard.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json.zig");
const live = @import("live.zig");
const fields = @import("fields.zig");
const metrics_mod = @import("metrics.zig");
const routes = @import("routes.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Value = json.Value;
const Allocator = std.mem.Allocator;

/// With keys on, health names nothing about the model.
pub fn health(srv: *Server, conn: *Conn, a: Allocator) !void {
    var status: api.Status = .{};
    srv.engine.status(&status, &.{});
    if (status.failed) return conn.sendJson(503, "{\"status\": \"failed\"}"); // (the process is leaving)
    if (srv.keys) |k| if (k.enabled()) return conn.sendJson(200, "{\"status\": \"ok\"}");
    const o = try json.newObject(a);
    try o.put(a, "status", .{ .string = "ok" });
    try o.put(a, "model", .{ .string = srv.config.served_name });
    const ids = try a.alloc(Value, srv.config.model_ids.len);
    for (srv.config.model_ids, ids) |id, *slot| slot.* = .{ .string = id };
    try o.put(a, "model_ids", .{ .array = ids });
    try o.put(a, "max_batch_size", try json.intValue(a, srv.info.lanes));
    // the prompt plus reply tokens one request may use: a client sizes its windows from it, not a copied number
    if (srv.info.context_window > 0) try o.put(a, "context_length", try json.intValue(a, srv.info.context_window));
    try o.put(a, "warming", .{ .bool = status.warming });
    const memory = try json.newObject(a);
    if (srv.engine.memory(std.mem.indexOf(u8, conn.path, "reset_peak=1") != null)) |mem| {
        try memory.put(a, "active", try json.intValue(a, mem.active));
        try memory.put(a, "cache", try json.intValue(a, mem.cache));
        try memory.put(a, "peak", try json.intValue(a, mem.peak));
    }
    try o.put(a, "memory", .{ .object = memory });
    try o.put(a, "live", try live.snapshot(a, srv.engine));
    routes.sendValue(conn, a, 200, .{ .object = o });
}

pub fn models(srv: *Server, conn: *Conn, a: Allocator) !void {
    const created = std.Io.Clock.real.now(srv.io).toSeconds();
    const data = try a.alloc(Value, srv.config.model_ids.len);
    for (srv.config.model_ids, data) |id, *slot| {
        const m = try json.newObject(a);
        try m.put(a, "id", .{ .string = id });
        try m.put(a, "object", .{ .string = "model" });
        try m.put(a, "created", try json.intValue(a, created));
        try m.put(a, "owned_by", .{ .string = "tensorfold" });
        // Extended capability metadata (the fork's model-capabilities patch): clients size windows and reasoning
        // controls from the served model instead of copying numbers out of the docs.
        try m.put(a, "context_window", try json.intValue(a, srv.info.context_window));
        try m.put(a, "default_max_tokens", try json.intValue(a, srv.config.default_max_tokens));
        try m.put(a, "max_batch_size", try json.intValue(a, srv.info.lanes));
        const capabilities = try json.newObject(a);
        try capabilities.put(a, "vision", .{ .bool = srv.info.vision != null });
        try capabilities.put(a, "streaming", .{ .bool = true });
        try m.put(a, "capabilities", .{ .object = capabilities });
        const reasoning = try json.newObject(a);
        try reasoning.put(a, "enabled_by_default", .{ .bool = srv.config.enable_thinking });
        try reasoning.put(a, "default_thinking_budget", try json.intValue(a, srv.config.thinking_budget));
        if (srv.config.reasoning_effort) |effort| {
            try reasoning.put(a, "default_effort", .{ .string = effort });
        } else {
            try reasoning.put(a, "default_effort", .null);
        }
        const levels = try a.alloc(Value, srv.effort_levels.len);
        for (srv.effort_levels, levels) |effort, *value| value.* = .{ .string = effort };
        try reasoning.put(a, "native_efforts", .{ .array = levels });
        const accepted = try a.alloc(Value, fields.efforts.len);
        for (fields.efforts, accepted) |effort, *value| value.* = .{ .string = effort };
        try reasoning.put(a, "accepted_efforts", .{ .array = accepted });
        try m.put(a, "reasoning", .{ .object = reasoning });
        if (srv.info.vision != null) {
            const vision = try json.newObject(a);
            try vision.put(a, "max_images", try json.intValue(a, srv.config.max_images));
            try m.put(a, "vision", .{ .object = vision });
        }
        slot.* = .{ .object = m };
    }
    const o = try json.newObject(a);
    try o.put(a, "object", .{ .string = "list" });
    try o.put(a, "data", .{ .array = data });
    routes.sendValue(conn, a, 200, .{ .object = o });
}

/// Prometheus text, version 0.0.4.
pub fn metrics(srv: *Server, conn: *Conn, a: Allocator) void {
    var out: std.Io.Writer.Allocating = .init(a);
    srv.metrics.render(srv.io, &out.writer, srv.engine, srv.info.context_window) catch return;
    const body = out.written();
    conn.startResponse(200, null) catch return;
    conn.addHeader("Content-Type", "text/plain; version=0.0.4; charset=utf-8") catch return;
    var len: [24]u8 = undefined;
    conn.addHeader("Content-Length", std.fmt.bufPrint(&len, "{d}", .{body.len}) catch return) catch return;
    conn.finish(body) catch {};
}

pub fn dashboard(srv: *Server, conn: *Conn, a: Allocator) void {
    if (!srv.config.dashboard) return routes.unknown(conn, a);
    conn.startResponse(200, null) catch return;
    conn.addHeader("Content-Type", "text/html; charset=utf-8") catch return;
    var len: [24]u8 = undefined;
    conn.addHeader("Content-Length", std.fmt.bufPrint(&len, "{d}", .{dashboard_page.len}) catch return) catch return;
    conn.finish(dashboard_page) catch {};
}

pub fn stats(srv: *Server, conn: *Conn, a: Allocator) void {
    if (!srv.config.dashboard) return routes.unknown(conn, a);
    var status: api.Status = .{};
    var stream_buf: [512]u32 = undefined;
    srv.engine.status(&status, &stream_buf);
    const live_streams = stream_buf[0..@min(status.streams, stream_buf.len)];
    const reset_peak = std.mem.indexOf(u8, conn.path, "reset_peak=1") != null;
    const memory = srv.engine.memory(reset_peak);
    var recent_buf: [metrics_mod.recent_cap]metrics_mod.RecentRequest = undefined;
    var recent_slice: []const metrics_mod.RecentRequest = &.{};
    srv.metrics.mutex.lockUncancelable(srv.io);
    const prompt = srv.metrics.prompt;
    const cached_prompt = srv.metrics.cached_prompt;
    const generation = srv.metrics.generation;
    const drafted = srv.metrics.drafted;
    const accepted = srv.metrics.accepted;
    const rounds = srv.metrics.rounds;
    const disconnects = srv.metrics.disconnects;
    const hist_ttft = srv.metrics.ttft;
    const hist_tpot = srv.metrics.tpot;
    const hist_prefill = srv.metrics.prefill;
    const hist_decode = srv.metrics.decode;
    const hist_e2e = srv.metrics.latency;
    recent_slice = srv.metrics.copyRecentLocked(&recent_buf);
    srv.metrics.mutex.unlock(srv.io);
    const now_s = std.Io.Clock.real.now(srv.io).toSeconds();
    const uptime_s: u64 = if (now_s > srv.started_epoch_s) @intCast(now_s - srv.started_epoch_s) else 0;
    const body = statsSnapshotFull(a, status, memory, prompt, generation, drafted, accepted, rounds, .{
        .model = srv.config.served_name,
        .context_length = srv.info.context_window,
        .max_batch_size = srv.info.lanes,
        .uptime_seconds = uptime_s,
        .open_connections = srv.open_connections.load(.acquire),
        .vision = srv.info.vision != null,
        .thinking = srv.config.enable_thinking,
        .drafts = srv.config.use_drafts,
        .streams = live_streams,
        .cached_prompt = cached_prompt,
        .disconnects = disconnects,
        .ttft = hist_ttft,
        .tpot = hist_tpot,
        .prefill = hist_prefill,
        .decode = hist_decode,
        .e2e = hist_e2e,
        .recent = recent_slice,
    }) catch return;
    conn.quiet_log = true;
    routes.sendValue(conn, a, 200, body);
}

pub const StatsDetail = struct {
    model: []const u8 = "",
    context_length: u32 = 0,
    max_batch_size: u32 = 0,
    uptime_seconds: u64 = 0,
    open_connections: u32 = 0,
    vision: bool = false,
    thinking: bool = false,
    drafts: bool = false,
    streams: []const u32 = &.{},
    cached_prompt: u64 = 0,
    disconnects: u64 = 0,
    ttft: metrics_mod.Histogram = .{},
    tpot: metrics_mod.TpotHistogram = .{},
    prefill: metrics_mod.Histogram = .{},
    decode: metrics_mod.Histogram = .{},
    e2e: metrics_mod.Histogram = .{},
    recent: []const metrics_mod.RecentRequest = &.{},
};

fn histValue(a: Allocator, h: anytype) Allocator.Error!Value {
    const o = try json.newObject(a);
    try o.put(a, "count", try json.intValue(a, h.n));
    try o.put(a, "avg", .{ .float = h.mean() });
    try o.put(a, "p50", .{ .float = h.quantile(0.50) });
    try o.put(a, "p95", .{ .float = h.quantile(0.95) });
    return .{ .object = o };
}

pub fn statsSnapshot(a: Allocator, status: api.Status, memory: ?api.Memory, prompt: u64, generation: u64, drafted: u64, accepted: u64, rounds: u64) Allocator.Error!Value {
    return statsSnapshotFull(a, status, memory, prompt, generation, drafted, accepted, rounds, .{});
}

pub fn statsSnapshotFull(a: Allocator, status: api.Status, memory: ?api.Memory, prompt: u64, generation: u64, drafted: u64, accepted: u64, rounds: u64, detail: StatsDetail) Allocator.Error!Value {
    const o = try json.newObject(a);
    try o.put(a, "running", try json.intValue(a, status.running));
    try o.put(a, "waiting", try json.intValue(a, status.waiting));
    try o.put(a, "decode_tokens_per_second", .{ .float = status.decode_tokens_per_second });
    try o.put(a, "prefill_tokens_per_second", .{ .float = status.prefill_tokens_per_second });
    try o.put(a, "generation_tokens_running", try json.intValue(a, status.generation_tokens));
    try o.put(a, "prompt_tokens_total", try json.intValue(a, prompt));
    try o.put(a, "generation_tokens_total", try json.intValue(a, generation));
    try o.put(a, "mtp_drafted_total", try json.intValue(a, drafted));
    try o.put(a, "mtp_accepted_total", try json.intValue(a, accepted));
    try o.put(a, "decode_rounds_total", try json.intValue(a, rounds));
    const mem = try json.newObject(a);
    if (memory) |m| {
        try mem.put(a, "active", try json.intValue(a, m.active));
        try mem.put(a, "cache", try json.intValue(a, m.cache));
        try mem.put(a, "peak", try json.intValue(a, m.peak));
    }
    try o.put(a, "memory", .{ .object = mem });

    const server_obj = try json.newObject(a);
    try server_obj.put(a, "model", .{ .string = detail.model });
    try server_obj.put(a, "status", .{ .string = if (status.failed) "failed" else if (status.warming) "warming" else "ok" });
    try server_obj.put(a, "context_length", try json.intValue(a, detail.context_length));
    try server_obj.put(a, "max_batch_size", try json.intValue(a, detail.max_batch_size));
    try server_obj.put(a, "uptime_seconds", try json.intValue(a, detail.uptime_seconds));
    try server_obj.put(a, "open_connections", try json.intValue(a, detail.open_connections));
    try server_obj.put(a, "vision", .{ .bool = detail.vision });
    try server_obj.put(a, "thinking", .{ .bool = detail.thinking });
    try server_obj.put(a, "drafts", .{ .bool = detail.drafts });
    try o.put(a, "server", .{ .object = server_obj });

    const lane_count: usize = @max(@as(usize, detail.max_batch_size), detail.streams.len);
    const lanes_arr = try a.alloc(Value, lane_count);
    for (0..lane_count) |i| {
        const toks: u32 = if (i < detail.streams.len) detail.streams[i] else 0;
        const ratio: f64 = if (detail.context_length == 0) 0 else @min(1.0, @as(f64, @floatFromInt(toks)) / @as(f64, @floatFromInt(detail.context_length)));
        const lo = try json.newObject(a);
        try lo.put(a, "id", try json.intValue(a, i));
        try lo.put(a, "tokens", try json.intValue(a, toks));
        try lo.put(a, "ratio", .{ .float = ratio });
        try lo.put(a, "active", .{ .bool = i < detail.streams.len and toks > 0 });
        lanes_arr[i] = .{ .object = lo };
    }
    try o.put(a, "lanes", .{ .array = lanes_arr });

    const counters = try json.newObject(a);
    try counters.put(a, "prompt_cached_tokens_total", try json.intValue(a, detail.cached_prompt));
    try counters.put(a, "requests_completed", try json.intValue(a, detail.e2e.n));
    try counters.put(a, "client_disconnections_total", try json.intValue(a, detail.disconnects));
    if (status.preemptions) |p| {
        try counters.put(a, "preemptions_total", try json.intValue(a, p));
    } else {
        try counters.put(a, "preemptions_total", .null);
    }
    try o.put(a, "counters", .{ .object = counters });

    const latency = try json.newObject(a);
    try latency.put(a, "ttft", try histValue(a, detail.ttft));
    try latency.put(a, "tpot", try histValue(a, detail.tpot));
    try latency.put(a, "prefill", try histValue(a, detail.prefill));
    try latency.put(a, "decode", try histValue(a, detail.decode));
    try latency.put(a, "e2e", try histValue(a, detail.e2e));
    try o.put(a, "latency", .{ .object = latency });

    const recent_arr = try a.alloc(Value, detail.recent.len);
    for (detail.recent, 0..) |r, i| {
        const ro = try json.newObject(a);
        try ro.put(a, "seq", try json.intValue(a, r.seq));
        try ro.put(a, "finished_epoch_s", try json.intValue(a, r.finished_epoch_s));
        try ro.put(a, "prompt_tokens", try json.intValue(a, r.prompt_tokens));
        try ro.put(a, "cached_tokens", try json.intValue(a, r.cached_tokens));
        try ro.put(a, "generated_tokens", try json.intValue(a, r.generated_tokens));
        try ro.put(a, "ttft_s", .{ .float = r.ttft_s });
        try ro.put(a, "prefill_s", .{ .float = r.prefill_s });
        try ro.put(a, "decode_s", .{ .float = r.decode_s });
        try ro.put(a, "latency_s", .{ .float = r.latency_s });
        try ro.put(a, "drafted", try json.intValue(a, r.drafted));
        try ro.put(a, "accepted", try json.intValue(a, r.accepted));
        try ro.put(a, "rounds", try json.intValue(a, r.rounds));
        try ro.put(a, "reason", .{ .string = @tagName(r.reason) });
        recent_arr[i] = .{ .object = ro };
    }
    try o.put(a, "recent", .{ .array = recent_arr });
    return .{ .object = o };
}

const dashboard_page = @embedFile("dashboard.html");

test "stats snapshot exposes counters and omits unknown memory" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const value = try statsSnapshot(arena.allocator(), .{ .running = 1, .generation_tokens = 2 }, null, 3, 4, 5, 6, 7);
    const object = value.object;
    for ([_][]const u8{ "running", "waiting", "generation_tokens_running", "prompt_tokens_total", "generation_tokens_total", "mtp_drafted_total", "mtp_accepted_total", "decode_rounds_total", "memory", "server", "lanes", "counters", "latency", "recent" }) |key|
        try std.testing.expect(object.contains(key));
    try std.testing.expectEqual(@as(usize, 0), object.get("memory").?.object.count());
}

test "stats snapshot full exposes server metadata, lanes, latency percentiles, and recent requests" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var ttft: metrics_mod.Histogram = .{};
    ttft.observe(0.4);
    var e2e: metrics_mod.Histogram = .{};
    e2e.observe(1.5);
    const streams = [_]u32{ 4096, 16384 };
    const recent = [_]metrics_mod.RecentRequest{.{
        .seq = 1,
        .finished_epoch_s = 1700000123,
        .prompt_tokens = 4096,
        .cached_tokens = 2048,
        .generated_tokens = 128,
        .ttft_s = 0.4,
        .prefill_s = 0.38,
        .decode_s = 1.1,
        .latency_s = 1.5,
        .drafted = 90,
        .accepted = 72,
        .rounds = 32,
        .reason = .stop,
    }};
    const val = try statsSnapshotFull(arena.allocator(), .{ .running = 2, .waiting = 1, .generation_tokens = 512, .preemptions = 0 }, .{ .active = 100 << 30, .cache = 2 << 30, .peak = 104 << 30 }, 8192, 256, 180, 144, 64, .{
        .model = "DeepSeek V4.1 Flash",
        .context_length = 1046510,
        .max_batch_size = 8,
        .uptime_seconds = 3661,
        .open_connections = 3,
        .vision = true,
        .thinking = true,
        .drafts = true,
        .streams = &streams,
        .cached_prompt = 2048,
        .disconnects = 1,
        .ttft = ttft,
        .e2e = e2e,
        .recent = &recent,
    });
    const obj = val.object;
    try std.testing.expectEqualStrings("DeepSeek V4.1 Flash", obj.get("server").?.object.get("model").?.string);
    try std.testing.expectEqual(@as(usize, 8), obj.get("lanes").?.array.len);
    try std.testing.expect(obj.get("lanes").?.array[0].object.get("active").?.bool);
    try std.testing.expect(!obj.get("lanes").?.array[7].object.get("active").?.bool);
    try std.testing.expectEqual(@as(usize, 1), obj.get("recent").?.array.len);
    try std.testing.expectEqualStrings("stop", obj.get("recent").?.array[0].object.get("reason").?.string);
}
