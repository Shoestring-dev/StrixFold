//! Opt-in eager bulk collectives. The small-message proxy remains unchanged.
const std = @import("std");
const gpu = @import("gpu");
const nic = @import("rdma_nic.zig");
const queue_mod = @import("rdma_bulk_queue.zig");
const protocol = @import("rdma_bulk_core.zig");
const coll = @import("coll.zig");
const Fan = @import("fan.zig").Fan;
const clock = @import("tcp_wire.zig").monotonicNs;
const Trace = @import("prefill_trace.zig").Trace;
const abi = nic.vabi;
const Tiles = @import("rdma_bulk_tiles.zig").Tiles;
const Markers = @import("rdma_bulk_signal.zig").Markers;

const options = @import("rdma_bulk_settings.zig");
pub const Mode = options.Mode;
pub const Progress = options.Progress;
pub const Settings = options.Settings;

const memory = @import("rdma_bulk_memory.zig");
const Pinned = memory.Pinned;
const Hsa = memory.Hsa;
const DmabufMr = memory.DmabufMr;
const Region = memory.Region;

pub const Bulk = struct {
    gpa: std.mem.Allocator,
    d: *const gpu.Driver,
    settings: Settings,
    producer_poll: std.atomic.Value(usize) = .init(0),
    verbs: nic.Verbs,
    n: nic.Nic,
    control_tx: Pinned,
    control_rx: Pinned,
    core: protocol.Core,
    hsa: ?Hsa = null,
    reg_dmabuf: ?DmabufMr = null,
    regions: [128]Region = undefined,
    region_count: usize = 0,
    tx: ?Pinned = null,
    rx: ?Pinned = null,
    tx_mr: ?*abi.Mr = null,
    rx_mr: ?*abi.Mr = null,
    producer: gpu.Event,
    extra_producers: [queue_mod.max_slots - 1]?gpu.Event = @splat(null),
    markers: ?Markers = null,
    tiles: ?Tiles = null,
    uploaded: gpu.Event,
    ready: [protocol.max_chunks]gpu.Event,
    copy: gpu.Stream,
    upload_pending: bool = false,
    begun: ?Begun = null,
    sequence: u64 = 0,
    closed: bool = false,
    gpu_wait_ns: u64,
    trace: ?*Trace = null,
    gathers: u64 = 0,
    bytes: u64 = 0,
    copied_bytes: u64 = 0,
    registrations: u64 = 0,
    registration_ns: u64 = 0,
    end_ns: u64 = 0,
    producer_wait_ns: u64 = 0,
    gpu_wait_queries: u64 = 0,
    producer_pause_calls: u64 = 0,
    previous_upload_wait_ns: u64 = 0,
    progress_loop_ns: u64 = 0,
    worker: ?std.Thread = null,
    // Release/acquire commands keep begun main-owned and protocol/CQs worker-owned.
    worker_state: std.atomic.Value(u32) = .init(3), // 3 starting, 0 idle, 1 submitted, 2 completed
    worker_command: Begun = undefined,
    worker_error: std.atomic.Value(u32) = .init(0),
    device: c_int,
    notification: std.atomic.Value(u32) = .init(0),
    queue: queue_mod.Queue = undefined,
    tickets: [queue_mod.max_slots]Ticket = .{ .{}, .{}, .{} },
    ticket_next: u64 = 0,
    compat_ticket: ?u64 = null,
    const Ticket = struct { state: std.atomic.Value(u32) = .init(0), command: Begun = undefined, next_query_ns: u64 = 0 };
    const Begun = struct { tiles: usize = 0, ticket: u64 = 0, queued_ns: u64 = 0, tx_key: u32 = 0, rx_key: u32 = 0, stream: gpu.Stream, send: u64, recv: u64, bytes: usize, site: u32, chunk: usize, chunks: usize, trace_seq: u64 };

    pub fn open(gpa: std.mem.Allocator, ctx: *const gpu.Context, kit: *const gpu.Kit, settings: Settings, fan: *const Fan, rank: u32, epoch: [16]u8, device: []const u8, gid: u8, peer_fd: std.c.fd_t, gpu_wait_ns: u64, progress_ns: u64) !*Bulk {
        const d = ctx.d;
        // This data socket carries only liveness in bulk mode. Its legacy SO_BUSY_POLL=50
        // would run the TCP/NAPI busy loop inside every empty health peek, despite RDMA payloads.
        if (peer_fd >= 0) {
            const disabled: c_int = 0;
            if (std.c.setsockopt(peer_fd, std.c.SOL.SOCKET, std.os.linux.SO.BUSY_POLL, std.mem.asBytes(&disabled), @sizeOf(c_int)) != 0)
                return error.HealthSocketOption;
        }
        const b = try gpa.create(Bulk);
        errdefer gpa.destroy(b);
        var verbs = try nic.Verbs.open(null);
        errdefer verbs.close();
        var tx = try Pinned.init(d, settings.inflight * protocol.control_bytes);
        errdefer tx.deinit();
        var rx = try Pinned.init(d, protocol.receive_depth * protocol.control_bytes);
        errdefer rx.deinit();
        var n = try nic.Nic.openBulk(&verbs, device, gid, tx.host.bytes, rx.host.bytes, protocol.control_bytes);
        errdefer n.close();
        var copy = try gpu.Stream.init(d, true);
        errdefer copy.deinit();
        var event_handle: gpu.abi.Event = null;
        // The installed HIP header defines bit31 as a system-scope release on event record.
        try d.check(d.api.hipEventCreateWithFlags(&event_handle, gpu.abi.event_disable_timing | @as(c_uint, 0x80000000)), "hipEventCreateWithFlags(system release)");
        var producer: gpu.Event = .{ .d = d, .handle = event_handle };
        errdefer producer.deinit();
        var extra_producers: [queue_mod.max_slots - 1]?gpu.Event = @splat(null);
        errdefer for (&extra_producers) |*ep| if (ep.*) |*e| e.deinit();
        if (settings.inflight >= 2) {
            for (0..settings.inflight - 1) |k| {
                var ev: gpu.abi.Event = null;
                try d.check(d.api.hipEventCreateWithFlags(&ev, gpu.abi.event_disable_timing | @as(c_uint, 0x80000000)), "bulk extra system release event");
                extra_producers[k] = .{ .d = d, .handle = ev };
            }
        }
        var markers: ?Markers = null;
        errdefer if (markers) |*m| m.close();
        if (settings.producer_fence == .host_signal) markers = try Markers.init(d, kit);
        var tiles: ?Tiles = null;
        errdefer if (tiles) |*t| t.close();
        if (settings.producer_tiles > 1) tiles = try Tiles.init(d);
        var uploaded = try gpu.Event.init(d, false);
        errdefer uploaded.deinit();
        var ready: [protocol.max_chunks]gpu.Event = undefined;
        var made: usize = 0;
        errdefer for (ready[0..made]) |*e| e.deinit();
        for (&ready) |*e| {
            e.* = try gpu.Event.init(d, false);
            made += 1;
        }
        var hsa: ?Hsa = null;
        errdefer if (hsa) |*h| h.lib.close();
        const reg_dmabuf = if (settings.mode == .rdma_dmabuf) blk: {
            hsa = try Hsa.open();
            break :blk verbs.lib.lookup(DmabufMr, "ibv_reg_dmabuf_mr") orelse return error.NoDmabuf;
        } else null;
        b.* = .{ .gpa = gpa, .d = d, .device = ctx.device, .settings = settings, .producer_poll = .init(settings.producer_poll_us), .verbs = verbs, .n = n, .control_tx = tx, .control_rx = rx, .copy = copy, .producer = producer, .extra_producers = extra_producers, .uploaded = uploaded, .ready = ready, .gpu_wait_ns = gpu_wait_ns, .hsa = hsa, .reg_dmabuf = reg_dmabuf, .core = .{ .nic = &b.n, .control_tx = tx.host.bytes, .control_rx = rx.host.bytes, .epoch = epoch, .rank = rank, .window = settings.window, .signal_every = settings.signal_every, .peer_fd = peer_fd, .progress_ns = progress_ns, .arrival_ns = gpu_wait_ns + progress_ns } };
        b.queue = .{ .health = &b.core, .capacity = settings.inflight, .signal_every = settings.signal_every, .schedule = settings.schedule };
        b.markers = markers;
        b.tiles = tiles;
        if (markers != null) std.log.info("bulk_rdma producer_fence=host_signal coherent=1 retained_system_release_event=1 gpu_health_us=1000", .{});
        const peer = try nic.exchangeInfo(fan, b.n.info(protocol.receive_depth, protocol.control_bytes));
        try b.n.connect(peer);
        try nic.startBarrier(fan);
        std.log.info("bulk_rdma mode={s} chunk={d} window={d} rank={d} peer_health_us={d} tcp_busy_poll=0 progress={s} inflight={d} signal_every={d} schedule={s} producer_poll_us={d}", .{ @tagName(settings.mode), settings.chunk, settings.window, rank, protocol.peer_check_ns / std.time.ns_per_us, @tagName(settings.progress), settings.inflight, settings.signal_every, @tagName(settings.schedule), settings.producer_poll_us });
        if (settings.progress == .worker) {
            b.worker = try std.Thread.spawn(.{}, workerLoop, .{b});
            while (b.worker_state.load(.acquire) == 3) b.park(3);
            if (b.failure()) |e| {
                b.worker.?.join();
                b.worker = null;
                return e;
            }
            std.log.info("bulk_rdma persistent progress worker CPU={d}", .{settings.cpu});
        }
        return b;
    }

    fn wake(b: *Bulk) void {
        _ = std.os.linux.futex_3arg(&b.worker_state.raw, .{ .cmd = .WAKE, .private = true }, 1);
    }
    fn park(b: *Bulk, expected: u32) void {
        const timeout: std.os.linux.timespec = .{ .sec = 0, .nsec = 10 * std.time.ns_per_ms };
        _ = std.os.linux.futex_4arg(&b.worker_state.raw, .{ .cmd = .WAIT, .private = true }, expected, &timeout);
    }
    fn workerLoop(b: *Bulk) void {
        @import("tcp_proxy.zig").TcpProxy.pin(b.settings.cpu);
        b.d.check(b.d.api.hipSetDevice(b.device), "bulk worker hipSetDevice") catch |e| {
            b.setFailure(e);
            b.worker_state.store(2, .release);
            b.wake();
            return;
        };
        b.worker_state.store(0, .release);
        b.wake();
        if (b.settings.inflight >= 2) {
            @import("rdma_bulk_worker.zig").runQueue(b) catch |e| {
                b.setFailure(e);
                b.worker_state.store(2, .release);
                b.notify();
            };
            return;
        }
        while (!b.core.stop.load(.acquire)) {
            const state = b.worker_state.load(.acquire);
            if (state != 1) {
                b.park(state);
                continue;
            }
            b.execute(b.worker_command) catch |e| {
                b.setFailure(e);
            };
            b.worker_state.store(2, .release);
            b.wake();
        }
    }

    fn setFailure(b: *Bulk, cause: anyerror) void {
        _ = b.worker_error.cmpxchgStrong(0, @intFromError(cause), .acq_rel, .acquire);
    }
    /// Monotonic atomic errors remain safe to query while later command/completion states change.
    pub fn failure(b: *Bulk) ?anyerror {
        if (b.settings.progress != .worker) return null;
        const code = b.worker_error.load(.acquire);
        return if (code == 0) null else @errorFromInt(@as(@TypeOf(@intFromError(error.Aborted)), @intCast(code)));
    }

    // Producer-only sleeps require no locally READY gather; active CQ progress keeps polling.
    pub fn producerPoll(b: *Bulk) usize {
        return b.producer_poll.load(.acquire);
    }
    pub fn setProducerPoll(b: *Bulk, microseconds: usize) !void {
        if (microseconds > 100 or b.settings.progress != .worker) return error.BadSetting;
        if (b.producer_poll.swap(microseconds, .acq_rel) != microseconds) std.log.info("bulk_rdma_runtime_producer_poll microseconds={d}", .{microseconds});
    }
    pub fn pauseProducer(b: *Bulk) void {
        const microseconds = b.producerPoll();
        if (microseconds == 0) {
            std.atomic.spinLoopHint();
            return;
        }
        b.producer_pause_calls += 1;
        var ts: std.c.timespec = .{ .sec = 0, .nsec = @intCast(microseconds * std.time.ns_per_us) };
        _ = std.c.nanosleep(&ts, null);
    }

    pub fn notify(b: *Bulk) void {
        _ = b.notification.fetchAdd(1, .release);
        _ = std.os.linux.futex_3arg(&b.notification.raw, .{ .cmd = .WAKE, .private = true }, std.math.maxInt(u32));
    }
    pub fn parkNotification(b: *Bulk, expected: u32) void {
        const timeout: std.os.linux.timespec = .{ .sec = 0, .nsec = 10 * std.time.ns_per_ms };
        _ = std.os.linux.futex_4arg(&b.notification.raw, .{ .cmd = .WAIT, .private = true }, expected, &timeout);
    }
    pub fn producerAt(b: *Bulk, index: usize) gpu.Event {
        return if (index == 0) b.producer else b.extra_producers[index - 1].?;
    }
    pub fn producerComplete(b: *Bulk, index: usize, ticket: u64) !bool {
        if (b.markers) |*m| return m.done(index * 4, ticket, b.producerAt(index), &b.gpu_wait_queries);
        b.gpu_wait_queries += 1;
        return b.producerAt(index).done();
    }
    pub fn submit(b: *Bulk, stream: gpu.Stream, site: u32, send: u64, recv: u64, bytes: usize, trace_seq: u64) !u64 {
        return b.prepare(stream, site, send, recv, bytes, trace_seq, &.{});
    }
    pub fn prepare(b: *Bulk, stream: gpu.Stream, site: u32, send: u64, recv: u64, bytes: usize, trace_seq: u64, ends: []const usize) !u64 {
        if (b.failure()) |e| return e;
        if (b.settings.inflight < 2 or b.closed or bytes == 0 or bytes > std.math.maxInt(usize) / 2 or b.core.stop.load(.acquire)) return error.BadSetting;
        var index: ?usize = null;
        for (b.tickets[0..b.settings.inflight], 0..) |*t, i| {
            if (t.state.load(.acquire) == 0) {
                if (index == null) index = i;
            } else if (t.command.stream.handle != stream.handle or !coll.disjointGathers(t.command.send, t.command.recv, t.command.bytes, send, recv, bytes)) return error.BadSetting;
        }
        const i = index orelse return error.BadSetting;
        const tx_key = (try b.region(send, bytes)).mr.lkey;
        const dst = recv + @as(u64, 1 - b.core.rank) * bytes;
        const rx_key = (try b.region(dst, bytes)).mr.rkey;
        const own = recv + @as(u64, b.core.rank) * bytes;
        if (ends.len > 0) {
            try @import("rdma_bulk_tiles.zig").validateEnds(ends, bytes);
            if (own != send or b.tiles == null or ends.len > b.settings.producer_tiles) return error.BadSetting;
            try b.tiles.?.prepare(i, ends, stream);
        } else {
            if (own != send) try gpu.copyD2DAsync(b.d, stream.handle, own, send, bytes);
            try b.producerAt(i).record(stream);
        }
        const ch = protocol.chunksFor(bytes, b.settings.chunk);
        b.ticket_next += 1;
        if (ends.len == 0) if (b.markers) |*m| try m.record(i * 4, b.ticket_next, stream);
        const t = &b.tickets[i];
        t.next_query_ns = 0;
        t.command = .{ .tiles = ends.len, .ticket = b.ticket_next, .queued_ns = clock(), .tx_key = tx_key, .rx_key = rx_key, .stream = stream, .send = send, .recv = recv, .bytes = bytes, .site = site, .chunk = ch.chunk, .chunks = ch.n, .trace_seq = trace_seq };
        if (b.trace) |tr| {
            tr.record(.bulk_direct, trace_seq, site, bytes, 0);
            tr.record(.gpu_wait_begin, trace_seq, site, bytes, 0);
        }
        t.state.store(1, .release);
        b.notify();
        return t.command.ticket;
    }
    pub fn finish(b: *Bulk, ticket: u64, stream: gpu.Stream) !void {
        var index: ?usize = null;
        for (&b.tickets, 0..) |*t, i| if (t.state.load(.acquire) != 0 and t.command.ticket == ticket) {
            index = i;
        };
        const i = index orelse return error.BadSetting;
        const t = &b.tickets[i];
        const p = t.command;
        if (stream.handle != p.stream.handle) return error.BadSetting;
        const start = clock();
        if (b.trace) |tr| tr.record(.bulk_end_enter, p.trace_seq, p.site, p.bytes, 0);
        while (true) {
            const stamp = b.notification.load(.acquire);
            if (b.failure()) |e| return e;
            if (t.state.load(.acquire) == 3) break;
            if (b.core.stop.load(.acquire)) return error.Aborted;
            b.parkNotification(stamp);
        }
        if (b.failure()) |e| return e;
        t.state.store(0, .release);
        b.notify();
        b.end_ns += clock() -| start;
    }

    pub fn registerDevice(b: *Bulk, address: u64, bytes: usize) !void {
        const start = clock();
        if (b.settings.mode != .rdma_dmabuf or b.closed or bytes == 0 or b.region_count == b.regions.len) return error.BadSetting;
        for (b.regions[0..b.region_count]) |r| if (r.base == address and r.bytes == bytes) return;
        var fd: c_int = -1;
        var off: u64 = 0;
        const h = &b.hsa.?;
        if (h.export_buf(@ptrFromInt(address), bytes, &fd, &off) != 0) return error.NoDmabuf;
        errdefer _ = h.close_buf(fd);
        const mr = b.reg_dmabuf.?(b.n.pd, off, bytes, address, fd, abi.access_local_write | abi.access_remote_write) orelse return error.VerbsFailed;
        b.regions[b.region_count] = .{ .base = address, .bytes = bytes, .fd = fd, .mr = mr };
        b.region_count += 1;
        b.registrations += 1;
        b.registration_ns += clock() -| start;
    }

    fn region(b: *Bulk, address: u64, bytes: usize) !Region {
        for (b.regions[0..b.region_count]) |r| {
            if (address >= r.base and address - r.base <= r.bytes and bytes <= r.bytes - (address - r.base)) return r;
        }
        std.log.err("bulk_rdma unregistered communication span address={x} bytes={d}", .{ address, bytes });
        return error.UnregisteredCommunicationBuffer;
    }

    fn wait(b: *Bulk, event: gpu.Event) !void {
        const start = clock();
        while (true) {
            b.gpu_wait_queries += 1;
            if (try event.done()) break;
            if (b.core.stop.load(.acquire)) return error.Aborted;
            if (clock() -| start > b.gpu_wait_ns) return error.Timeout;
            try b.core.checkPeer(clock());
            b.pauseProducer();
        }
    }

    fn ensure(b: *Bulk, bytes: usize) !void {
        if (b.tx) |p| if (p.host.bytes.len >= bytes) return;
        const start = clock();
        if (b.upload_pending) {
            try b.wait(b.uploaded);
            b.upload_pending = false;
        }
        try b.copy.synchronizeFor(b.gpu_wait_ns);
        if (b.tx_mr) |mr| {
            _ = b.n.api.ibv_dereg_mr(mr);
            b.tx_mr = null;
        }
        if (b.rx_mr) |mr| {
            _ = b.n.api.ibv_dereg_mr(mr);
            b.rx_mr = null;
        }
        if (b.tx) |*p| {
            p.deinit();
            b.tx = null;
        }
        if (b.rx) |*p| {
            p.deinit();
            b.rx = null;
        }
        b.tx = try Pinned.init(b.d, bytes);
        b.rx = try Pinned.init(b.d, bytes);
        b.tx_mr = b.n.api.ibv_reg_mr(b.n.pd, b.tx.?.host.bytes.ptr, b.tx.?.host.bytes.len, abi.access_local_write) orelse return error.VerbsFailed;
        b.rx_mr = b.n.api.ibv_reg_mr(b.n.pd, b.rx.?.host.bytes.ptr, b.rx.?.host.bytes.len, abi.access_local_write | abi.access_remote_write) orelse return error.VerbsFailed;
        b.registrations += 2;
        b.registration_ns += clock() -| start;
    }

    pub fn begin(b: *Bulk, stream: gpu.Stream, site: u32, send: u64, recv: u64, bytes: usize, trace_seq: u64) !void {
        if (b.settings.inflight >= 2) {
            if (b.compat_ticket != null) return error.BadSetting;
            b.compat_ticket = try b.submit(stream, site, send, recv, bytes, trace_seq);
            return;
        }
        if (b.closed or b.begun != null or bytes == 0) return error.BadSetting;
        const ch = protocol.chunksFor(bytes, b.settings.chunk);
        if (b.settings.mode == .rdma_dma) {
            try b.ensure(bytes);
            try b.producer.record(stream);
            try b.copy.wait(b.producer);
            for (0..ch.n) |k| {
                const off = k * ch.chunk;
                const len = @min(ch.chunk, bytes - off);
                try b.d.check(b.d.api.hipMemcpyDtoHAsync(b.tx.?.host.bytes.ptr + off, gpu.abi.ptr(send + off), len, b.copy.handle), "bulk hipMemcpyDtoHAsync");
                try b.ready[k].record(b.copy);
            }
            const own = recv + @as(u64, b.core.rank) * bytes;
            if (own != send) try gpu.copyD2DAsync(b.d, b.copy.handle, own, send, bytes);
        } else {
            _ = try b.region(send, bytes);
            _ = try b.region(recv + @as(u64, 1 - b.core.rank) * bytes, bytes);
            const own = recv + @as(u64, b.core.rank) * bytes;
            if (own != send) try gpu.copyD2DAsync(b.d, stream.handle, own, send, bytes);
            try b.producer.record(stream);
        }
        b.begun = .{ .tx_key = if (b.settings.mode == .rdma_dmabuf) (try b.region(send, bytes)).mr.lkey else 0, .rx_key = if (b.settings.mode == .rdma_dmabuf) (try b.region(recv + @as(u64, 1 - b.core.rank) * bytes, bytes)).mr.rkey else 0, .stream = stream, .send = send, .recv = recv, .bytes = bytes, .site = site, .chunk = ch.chunk, .chunks = ch.n, .trace_seq = trace_seq };
        if (b.trace) |tr| tr.record(if (b.settings.mode == .rdma_dma) .bulk_stage_queued else .bulk_direct, trace_seq, site, bytes, 0);
        if (b.settings.progress == .worker) {
            if (b.failure()) |e| return e;
            if (b.worker_state.load(.acquire) != 0 or b.core.stop.load(.acquire)) return error.Aborted;
            b.worker_command = b.begun.?;
            b.worker_state.store(1, .release);
            b.wake();
        }
    }

    pub fn end(b: *Bulk, stream: gpu.Stream) !void {
        if (b.settings.inflight >= 2) {
            const ticket = b.compat_ticket orelse return error.BadSetting;
            b.compat_ticket = null;
            return b.finish(ticket, stream);
        }
        const p = b.begun orelse return error.BadSetting;
        b.begun = null;
        if (b.trace) |tr| tr.record(.bulk_end_enter, p.trace_seq, p.site, p.bytes, 0);
        if (stream.handle != p.stream.handle or b.closed) return error.BadSetting;
        if (b.settings.progress == .worker) {
            while (b.worker_state.load(.acquire) == 1) {
                if (b.core.stop.load(.acquire)) return error.Aborted;
                b.park(1);
            }
            if (b.failure()) |e| return e;
            if (b.worker_state.load(.acquire) != 2) return error.BadSetting;
            b.worker_state.store(0, .release);
            b.wake();
            return;
        }
        try b.execute(p);
    }

    fn execute(b: *Bulk, p: Begun) !void {
        const start = clock();
        const stream = p.stream;
        if (b.upload_pending) {
            const wait_start = clock();
            try b.wait(b.uploaded);
            b.previous_upload_wait_ns += clock() -| wait_start;
            b.upload_pending = false;
        }
        const direct = b.settings.mode == .rdma_dmabuf;
        if (direct) {
            const wait_start = clock();
            if (b.trace) |tr| tr.record(.gpu_wait_begin, p.trace_seq, p.site, p.bytes, 0);
            try b.wait(b.producer);
            b.producer_wait_ns += clock() -| wait_start;
            if (b.trace) |tr| tr.record(.gpu_ready_seen, p.trace_seq, p.site, p.bytes, 0);
        }
        const tx = if (direct) p.send else @intFromPtr(b.tx.?.host.bytes.ptr);
        const tx_key = if (direct) p.tx_key else b.tx_mr.?.lkey;
        const dst = p.recv + @as(u64, 1 - b.core.rank) * p.bytes;
        const rx = if (direct) dst else @intFromPtr(b.rx.?.host.bytes.ptr);
        const rx_key = if (direct) p.rx_key else b.rx_mr.?.rkey;
        b.sequence += 1;
        try b.core.begin(b.sequence, p.site, p.bytes, p.chunk, rx, rx_key);
        if (b.trace) |tr| tr.record(.bulk_ready_posted, p.trace_seq, p.site, p.bytes, 0);
        var ready: usize = if (direct) p.chunks else 0;
        var uploaded: u64 = 0;
        var last_ready = clock();
        const progress_start = last_ready;
        while (!b.core.done()) {
            if (!direct) while (ready < p.chunks and try b.ready[ready].done()) {
                ready += 1;
                last_ready = clock();
            };
            const old_next = b.core.next;
            const old_sent = b.core.sent;
            const old_received = b.core.received;
            const old_peer = b.core.peer != null;
            try b.core.progress(ready, tx, tx_key);
            if (b.trace) |tr| {
                if (!old_peer and b.core.peer != null) tr.record(.bulk_peer_ready, p.trace_seq, p.site, p.bytes, 0);
                for (old_next..b.core.next) |k| tr.record(.bulk_write_posted, p.trace_seq, p.site, @min(p.chunk, p.bytes - k * p.chunk), @intCast(k));
                for (0..p.chunks) |k| {
                    const bit = @as(u64, 1) << @as(u6, @intCast(k));
                    const len = @min(p.chunk, p.bytes - k * p.chunk);
                    if ((b.core.sent & ~old_sent) & bit != 0) tr.record(.bulk_send_done, p.trace_seq, p.site, len, @intCast(k));
                    if ((b.core.received & ~old_received) & bit != 0) tr.record(.bulk_recv_done, p.trace_seq, p.site, len, @intCast(k));
                }
            }
            if (!direct) {
                for (0..p.chunks) |k| {
                    const bit = @as(u64, 1) << @as(u6, @intCast(k));
                    if (b.core.received & bit != 0 and uploaded & bit == 0) {
                        const off = k * p.chunk;
                        const len = @min(p.chunk, p.bytes - off);
                        try gpu.uploadPinned(b.d, b.copy, dst + off, b.rx.?.host.bytes[off..][0..len]);
                        uploaded |= bit;
                    }
                }
                if (ready < p.chunks and clock() -| last_ready > b.gpu_wait_ns) return error.Timeout;
            }
            std.atomic.spinLoopHint();
        }
        b.progress_loop_ns += clock() -| progress_start;
        if (!direct) {
            try b.uploaded.record(b.copy);
            b.upload_pending = true;
            try stream.wait(b.uploaded);
            b.copied_bytes += 2 * p.bytes;
        }
        b.gathers += 1;
        b.bytes += p.bytes;
        b.end_ns += clock() -| start;
        if (b.trace) |tr| tr.record(.bulk_done, p.trace_seq, p.site, p.bytes, 0);
    }

    pub fn abort(b: *Bulk) void {
        b.core.stop.store(true, .release);
        b.wake();
        b.notify();
    }

    /// Called before the first communication allocation is freed, including initialization failure.
    pub fn quiesce(b: *Bulk) void {
        if (b.closed) return;
        b.abort();
        if (b.worker) |th| {
            th.join(); // CQ ownership ends before QP destruction, deregistration or GPU-buffer release.
            b.worker = null;
        }
        b.n.stopQp();
        b.copy.synchronizeFor(2 * std.time.ns_per_s) catch {
            std.log.err("bulk_rdma copy stream did not drain during shutdown", .{});
        };
        for (b.regions[0..b.region_count]) |r| {
            _ = b.n.api.ibv_dereg_mr(r.mr);
            _ = b.hsa.?.close_buf(r.fd);
        }
        b.region_count = 0;
        if (b.tx_mr) |mr| {
            _ = b.n.api.ibv_dereg_mr(mr);
            b.tx_mr = null;
        }
        if (b.rx_mr) |mr| {
            _ = b.n.api.ibv_dereg_mr(mr);
            b.rx_mr = null;
        }
        b.n.close();
        b.closed = true;
    }

    pub fn close(b: *Bulk) void {
        b.quiesce();
        if (b.markers) |*m| m.close();
        if (b.tiles) |*t| t.close();
        const idle = if (b.copy.synchronizeFor(2 * std.time.ns_per_s)) |_| true else |_| false;
        if (idle) {
            if (b.tx) |*p| p.deinit();
            if (b.rx) |*p| p.deinit();
        } // never free a pinned region still referenced by a GPU DMA
        b.producer.deinit();
        for (&b.extra_producers) |*ep| if (ep.*) |*e| e.deinit();
        b.uploaded.deinit();
        for (&b.ready) |*e| e.deinit();
        b.copy.deinit();
        b.control_tx.deinit();
        b.control_rx.deinit();
        if (b.hsa) |*h| h.lib.close();
        b.verbs.close();
        std.log.info("bulk_rdma_totals rank={d} mode={s} gathers={d} payload_bytes={d} copied_bytes={d} registrations={d}", .{ b.core.rank, @tagName(b.settings.mode), b.gathers, b.bytes, b.copied_bytes, b.registrations });
        // Progress-loop wall overlaps GPU work/copies and peer waiting. These are nested observations,
        // not mutually exclusive critical-path components, and must never be added to GPU trace durations.
        std.log.info("bulk_rdma_timing rank={d} end_ns={d} producer_wait_ns={d} previous_upload_wait_ns={d} progress_loop_ns={d} registration_ns={d} data_doorbells={d} peer_health_checks={d}", .{ b.core.rank, b.end_ns, b.producer_wait_ns, b.previous_upload_wait_ns, b.progress_loop_ns, b.registration_ns, b.core.doorbells, b.core.peer_checks });
        if (b.settings.inflight >= 2) std.log.info("bulk_rdma_queue doorbells={d} send_completions={d}", .{ b.queue.doorbells, b.queue.completions });
        std.log.info("bulk_rdma_producer_poll queries={d} pause_us={d} pause_calls={d}", .{ b.gpu_wait_queries, b.producerPoll(), b.producer_pause_calls });
        if (b.markers) |m| std.log.info("bulk_rdma_host_signal marker_queries={d} hip_health_queries={d}", .{ m.queries, b.gpu_wait_queries });
        const gpa = b.gpa;
        gpa.destroy(b);
    }
};

test {
    _ = @import("rdma_bulk_core.zig");
    _ = @import("rdma_bulk_test.zig");
}

test "background worker failure is monotonic across reusable command completion states" {
    var b: Bulk = undefined;
    b.settings = .{ .mode = .rdma_dmabuf, .progress = .worker, .inflight = 2 };
    b.worker_error = .init(0);
    b.worker_state = .init(1);
    try std.testing.expect(b.failure() == null);
    b.setFailure(error.Mismatch);
    try std.testing.expectEqual(error.Mismatch, b.failure().?);
    b.worker_state.store(0, .release);
    b.setFailure(error.Timeout);
    try std.testing.expectEqual(error.Mismatch, b.failure().?);
    b.worker_error = .init(0); // an independent successful one-ticket transport
    b.worker_state.store(2, .release);
    try std.testing.expect(b.failure() == null);
}
