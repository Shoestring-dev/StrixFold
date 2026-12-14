//! The single owner of queued GPU producer fences and bulk CQ progress.
const std = @import("std");
const clock = @import("tcp_wire.zig").monotonicNs;
const max_slots = @import("rdma_bulk_queue.zig").max_slots;

pub fn runQueue(b: anytype) !void {
    const Snapshot = struct { next: usize, sent: u64, received: u64, peer: bool };
    var busy_since: u64 = 0;
    defer if (busy_since != 0) {
        b.progress_loop_ns += clock() -| busy_since;
    };
    while (!b.core.stop.load(.acquire)) {
        const stamp = b.notification.load(.acquire);
        var active = false;
        var producer_waiting = false;
        const producer_poll_us = b.producerPoll();
        // Start producers in full-generation order, independent of the rotating local slot.
        for (0..b.settings.inflight) |_| {
            var next: ?usize = null;
            for (&b.tickets, 0..) |*t, i| if (t.state.load(.acquire) == 1) {
                if (next == null or t.command.ticket < b.tickets[next.?].command.ticket) next = i;
            };
            const i = next orelse break;
            active = true;
            const p = b.tickets[i].command;
            if (producer_poll_us != 0) {
                const now = clock();
                if (now < b.tickets[i].next_query_ns) {
                    producer_waiting = true;
                    break; // only the event query waits; CQs below are still polled now
                }
                b.tickets[i].next_query_ns = now + producer_poll_us * std.time.ns_per_us;
            }
            const producer_ready = if (p.tiles > 0) try b.tiles.?.reuse[i].done() else try b.producerComplete(i, p.ticket);
            if (!producer_ready) {
                producer_waiting = true;
                if (clock() -| p.queued_ns > b.gpu_wait_ns) return error.Timeout;
                break;
            }
            if (p.tiles == 0) {
                b.producer_wait_ns += clock() -| p.queued_ns;
                if (b.trace) |tr| tr.record(.gpu_ready_seen, p.trace_seq, p.site, p.bytes, 0);
            }
            try b.queue.start(i, p.ticket, p.site, p.bytes, p.chunk, p.recv + @as(u64, 1 - b.core.rank) * p.bytes, p.rx_key, p.send, p.tx_key);
            if (b.trace) |tr| tr.record(.bulk_ready_posted, p.trace_seq, p.site, p.bytes, 0);
            if (p.tiles > 0) b.queue.slots[i].ready_chunks = 0;
            b.tickets[i].state.store(2, .release);
        }
        // CQ progress stays live while a producer has only exposed a byte prefix.
        for (&b.tickets, 0..) |*t, i| if (t.state.load(.acquire) == 2 and t.command.tiles > 0) {
            const p = t.command;
            const tiles = &b.tiles.?;
            if (tiles.observed[i] == p.tiles) continue;
            const now = clock();
            if (now -| p.queued_ns > b.gpu_wait_ns) return error.Timeout;
            if (now < t.next_query_ns) continue;
            t.next_query_ns = now + producer_poll_us * std.time.ns_per_us;
            if (try tiles.advance(b, i)) {
                b.producer_wait_ns += clock() -| p.queued_ns;
                if (b.trace) |tr| tr.record(.gpu_ready_seen, p.trace_seq, p.site, p.bytes, 0);
            }
        };
        var before: [max_slots]Snapshot = undefined;
        if (b.trace != null) for (b.queue.slots, 0..) |s, i| {
            before[i] = .{ .next = s.next, .sent = s.sent, .received = s.received, .peer = s.peer != null };
        };
        for (&b.tickets) |*t| if (t.state.load(.acquire) == 2) {
            active = true;
        };
        if (!active) {
            if (busy_since != 0) {
                b.progress_loop_ns += clock() -| busy_since;
                busy_since = 0;
            }
            b.parkNotification(stamp);
            continue;
        }
        if (busy_since == 0) busy_since = clock();
        try b.queue.progress();
        for (&b.tickets, 0..) |*t, i| if (t.state.load(.acquire) == 2) {
            const p = t.command;
            const s = &b.queue.slots[i];
            if (b.trace) |tr| {
                if (!before[i].peer and s.peer != null) tr.record(.bulk_peer_ready, p.trace_seq, p.site, p.bytes, 0);
                for (before[i].next..s.next) |k| tr.record(.bulk_write_posted, p.trace_seq, p.site, @min(p.chunk, p.bytes - k * p.chunk), @intCast(k));
                for (0..p.chunks) |k| {
                    const bit = @as(u64, 1) << @as(u6, @intCast(k));
                    const len = @min(p.chunk, p.bytes - k * p.chunk);
                    if ((s.sent & ~before[i].sent) & bit != 0) tr.record(.bulk_send_done, p.trace_seq, p.site, len, @intCast(k));
                    if ((s.received & ~before[i].received) & bit != 0) tr.record(.bulk_recv_done, p.trace_seq, p.site, len, @intCast(k));
                }
            }
            if (s.done()) {
                try b.queue.release(i);
                b.gathers += 1;
                b.bytes += p.bytes;
                if (b.trace) |tr| tr.record(.bulk_done, p.trace_seq, p.site, p.bytes, 0);
                t.state.store(3, .release); // consumer may now launch, allocation remains owned until finish
                b.notify();
            }
        };
        var locally_ready = false;
        for (b.queue.slots) |slot| locally_ready = locally_ready or slot.active;
        if (producer_waiting and !locally_ready) b.pauseProducer() else std.atomic.spinLoopHint();
    }
}
