//! rdma_proxy's verbs side: one RC queue pair per rank over the slab's slots, the trailer, the peer Info exchange.
const std = @import("std");
const verbs = @import("verbs");
const Fan = @import("fan.zig").Fan;

const c = std.c;
pub const vabi = verbs.abi;
pub const Verbs = verbs.Verbs;

pub const Error = error{ VerbsFailed, PostFailed, BadMtu, BadInfo, BadSetting, NoRdmaDevice, NoControlLink } || verbs.Error;

const recv_depth = 256; // receive requests kept posted: a write with immediate consumes one, one is re-posted per completion
const send_depth = 64; // one write in flight per gather; room for the flushes of a close
const cq_depth = 512;
const recv_sge_bytes = 64; // mlx5: a small SGE keeps a posted receive to one ring slot
pub const wc_recv_rdma_with_imm = 129; // IBV_WC_RECV_RDMA_WITH_IMM
pub const wc_recv = 128; // IBV_WC_RECV

/// A write-with-immediate completes as RECV_RDMA_WITH_IMM (129), or as RECV (128) on E810/irdma, with WITH_IMM set.
pub fn isImmRecv(opcode: c_int, wc_flags: c_uint) bool {
    return (opcode == wc_recv_rdma_with_imm or opcode == wc_recv) and (wc_flags & vabi.wc_with_imm) != 0;
}
const wc_wr_flush_err = 5; // IBV_WC_WR_FLUSH_ERR: this rank's QP left RTS (abort, close)
const wc_rem_inv_req_err = 9; // IBV_WC_REM_INV_REQ_ERR: the peer's QP is gone or in error
const wc_rem_op_err = 11;
const wc_retry_exc_err = 12; // IBV_WC_RETRY_EXC_ERR: no acknowledgement within the QP's retries
const wc_rnr_retry_exc_err = 13;
const wc_rem_abort_err = 22;
pub const default_gid_index: u8 = 3;

pub const trailer_bytes = 64;
pub const trailer_magic: u64 = 0x3141_4d44_525f_4654; // "TF_RDMA1"

/// The Mismatch check the TCP header carried (tcp_wire.zig Header), written after the payload at roundup(bytes, 64).
pub const Trailer = extern struct {
    magic: u64,
    epoch: [16]u8,
    q: u64,
    bytes: u64,
    site: u32,
    rank: u32,
    pad: [16]u8 = @splat(0),

    comptime {
        std.debug.assert(@sizeOf(Trailer) == trailer_bytes);
    }
};

/// Where a gather's trailer sits in its slot.
pub fn trailerAt(bytes: u64) u64 {
    return std.mem.alignForward(u64, bytes, 64);
}
/// How many bytes one write moves: the payload rounded up, then the trailer.
pub fn wireLen(bytes: u64) u64 {
    return trailerAt(bytes) + trailer_bytes;
}
/// The largest gather a slot of `slot_bytes` carries over the QP (larger ones go to tcp_host).
pub fn capacity(slot_bytes: u64) u64 {
    return slot_bytes - trailer_bytes;
}

/// What the peer's QP toward this rank needs and where this rank's receive slots are; sent over the control link.
pub const Info = extern struct {
    magic: u32 = info_magic,
    qpn: u32,
    psn: u32,
    rkey: u32,
    gid: [16]u8,
    active_mtu: c_int,
    nslot: u32,
    rx_base: u64,
    rx_len: u64,
    slot_bytes: u64,
};
const info_magic: u32 = 0x3152_4651; // "QFR1"

/// TF_RDMA_QP_TIMEOUT (default 14): the RC local ACK timeout exponent, 4.096 us x 2^n per attempt, 8 attempts.
pub fn qpTimeout() error{BadSetting}!u8 {
    const v = c.getenv("TF_RDMA_QP_TIMEOUT") orelse return 14;
    const n = std.fmt.parseInt(u8, std.mem.span(v), 10) catch return error.BadSetting;
    return if (n > 31) error.BadSetting else n;
}

pub fn pathMtu(local: c_int, remote: c_int) error{BadMtu}!c_int {
    if (local < 1 or local > 5 or remote < 1 or remote > 5) return error.BadMtu;
    return @min(local, remote);
}

pub fn parseGidIndex(text: ?[]const u8) error{BadSetting}!u8 {
    const value = text orelse return default_gid_index;
    if (value.len == 0) return error.BadSetting;
    for (value) |ch| if (ch < '0' or ch > '9') return error.BadSetting;
    return std.fmt.parseInt(u8, value, 10) catch error.BadSetting;
}

/// The immediate a write carries: the gather's low 32 bits in network order (the CUDA ring's convention).
pub fn immediate(q: u64) u32 {
    return std.mem.nativeToBig(u32, @truncate(q));
}

/// A completion status as the proxy's failure code: 1 PeerLost for the statuses a gone or flushed peer gives, else 5.
pub fn statusCode(status: c_int) u32 {
    return switch (status) {
        wc_wr_flush_err, wc_rem_inv_req_err, wc_rem_op_err, wc_retry_exc_err, wc_rnr_retry_exc_err, wc_rem_abort_err => 1,
        else => 5,
    };
}

/// One RC queue pair on one device over a slab's TX and RX slots (rdma.zig's setup, one peer, two CQs).
pub const Nic = struct {
    /// the verbs entry points by value (the Verbs that resolved them outlives the Nic; this copy outlives any frame)
    api: verbs.Api,
    ctx: *vabi.Context,
    pd: *vabi.Pd,
    cq_send: *vabi.Cq,
    cq_recv: *vabi.Cq,
    mr_tx: *vabi.Mr,
    mr_rx: *vabi.Mr,
    qp: *vabi.Qp,
    gid: [16]u8,
    gid_index: u8,
    active_mtu: c_int,
    psn: u32,
    rx_base: u64,
    rx_len: u64,
    recv_stride: u32 = 0,
    qp_alive: bool = true,
    name: [64]u8 = @splat(0),

    /// Context, PD, two CQs, two MRs (TX local write; RX local and remote write), the QP in INIT, receives posted.
    pub fn open(v: *const Verbs, name: []const u8, gid_index: u8, tx: []u8, rx: []u8) Error!Nic {
        return openImpl(v, name, gid_index, tx, rx, 0);
    }

    /// Bulk SEND metadata needs a distinct receive buffer for every outstanding receive credit.
    pub fn openBulk(v: *const Verbs, name: []const u8, gid_index: u8, tx: []u8, rx: []u8, stride: u32) Error!Nic {
        if (stride < 128 or rx.len < recv_depth * stride) return error.BadSetting;
        return openImpl(v, name, gid_index, tx, rx, stride);
    }

    fn openImpl(v: *const Verbs, name: []const u8, gid_index: u8, tx: []u8, rx: []u8, stride: u32) Error!Nic {
        const api = v.api;
        const ctx = try v.openDevice(name);
        errdefer _ = api.ibv_close_device(ctx);
        const port = try v.port(ctx, 1);
        if (port.state != vabi.port_active) {
            std.log.err("collectives: rdma device {s} port 1 is not active (state {d})", .{ name, port.state });
            return error.VerbsFailed;
        }
        const active_mtu = try pathMtu(port.active_mtu, port.active_mtu);
        const pd = api.ibv_alloc_pd(ctx) orelse return error.VerbsFailed;
        errdefer _ = api.ibv_dealloc_pd(pd);
        const cq_send = api.ibv_create_cq(ctx, cq_depth, null, null, 0) orelse return error.VerbsFailed;
        errdefer _ = api.ibv_destroy_cq(cq_send);
        const cq_recv = api.ibv_create_cq(ctx, cq_depth, null, null, 0) orelse return error.VerbsFailed;
        errdefer _ = api.ibv_destroy_cq(cq_recv);
        const mr_tx = api.ibv_reg_mr(pd, tx.ptr, tx.len, vabi.access_local_write) orelse {
            std.log.err("collectives: ibv_reg_mr over the {d}-byte TX slots failed (errno {d}; memlock?)", .{ tx.len, std.c._errno().* });
            return error.VerbsFailed;
        };
        errdefer _ = api.ibv_dereg_mr(mr_tx);
        const mr_rx = api.ibv_reg_mr(pd, rx.ptr, rx.len, vabi.access_local_write | vabi.access_remote_write) orelse {
            std.log.err("collectives: ibv_reg_mr over the {d}-byte RX slots failed (errno {d}; memlock?)", .{ rx.len, std.c._errno().* });
            return error.VerbsFailed;
        };
        errdefer _ = api.ibv_dereg_mr(mr_rx);
        const gid = try v.gid(ctx, 1, gid_index);
        var init: vabi.QpInitAttr = .{ .send_cq = cq_send, .recv_cq = cq_recv, .cap = .{ .max_send_wr = send_depth, .max_recv_wr = recv_depth, .max_send_sge = 1, .max_recv_sge = 1, .max_inline_data = 0 }, .qp_type = vabi.qpt_rc };
        const qp = api.ibv_create_qp(pd, &init) orelse return error.VerbsFailed;
        errdefer _ = api.ibv_destroy_qp(qp);
        var a: vabi.QpAttr = .{ .qp_state = vabi.qps_init, .port_num = 1, .qp_access_flags = vabi.access_local_write | vabi.access_remote_write };
        const m = vabi.mask;
        if (api.ibv_modify_qp(qp, &a, m.state | m.pkey_index | m.port | m.access_flags) != 0) return error.VerbsFailed;
        var n: Nic = .{ .api = api, .ctx = ctx, .pd = pd, .cq_send = cq_send, .cq_recv = cq_recv, .mr_tx = mr_tx, .mr_rx = mr_rx, .qp = qp, .gid = gid.raw, .gid_index = gid_index, .active_mtu = active_mtu, .psn = (qp.qp_num *% 2654435761) & 0xFF_FFFF, .rx_base = @intFromPtr(rx.ptr), .rx_len = rx.len };
        n.recv_stride = stride;
        @memcpy(n.name[0..@min(name.len, 63)], name[0..@min(name.len, 63)]);
        for (0..recv_depth) |i| try n.postRecvId(if (stride == 0) 0 else i);
        return n;
    }

    pub fn close(n: *Nic) void {
        const api = n.api;
        if (n.qp_alive) _ = api.ibv_destroy_qp(n.qp);
        _ = api.ibv_dereg_mr(n.mr_rx);
        _ = api.ibv_dereg_mr(n.mr_tx);
        _ = api.ibv_destroy_cq(n.cq_recv);
        _ = api.ibv_destroy_cq(n.cq_send);
        _ = api.ibv_dealloc_pd(n.pd);
        _ = api.ibv_close_device(n.ctx);
    }

    pub fn info(n: *const Nic, nslot: u32, slot_bytes: u64) Info {
        return .{ .qpn = n.qp.qp_num, .psn = n.psn, .rkey = n.mr_rx.rkey, .gid = n.gid, .active_mtu = n.active_mtu, .nslot = nslot, .rx_base = n.rx_base, .rx_len = n.rx_len, .slot_bytes = slot_bytes };
    }

    /// INIT -> RTR -> RTS toward the peer's QP: the smaller path MTU, GRH traffic class 0, retry_cnt 7, rnr_retry 6.
    pub fn connect(n: *Nic, peer: Info) Error!void {
        const api = n.api;
        const m = vabi.mask;
        var a: vabi.QpAttr = .{ .qp_state = vabi.qps_rtr, .path_mtu = try pathMtu(n.active_mtu, peer.active_mtu), .dest_qp_num = peer.qpn, .rq_psn = peer.psn, .max_dest_rd_atomic = 1, .min_rnr_timer = 12 };
        a.ah_attr = .{ .grh = .{ .dgid = .{ .raw = peer.gid }, .sgid_index = n.gid_index, .hop_limit = 64, .traffic_class = 0 }, .is_global = 1, .port_num = 1 };
        if (api.ibv_modify_qp(n.qp, &a, m.state | m.av | m.path_mtu | m.dest_qpn | m.rq_psn | m.max_dest_rd_atomic | m.min_rnr_timer) != 0) return error.VerbsFailed;
        a = .{ .qp_state = vabi.qps_rts, .timeout = try qpTimeout(), .retry_cnt = 7, .rnr_retry = 6, .sq_psn = n.psn, .max_rd_atomic = 1 };
        if (api.ibv_modify_qp(n.qp, &a, m.state | m.timeout | m.retry_cnt | m.rnr_retry | m.sq_psn | m.max_qp_rd_atomic) != 0) return error.VerbsFailed;
    }

    /// Every posted work request completes with a flush error and nothing new is accepted (abort, close).
    pub fn toErr(n: *Nic) void {
        if (!n.qp_alive) return;
        var a: vabi.QpAttr = .{ .qp_state = vabi.qps_err };
        _ = n.api.ibv_modify_qp(n.qp, &a, vabi.mask.state);
    }

    /// Data MRs must be deregistered after the QP stops and before its PD is released.
    pub fn stopQp(n: *Nic) void {
        if (!n.qp_alive) return;
        n.toErr();
        _ = n.api.ibv_destroy_qp(n.qp);
        n.qp_alive = false;
    }

    pub fn statusText(n: *const Nic, status: c_int) []const u8 {
        return std.mem.span(n.api.ibv_wc_status_str(status));
    }

    pub fn postRecv(n: *Nic) Error!void {
        return n.postRecvId(0);
    }

    pub fn postRecvId(n: *Nic, id: u64) Error!void {
        if (id >= recv_depth) return error.BadSetting;
        var sge: vabi.Sge = .{ .addr = n.rx_base + id * n.recv_stride, .length = if (n.recv_stride == 0) recv_sge_bytes else n.recv_stride, .lkey = n.mr_rx.lkey };
        var wr: vabi.RecvWr = .{ .wr_id = id, .sg_list = @ptrCast(&sge), .num_sge = 1 };
        var bad: ?*vabi.RecvWr = null;
        if (n.ctx.ops.post_recv(n.qp, &wr, &bad) != 0) return error.PostFailed;
    }

    /// One signaled write with immediate of `local` (in the TX MR) to `remote` under `rkey`; wr_id and imm carry q.
    pub fn postWrite(n: *Nic, local: []const u8, remote: u64, rkey: u32, q: u64) Error!void {
        return n.postWriteKeys(@intFromPtr(local.ptr), local.len, n.mr_tx.lkey, remote, rkey, q, immediate(q));
    }

    pub fn postWriteKeys(n: *Nic, address: u64, len: usize, lkey: u32, remote: u64, rkey: u32, id: u64, imm: u32) Error!void {
        var sge: vabi.Sge = .{ .addr = address, .length = @intCast(len), .lkey = lkey };
        var wr: vabi.SendWr = .{ .wr_id = id, .sg_list = @ptrCast(&sge), .num_sge = 1, .opcode = vabi.wr_rdma_write_imm, .send_flags = vabi.send_signaled, .imm_data = imm, .remote_addr = remote, .rkey = rkey };
        var bad: ?*vabi.SendWr = null;
        if (n.ctx.ops.post_send(n.qp, &wr, &bad) != 0) return error.PostFailed;
    }

    pub const Write = struct { address: u64, len: u32, lkey: u32, remote: u64, rkey: u32, id: u64, imm: u32, signaled: bool = true };

    /// One verbs submission/doorbell for the bulk window; caller owns ordered completion retirement.
    /// A partially accepted list is a terminal error; callers must quiesce the QP before freeing its MRs.
    pub fn postWrites(n: *Nic, writes: []const Write) Error!void {
        if (writes.len == 0 or writes.len > 8) return error.BadSetting;
        var sges: [8]vabi.Sge = undefined;
        var wrs: [8]vabi.SendWr = undefined;
        for (writes, 0..) |w, i| {
            sges[i] = .{ .addr = w.address, .length = w.len, .lkey = w.lkey };
            wrs[i] = .{ .wr_id = w.id, .next = if (i + 1 < writes.len) &wrs[i + 1] else null, .sg_list = @ptrCast(&sges[i]), .num_sge = 1, .opcode = vabi.wr_rdma_write_imm, .send_flags = if (w.signaled) vabi.send_signaled else 0, .imm_data = w.imm, .remote_addr = w.remote, .rkey = w.rkey };
        }
        var bad: ?*vabi.SendWr = null;
        if (n.ctx.ops.post_send(n.qp, &wrs[0], &bad) != 0) return error.PostFailed;
    }

    pub fn postControl(n: *Nic, len: usize, id: u64) Error!void {
        return n.postControlAt(0, len, id);
    }
    pub fn postControlAt(n: *Nic, offset: usize, len: usize, id: u64) Error!void {
        if (offset > n.mr_tx.length or len > n.mr_tx.length - offset) return error.BadSetting;
        var sge: vabi.Sge = .{ .addr = @intFromPtr(n.mr_tx.addr.?) + offset, .length = @intCast(len), .lkey = n.mr_tx.lkey };
        var wr: vabi.SendWr = .{ .wr_id = id, .sg_list = @ptrCast(&sge), .num_sge = 1, .opcode = vabi.wr_send, .send_flags = vabi.send_signaled };
        var bad: ?*vabi.SendWr = null;
        if (n.ctx.ops.post_send(n.qp, &wr, &bad) != 0) return error.PostFailed;
    }

    pub fn poll(n: *Nic, cq: *vabi.Cq, wc: []vabi.Wc) c_int {
        return n.ctx.ops.poll_cq(cq, @intCast(wc.len), wc.ptr);
    }
};

extern "c" fn access(path: [*:0]const u8, mode: c_int) c_int;

/// How many rails (one QP each, one device and cable each) a rank runs, from the settings that name them.
pub const RailPlan = union(enum) {
    one,
    two,
    refused: []const u8,
};

/// One rail (the default) needs none of the three settings; two rails need all three: TF_TP_STRIPE (the second cable's
/// address, rank 0's), TF_COLL_PROXY_STRIPE_KIB > 0 (the split threshold) and TF_RDMA_DEVICES2 (the second devices).
pub fn railPlan(tp_stripe: bool, stripe_kib: u64, devices2: bool) RailPlan {
    const n: u8 = @as(u8, @intFromBool(tp_stripe)) + @intFromBool(stripe_kib != 0) + @intFromBool(devices2);
    if (n == 0) return .one;
    if (n == 3) return .two;
    if (stripe_kib == 0) return .{ .refused = "a second rail needs TF_COLL_PROXY_STRIPE_KIB > 0 (the split threshold); with it 0 nothing would use the second QP" };
    if (!tp_stripe) return .{ .refused = "a second rail needs TF_TP_STRIPE (rank 0's address on the second cable)" };
    if (!devices2) return .{ .refused = "a second rail needs TF_RDMA_DEVICES2 (the second device of each rank)" };
    return .{ .refused = "rail settings differ" };
}

pub const max_rails = 2;

/// A gather's wire bytes (payload rounded up, then the trailer) cut for two rails: the first rail's part is half,
/// rounded up to 64 (tcp_proxy's splitAt); the second rail's part is the rest and carries the trailer.
pub fn splitWire(len: u64) struct { first: u64, second: u64 } {
    const first = @min(len, std.mem.alignForward(u64, len / 2, 64));
    return .{ .first = first, .second = len - first };
}

/// A comma list of device names: the one name for both ranks, or rank's own; null when it names none for `rank`.
pub fn pickDevice(text: []const u8, buf: *[64]u8, rank: u32) ?[]const u8 {
    var it = std.mem.tokenizeAny(u8, text, ",+ ");
    var first: ?[]const u8 = null;
    var pick: ?[]const u8 = null;
    var n: usize = 0;
    while (it.next()) |p| : (n += 1) {
        if (n == 0) first = p;
        if (n == rank) pick = p;
    }
    const name = (if (n == 1) first else pick) orelse return null;
    if (name.len >= buf.len) return null;
    @memcpy(buf[0..name.len], name);
    return buf[0..name.len];
}

/// The second rail's device of this rank: TF_RDMA_DEVICES2, a list in the same form (no other way to name it).
pub fn deviceName2(buf: *[64]u8, rank: u32) Error![]const u8 {
    const val = c.getenv("TF_RDMA_DEVICES2") orelse {
        std.log.err("collectives: the second rail needs TF_RDMA_DEVICES2", .{});
        return error.BadSetting;
    };
    const text = std.mem.span(val);
    return pickDevice(text, buf, rank) orelse {
        std.log.err("collectives: TF_RDMA_DEVICES2={s} names no device for rank {d}", .{ text, rank });
        return error.BadSetting;
    };
}

/// This rank's device: TF_RDMA_DEVICES (one name, or one per rank), else TF_RDMA_IFNAME's ibdev, else the only one.
pub fn deviceName(v: *const Verbs, buf: *[64]u8, rank: u32) Error![]const u8 {
    if (c.getenv("TF_RDMA_DEVICES")) |val| {
        const text = std.mem.span(val);
        return pickDevice(text, buf, rank) orelse {
            std.log.err("collectives: TF_RDMA_DEVICES={s} names no device for rank {d}", .{ text, rank });
            return error.BadSetting;
        };
    }
    var names: std.Io.Writer.Allocating = .init(std.heap.page_allocator);
    defer names.deinit();
    _ = v.deviceNames(&names.writer) catch return error.NoRdmaDevice;
    const ifname: ?[]const u8 = if (c.getenv("TF_RDMA_IFNAME")) |val| std.mem.span(val) else null;
    var it = std.mem.tokenizeScalar(u8, names.written(), '\n');
    var only: ?[]const u8 = null;
    var count: usize = 0;
    while (it.next()) |name| {
        count += 1;
        only = name;
        if (ifname) |ifn| {
            var path: [256]u8 = undefined;
            const p = std.fmt.bufPrint(&path, "/sys/class/infiniband/{s}/device/net/{s}\x00", .{ name, ifn }) catch continue;
            if (access(@ptrCast(p.ptr), 0) == 0) {
                if (name.len >= buf.len) return error.BadSetting;
                @memcpy(buf[0..name.len], name);
                return buf[0..name.len];
            }
        }
    }
    if (ifname) |ifn| {
        std.log.err("collectives: no rdma device carries interface {s} (TF_RDMA_IFNAME) among: {s}", .{ ifn, names.written() });
        return error.NoRdmaDevice;
    }
    if (count == 1) {
        const name = only.?;
        if (name.len >= buf.len) return error.BadSetting;
        @memcpy(buf[0..name.len], name);
        return buf[0..name.len];
    }
    std.log.err("collectives: {d} rdma devices and neither TF_RDMA_DEVICES nor TF_RDMA_IFNAME set: {s}", .{ count, names.written() });
    return error.NoRdmaDevice;
}

/// The two ranks' Infos over the control link (both send first), checked for magic, size, slot count, size and length.
pub fn exchangeInfo(fan: *const Fan, mine: Info) !Info {
    var theirs: [1]Info = undefined;
    try exchangeInfos(fan, &.{mine}, &theirs);
    return theirs[0];
}

/// The frame a rank sends: its rails' Infos back to back (one rail: the one Info, as before).
pub fn encodeInfos(buf: []u8, mine: []const Info) []const u8 {
    const n = mine.len * @sizeOf(Info);
    @memcpy(buf[0..n], std.mem.sliceAsBytes(mine));
    return buf[0..n];
}

/// Checks the peer's frame against this rank's Infos, rail by rail, and fills `theirs`. BadInfo: not a whole number of
/// Infos or a wrong magic; RailsDiffer: a different number of rails; Mismatch: slot geometry; BadMtu from pathMtu.
pub fn decodeInfos(got: []const u8, mine: []const Info, theirs: []Info) (Error || error{ RailsDiffer, Mismatch })!void {
    if (got.len == 0 or got.len % @sizeOf(Info) != 0) return error.BadInfo;
    if (got.len != mine.len * @sizeOf(Info)) return error.RailsDiffer;
    for (mine, theirs, 0..) |m, *t, i| {
        @memcpy(std.mem.asBytes(t), got[i * @sizeOf(Info) ..][0..@sizeOf(Info)]);
        if (t.magic != info_magic) return error.BadInfo;
        if (t.nslot != m.nslot or t.slot_bytes != m.slot_bytes or t.rx_len != m.rx_len) return error.Mismatch;
        _ = try pathMtu(m.active_mtu, t.active_mtu);
    }
}

/// Every rail's Info over the control link (both ranks send first), checked as decodeInfos does; refusals are logged.
pub fn exchangeInfos(fan: *const Fan, mine: []const Info, theirs: []Info) !void {
    const link = fan.links[0] orelse return error.NoControlLink;
    var out: [max_rails * @sizeOf(Info)]u8 = undefined;
    try link.send(encodeInfos(&out, mine));
    var buf: [256]u8 = undefined;
    const got = try link.recv(&buf);
    decodeInfos(got, mine, theirs) catch |e| {
        switch (e) {
            error.RailsDiffer => std.log.err("collectives handshake refused: this rank runs {d} rail(s) (one QP each), the peer sent {d} Info(s)", .{ mine.len, got.len / @sizeOf(Info) }),
            error.Mismatch => for (mine, theirs, 0..) |m, t, i| {
                if (t.nslot != m.nslot or t.slot_bytes != m.slot_bytes or t.rx_len != m.rx_len)
                    std.log.err("collectives handshake refused (rail {d}): this rank has {d} slots of {d} bytes ({d}-byte receive region), the peer {d} of {d} ({d})", .{ i + 1, m.nslot, m.slot_bytes, m.rx_len, t.nslot, t.slot_bytes, t.rx_len });
            },
            else => {},
        }
        return e;
    };
}

/// A second small frame each once every QP is in RTS: neither rank writes before the peer can receive.
pub fn startBarrier(fan: *const Fan) !void {
    const link = fan.links[0] orelse return error.NoControlLink;
    try link.send("rts");
    var buf: [16]u8 = undefined;
    const got = try link.recv(&buf);
    if (!std.mem.eql(u8, got, "rts")) return error.BadInfo;
}
