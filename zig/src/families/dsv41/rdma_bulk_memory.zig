//! Existing pinned host and DMA-BUF registration helpers.
const std = @import("std");
const gpu = @import("gpu");
const abi = @import("rdma_nic.zig").vabi;

pub const Pinned = struct {
    backing: []u8,
    host: gpu.HostBuffer,
    pub fn init(d: *const gpu.Driver, bytes: usize) !Pinned {
        const mem = try std.heap.page_allocator.alloc(u8, std.mem.alignForward(usize, bytes, 4096));
        errdefer std.heap.page_allocator.free(mem);
        const host = try gpu.HostBuffer.register(d, @alignCast(mem));
        return .{ .backing = mem, .host = host };
    }
    pub fn deinit(p: *Pinned) void {
        p.host.free();
        std.heap.page_allocator.free(p.backing);
    }
};

const Export = *const fn (?*const anyopaque, usize, *c_int, *u64) callconv(.c) u32;
const ExportClose = *const fn (c_int) callconv(.c) u32;
pub const DmabufMr = *const fn (*abi.Pd, u64, usize, u64, c_int, c_int) callconv(.c) ?*abi.Mr;
pub const Hsa = struct {
    lib: std.DynLib,
    export_buf: Export,
    close_buf: ExportClose,
    pub fn open() !Hsa {
        var lib = try std.DynLib.open("libhsa-runtime64.so.1");
        errdefer lib.close();
        return .{ .lib = lib, .export_buf = lib.lookup(Export, "hsa_amd_portable_export_dmabuf") orelse return error.NoDmabuf, .close_buf = lib.lookup(ExportClose, "hsa_amd_portable_close_dmabuf") orelse return error.NoDmabuf };
    }
};
pub const Region = struct { base: u64, bytes: usize, mr: *abi.Mr, fd: c_int };
