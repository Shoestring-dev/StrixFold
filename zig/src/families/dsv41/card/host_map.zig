//! Host memory of another owner mapped for the card. Its two driver calls are looked up here, by the card alone.
const std = @import("std");
const cuda = @import("cuda");
const abi = cuda.abi;

const register_portable: c_uint = 1;
const register_devicemap: c_uint = 2;

/// Pages someone else mapped, page-locked and visible to kernels while this value lives.
pub const Registered = struct {
    bytes: []u8,
    /// Where kernels find it.
    ptr: abi.DevicePtr,
    drop: Unregister,

    const Register = *const fn (*anyopaque, usize, c_uint) callconv(.c) abi.Result;
    const Unregister = *const fn (*anyopaque) callconv(.c) abi.Result;

    pub fn init(d: *const cuda.Driver, bytes: []u8) cuda.Error!Registered {
        const take = try find(d, Register, "cuMemHostRegister_v2");
        const drop = try find(d, Unregister, "cuMemHostUnregister");
        try d.check(take(bytes.ptr, bytes.len, register_portable | register_devicemap), "cuMemHostRegister");
        errdefer _ = drop(bytes.ptr);
        var p: abi.DevicePtr = 0;
        try d.check(d.api.cuMemHostGetDevicePointer_v2(&p, bytes.ptr, 0), "cuMemHostGetDevicePointer");
        return .{ .bytes = bytes, .ptr = p, .drop = drop };
    }

    pub fn deinit(self: *Registered) void {
        _ = self.drop(self.bytes.ptr);
        self.* = undefined;
    }
};

/// A call of the open driver that cuda.Driver's own table leaves out.
pub fn find(d: *const cuda.Driver, comptime T: type, name: [:0]const u8) cuda.Error!T {
    var lib = d.lib; // (lookup takes a mutable copy of the handle; the driver keeps the library open)
    return lib.lookup(T, name) orelse {
        std.log.err("dsv41: the card's driver has no {s}", .{name});
        return error.MissingSymbol;
    };
}
