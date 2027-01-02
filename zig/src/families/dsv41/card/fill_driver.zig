//! Two driver calls only the prompt chunks need, looked up here like host_map.zig's.
const cuda = @import("cuda");
const abi = cuda.abi;
const host = @import("host_map.zig");

/// A non-blocking stream whose waiting blocks go before other streams' (-1: the driver keeps it inside its range).
pub fn firstStream(d: *const cuda.Driver) cuda.Error!cuda.Stream {
    const create = try host.find(d, *const fn (*abi.Stream, c_uint, c_int) callconv(.c) abi.Result, "cuStreamCreateWithPriority");
    var s: abi.Stream = null;
    try d.check(create(&s, abi.stream_non_blocking, -1), "cuStreamCreateWithPriority");
    return .{ .d = d, .handle = s };
}

pub const Write = struct {
    call: *const fn (abi.Stream, abi.DevicePtr, u32, c_uint) callconv(.c) abi.Result,

    pub fn find(d: *const cuda.Driver) cuda.Error!Write {
        return .{ .call = try host.find(d, @FieldType(Write, "call"), "cuStreamWriteValue32_v2") };
    }

    /// Stores a word from the stream itself. A system-wide fence goes first: all it wrote before is visible with it.
    pub fn value(w: Write, s: cuda.Stream, at: abi.DevicePtr, v: u32) cuda.Error!void {
        try s.d.check(w.call(s.handle, at, v, 0), "cuStreamWriteValue32");
    }
};
