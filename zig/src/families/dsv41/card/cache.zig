//! The card's weight file: what a decode round's CUDA kernels read, made once from both ranks' caches (cache_main.zig).
const cache_file = @import("cache_file.zig");
const cache_io = @import("cache_io.zig");
const cache_layout = @import("cache_layout.zig");
const cache_make = @import("cache_make.zig");
const cache_sources = @import("cache_sources.zig");

pub const magic = cache_file.magic;
pub const version = cache_file.version;
pub const alignment = cache_file.alignment;
pub const Why = cache_file.Why;
pub const Key = cache_file.Key;
pub const Tensor = cache_file.Tensor;
pub const Linear = cache_file.Linear;
pub const OpenOptions = cache_file.OpenOptions;
pub const File = cache_file.File;
pub const Dims = cache_layout.Dims;
pub const Role = cache_layout.Role;
pub const Proj = cache_layout.Proj;
pub const Pace = cache_io.Pace;
pub const Sources = cache_sources.Sources;
pub const sourceKey = cache_sources.sourceKey;
pub const fingerprint = cache_sources.fingerprint;
pub const Outcome = cache_make.Outcome;
pub const WriteOptions = cache_make.WriteOptions;
pub const write = cache_make.write;
pub const compare = cache_make.compare;

test {
    _ = @import("cache_test.zig");
    _ = @import("cache_write_test.zig");
}
