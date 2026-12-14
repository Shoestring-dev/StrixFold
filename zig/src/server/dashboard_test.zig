const std = @import("std");

const page = @embedFile("dashboard.html");

test "dashboard page polls the public stats snapshot without private details" {
    try std.testing.expect(std.mem.indexOf(u8, page, "/stats?poll=1") != null);
    try std.testing.expect(std.mem.indexOf(u8, page, "generation_tokens_running") != null);
    try std.testing.expect(std.mem.indexOf(u8, page, "decode_rounds_total") != null);
    try std.testing.expect(std.mem.indexOf(u8, page, "memory.peak!=null") != null);
    try std.testing.expect(std.mem.indexOf(u8, page, "/stats?poll=1&reset_peak=1") != null);
    try std.testing.expect(std.mem.indexOf(u8, page, "data-theme") != null);
    try std.testing.expect(std.mem.indexOf(u8, page, "data-size") != null);
    try std.testing.expect(std.mem.indexOf(u8, page, "lanesList") != null);
    try std.testing.expect(std.mem.indexOf(u8, page, "latencyBody") != null);
    try std.testing.expect(std.mem.indexOf(u8, page, "recentBody") != null);
    // Privacy invariant: zero external CDNs and zero prompt/reply text fields.
    try std.testing.expect(std.mem.indexOf(u8, page, "https://") == null);
    try std.testing.expect(std.mem.indexOf(u8, page, "http://") == null);
    try std.testing.expect(std.mem.indexOf(u8, page, "completion_text") == null);
    try std.testing.expect(std.mem.indexOf(u8, page, "prompt_text") == null);
}
