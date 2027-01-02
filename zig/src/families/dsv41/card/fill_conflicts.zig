//! What TF_DS_CARD_PREFILL=1 cannot run with, beyond the card's own list (forward.zig).
const fill_api = @import("fill_api.zig");
const rounds = @import("forward.zig");
const model = @import("../model.zig");

/// Before the weights load, on either rank (m: its settings read, nothing opened).
pub fn check(m: *const model.Model, o: *const model.Options) error{BadSetting}!void {
    if (m.index_rows == .check) return rounds.refused("TF_DS_CARD_PREFILL=1 cannot run with TF_DS_PREFILL_INDEX_ROWS=check, which reads the iGPUs' own prompt chunks", .{});
    if (m.prefill_chunk > fill_api.slab.max_rows) return rounds.refused("TF_DS_CARD_PREFILL=1 takes prompt chunks of {d} rows, not TF_DS_PREFILL_CHUNK_ROWS={d}", .{ fill_api.slab.max_rows, m.prefill_chunk });
    if (o.open_fill_link == null or (o.rank == 0 and o.open_card != null and o.open_fill_card == null)) return rounds.refused("this build has no prompt chunks for the card", .{});
}
