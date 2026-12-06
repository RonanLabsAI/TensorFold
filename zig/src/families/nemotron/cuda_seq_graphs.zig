//! Graphs a sequence other than the engine's own captures on its own buffers, once each, and replays after.

const std = @import("std");
const cuda = @import("cuda");

/// One sequence's captured graphs, by the step they run (a window's or a head level's id).
pub const Graphs = std.AutoHashMapUnmanaged(u32, cuda.graph.Exec);

pub fn free(gpa: std.mem.Allocator, m: *Graphs) void {
    var it = m.valueIterator();
    while (it.next()) |x| x.deinit();
    m.deinit(gpa);
    m.* = .{};
}

/// Captures and launches since load, for TF_GRAPH_LOG's line a request.
pub const Stats = struct {
    captures: u64 = 0,
    capture_ns: u64 = 0,
    replays: u64 = 0,
    eager: u64 = 0,

    pub fn since(now: Stats, then: Stats) Stats {
        return .{ .captures = now.captures - then.captures, .capture_ns = now.capture_ns - then.capture_ns, .replays = now.replays - then.replays, .eager = now.eager - then.eager };
    }
};

/// Whether TF_GRAPH_LOG=1 asks for a line a request: its captures, their time, its replays and eager windows.
pub fn logFromEnv() bool {
    const v = std.c.getenv("TF_GRAPH_LOG") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

/// Whether a shared (multi-stream) decode round may run as one captured graph: graphs are on, no
/// tensor-parallel ranks meet inside it (their jobs synchronize with the host), no grammar masks
/// (their bits' address would be baked in), and the round fits the decode width the buffers hold.
/// Single-stream rounds already replay their per-row-count window graphs; this closes the shared
/// D0/D1 rounds at C2..C16, which used to launch every kernel eagerly.
pub fn sharedEligible(graphs: bool, tp: bool, masks_zero: bool, parts: usize, total: usize, max_total: usize) bool {
    return graphs and !tp and masks_zero and parts >= 1 and total >= 1 and total <= max_total;
}

test "shared rounds graph at every served width, masks and ranks stay eager" {
    // D0 and D1 alike: the eligibility ignores drafting, only the round's shape counts
    for ([_]usize{ 1, 2, 4, 8, 16 }) |streams| try std.testing.expect(sharedEligible(true, false, true, streams, streams, 32));
    try std.testing.expect(sharedEligible(true, false, true, 16, 32, 32)); // C16 with a draft a stream
    try std.testing.expect(!sharedEligible(false, false, true, 16, 16, 32)); // graphs off at load
    try std.testing.expect(!sharedEligible(true, true, true, 16, 16, 32)); // ranks meet per MoE layer
    try std.testing.expect(!sharedEligible(true, false, false, 16, 16, 32)); // grammar bits move
    try std.testing.expect(!sharedEligible(true, false, true, 16, 33, 32)); // wider than the buffers
    try std.testing.expect(!sharedEligible(true, false, true, 0, 0, 32));
}
