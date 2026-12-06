//! A body's graph capture, and a sequence's own graphs (not the engine's captures) on its buffers, replayed after.

const std = @import("std");
const platform = @import("sys");
const cuda = @import("cuda");
const engine = @import("cuda_engine.zig");
const Engine = engine.Engine;
const state = @import("cuda_state.zig");
const shared_draw = @import("cuda_shared_draw.zig");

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
    const v = (@import("sys").environment.Process{}).get("TF_GRAPH_LOG") orelse return false;
    return std.mem.eql(u8, v, "1");
}

/// One graph of `body` on the bound sequence's buffers, instantiated and uploaded.
pub fn record(e: *Engine, body: Engine.Body) !cuda.graph.Exec {
    const t0 = std.Io.Clock.awake.now(e.io);
    try cuda.graph.beginCapture(e.stream, .thread_local);
    recordBody(e, body) catch |err| {
        if (cuda.graph.endCapture(e.stream)) |g| {
            var x = g;
            x.deinit();
        } else |_| {}
        return err;
    };
    var g = try cuda.graph.endCapture(e.stream);
    defer g.deinit();
    var exec = try g.instantiate();
    errdefer exec.deinit();
    try exec.upload(e.stream);
    try e.stream.synchronize();
    e.stats.captures += 1;
    e.stats.capture_ns += @intCast(std.Io.Clock.awake.now(e.io).toNanoseconds() - t0.toNanoseconds());
    return exec;
}

fn recordBody(e: *Engine, body: Engine.Body) !void {
    switch (body) {
        .window => |w| {
            const f = e.forward(null);
            try f.windowSegs(&.{.{ .b = f.b, .row0 = 0, .rows = w.rows, .sampled = f.sampled, .mask = w.mask, .slot = f.slot, .untaught = f.untaught }});
            if (w.feed) return e.ops().serialFeed(e.b.sampled, e.b.ids, e.b.meta, e.history_dev);
            try e.ops().download(std.mem.sliceAsBytes(e.pinned.slice(u32)[engine.pin_sampled..][0..w.rows]), e.b.sampled);
        },
        .head => |x| try x.h.level(x.rows, x.j, x.vocab),
        .shared => |round| try round.run(e),
    }
}

const SharedPart = struct {
    ptr: [state.seq_fields.len]u64 = @splat(0),
    table: u64 = 0,
    rows: usize = 0,
    slot: u32 = 0,
    sampled: bool = false,
    untaught: bool = false,
};

// Positions, rule data and ids change on replay. The values below are baked into graph nodes.
const Shape = struct {
    epoch: u32,
    page_bytes: u64,
    tokens: [*]u32,
    batched: ?bool,
    count: usize,
    parts: [engine.max_streams]SharedPart = @splat(.{}),

    fn from(e: *const Engine, round: shared_draw.Round) Shape {
        var shape: Shape = .{
            .epoch = e.epoch,
            .page_bytes = e.pageBytes(),
            .tokens = round.tokens.ptr,
            .batched = if (round.batch) |b| b.sampled else null,
            .count = round.segs.len,
        };
        for (round.segs, shape.parts[0..shape.count]) |seg, *p| {
            inline for (state.seq_fields, &p.ptr) |name, *address| address.* = @field(seg.b, name);
            p.table = seg.b.table;
            p.rows = seg.rows;
            p.slot = seg.slot;
            p.sampled = seg.sampled;
            p.untaught = seg.untaught;
        }
        return shape;
    }
};

/// Eight graph shapes, with a repeat gate for misses and least-recently-used eviction.
pub const SharedCache = struct {
    const Entry = struct { shape: Shape, used: u64, exec: cuda.graph.Exec };
    enabled: bool = false,
    entries: [8]?Entry = @splat(null),
    previous: ?Shape = null,
    clock: u64 = 0,

    pub fn deinit(cache: *SharedCache) void {
        for (&cache.entries) |*slot| if (slot.*) |*entry| entry.exec.deinit();
    }

    pub fn run(cache: *SharedCache, e: *Engine, round: shared_draw.Round) !void {
        if (try cache.launch(e, round)) {
            e.stats.replays += 1;
        } else {
            e.stats.eager += 1;
            try round.run(e);
        }
    }

    fn launch(cache: *SharedCache, e: *Engine, round: shared_draw.Round) !bool {
        if (!cache.enabled or e.tp != null or round.segs.len < 2) return false;
        for (round.segs) |s| if (s.mask.bits != 0) {
            cache.previous = null;
            return false;
        };
        const shape = Shape.from(e, round);
        cache.clock += 1;
        const previous = cache.previous;
        cache.previous = shape;
        var victim: usize = 0;
        for (&cache.entries, 0..) |*slot, i| {
            if (slot.*) |*entry| {
                if (std.meta.eql(entry.shape, shape)) {
                    try entry.exec.launchOn(e.stream);
                    entry.used = cache.clock;
                    return true;
                }
                if (cache.entries[victim] != null and entry.used < cache.entries[victim].?.used) victim = i;
            } else victim = i;
        }
        if (previous == null or !std.meta.eql(previous.?, shape)) return false;
        const exec = e.record(.{ .shared = round }) catch |err| {
            if ((try cuda.graph.captureStatus(e.stream)) != .none) return err;
            cache.enabled = false;
            return false;
        };
        if (cache.entries[victim]) |*entry| entry.exec.deinit();
        cache.entries[victim] = .{ .shape = shape, .used = cache.clock, .exec = exec };
        try exec.launchOn(e.stream);
        return true;
    }
};
