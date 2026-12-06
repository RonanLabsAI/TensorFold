//! Single-rank decode graphs. Tokens, positions, KDA banks and MTP inputs are staged on the stream before replay.

const std = @import("std");
const cuda = @import("cuda");
const fw = @import("cuda_forward.zig");
const latent = @import("cuda_latent.zig");
const sparse = @import("cuda_sparse.zig");

pub const Kind = enum { verify, mtp };
pub const max_streams = 16;

const Segment = struct {
    state: u64 = 0, // captures reference this sequence's fixed cache addresses
    rows: usize = 0,
    dense_chunks: usize = 0,
    pool_bucket: usize = 0,
    score_tiles: usize = 0,
    start_mtp: bool = false,
};

const Key = struct {
    kind: Kind,
    buffer: u64,
    rows: usize,
    segs: [max_streams]Segment = @splat(.{}),

    fn init(f: *const fw.Forward, kind: Kind, rows: usize, segs: []const fw.Seg) Key {
        const r = f.ranks[0];
        const dense_limit = r.w.config.keyWidth();
        var key: Key = .{ .kind = kind, .buffer = r.b.ids, .rows = rows };
        for (segs, key.segs[0..segs.len]) |g, *s| {
            const st = g.st;
            const pos = if (kind == .mtp) st.mtp_len else st.pos;
            s.* = .{ .state = st.arena.buf.ptr, .rows = g.rows, .start_mtp = kind == .mtp and pos == 0 };
            if (pos < dense_limit) s.dense_chunks = @min(latent.chunksFor(pos + g.rows), r.b.nch);
            if (pos + g.rows - 1 >= dense_limit) {
                s.pool_bucket = sparse.poolBucket(pos, g.rows, st.mtp_caches.pk_rows - 2);
                s.score_tiles = (sparse.scoreColumns(pos, g.rows, s.pool_bucket) + 63) / 64;
            }
        }
        return key;
    }

    fn references(key: Key, state: u64) bool {
        for (key.segs) |s| if (s.state == state) return true;
        return false;
    }
};

const Entry = struct {
    key: Key,
    used: u64,
    exec: ?cuda.graph.Exec = null,
};

pub const Cache = struct {
    enabled: bool = false,
    log: bool = false,
    // Verify has a much larger graph than the head. Keep separate budgets so head shapes cannot evict verify shapes.
    verify: [12]?Entry = @splat(null),
    mtp: [24]?Entry = @splat(null),
    clock: u64 = 0,

    pub fn deinit(c: *Cache) void {
        for ([_][]?Entry{ &c.verify, &c.mtp }) |entries| {
            for (entries) |*entry| drop(entry);
        }
    }

    pub fn release(c: *Cache, state: u64) void {
        for ([_][]?Entry{ &c.verify, &c.mtp }) |entries| {
            for (entries) |*entry| {
                if (entry.*) |e| if (e.key.references(state)) drop(entry);
            }
        }
    }

    fn drop(entry: *?Entry) void {
        if (entry.*) |e| if (e.exec) |exec| {
            var owned = exec;
            owned.deinit();
        };
        entry.* = null;
    }

    /// A new shape runs eagerly once. Capture starts only when the shape recurs.
    fn lookup(c: *Cache, key: Key) ?*Entry {
        const entries: []?Entry = if (key.kind == .verify) &c.verify else &c.mtp;
        c.clock += 1;
        var oldest = &entries[0];
        var vacant: ?*?Entry = null;
        for (entries) |*slot| {
            if (slot.*) |*entry| {
                if (std.meta.eql(entry.key, key)) {
                    entry.used = c.clock;
                    return entry;
                }
                if (oldest.*) |e| {
                    if (entry.used < e.used) oldest = slot;
                }
            } else vacant = slot;
        }
        const slot = vacant orelse oldest;
        drop(slot);
        slot.* = .{ .key = key, .used = c.clock };
        return null;
    }

    pub fn run(c: *Cache, f: *const fw.Forward, rows: usize, kind: Kind) !void {
        if (c.enabled) {
            const r = f.ranks[0];
            const solo = [_]fw.Seg{.{ .st = r.st, .row0 = 0, .rows = rows }};
            const segs = if (r.segs.len == 0) &solo else r.segs;
            if (c.lookup(Key.init(f, kind, rows, segs))) |entry| {
                var graph_forward = f.*;
                if (kind == .verify) {
                    for (segs) |g| {
                        const bank = g.st.cur;
                        if (bank.len == 0) continue;
                        for (bank[1..]) |b| if (b != bank[0]) return body(f, rows, kind);
                        try f.d.check(f.d.api.cuMemsetD32Async(g.st.kda_bank_dev, bank[0], 1, f.stream.handle), "cuMemsetD32Async(GLM KDA bank)");
                    }
                    graph_forward.graph_banks = true;
                }
                if (entry.exec == null) {
                    entry.exec = capture(&graph_forward, rows, kind) catch |err| {
                        c.enabled = false;
                        std.log.warn("GLM {t} graph capture failed for {d} rows ({s}); using eager decode", .{ kind, rows, @errorName(err) });
                        return body(f, rows, kind);
                    };
                    if (c.log) std.log.info("GLM {t} graph captured: {d} rows, {d} streams", .{ kind, rows, segs.len });
                }
                return entry.exec.?.launchOn(f.stream);
            }
        }
        try body(f, rows, kind);
    }

    fn body(f: *const fw.Forward, rows: usize, kind: Kind) !void {
        return switch (kind) {
            .verify => f.verifyBody(rows),
            .mtp => f.mtpBody(rows),
        };
    }

    fn capture(f: *const fw.Forward, rows: usize, kind: Kind) !cuda.graph.Exec {
        try cuda.graph.beginCapture(f.stream, .thread_local);
        body(f, rows, kind) catch |err| {
            if (cuda.graph.endCapture(f.stream)) |graph| {
                var g = graph;
                g.deinit();
            } else |_| {}
            return err;
        };
        var graph = try cuda.graph.endCapture(f.stream);
        defer graph.deinit();
        return graph.instantiate();
    }
};
