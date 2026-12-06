//! Device buffers of one Nemotron sequence: its caches and recurrent state, and the scratch a window or chunk uses.

const std = @import("std");
const core = @import("core");
const lesson_route = @import("lesson_route.zig");
const cuda = @import("cuda");
const Config = @import("config.zig").Config;
const kern = @import("cuda_kernels.zig");
const sampler = @import("cuda_sampler.zig");
const seq_graphs = @import("cuda_seq_graphs.zig");
const latent = @import("cuda_latent.zig");
const worker = @import("cuda_worker.zig");

pub const max_rows = 16; // one stream's verify-window rows: the Mamba scan steps at most MR=32 kept+window rows (cuda_glue's ScanShape check), so a stream's window and its kept replay each stay at 16
/// Rows of every stream together in one decode round. Capped at 32: tf_plan_routed stages rows*slots picks
/// (32*24 = 768 <= its 2048), the shared plans tile at 16 pairs an item, and a stream's own window above
/// never grows, so the Mamba MR=32 staging is untouched. Follows core's cap: while draft_depth.max_rows is
/// 16 this is 16 and every layout below is byte-identical to the old one; at 64 it unlocks 32 on its own.
pub const decode_max_rows = @min(32, core.draft_depth.max_rows);
pub const shared_tile = 16; // pairs an expert-plan item holds, as the generic plan tiles them

/// The runtime row cap a round runs under: TF_NEMO_WIDE_ROWS=0 restores the one-stream width of 16,
/// TF_NEMO_MAX_ROWS=n clamps into 1..decode_max_rows; unparsable values keep the comptime width.
pub fn decodeRowsFor(wide_off: bool, cap: ?usize) usize {
    if (wide_off) return max_rows;
    if (cap) |n| return @max(1, @min(n, decode_max_rows));
    return decode_max_rows;
}

pub fn effectiveDecodeRows() usize {
    const wide = std.c.getenv("TF_NEMO_WIDE_ROWS");
    const off = if (wide) |v| std.mem.eql(u8, std.mem.span(v), "0") else false;
    const cap: ?usize = if (std.c.getenv("TF_NEMO_MAX_ROWS")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch null else null;
    return decodeRowsFor(off, cap);
}
pub const prefill_rows = 2048; // rows of a staggered segment's chunk, and of a pass under dumps or lessons
pub const pass_rows = 2 * prefill_rows; // rows a serial prompt pass runs at most (a row's bits are the same at any cut)
pub const yield_rows = 256; // rows of a background pass's chunk: a request that arrives waits for one at most
pub const chunk_keys = 512; // keys an attention chunk holds, at fixed absolute positions
/// Words the classic shared plans take: decode_max_rows members a half, then (items, counts) a row count,
/// each item tiling shared_tile pairs as the generic plan does (one item a half while rows <= shared_tile).
fn classicSharedWordsUsed() usize {
    var n: usize = 2 * decode_max_rows;
    for (1..decode_max_rows + 1) |rows| n += 3 * (2 * ((rows + shared_tile - 1) / shared_tile)) + 2;
    return n;
}

/// The word the classic shared plan's items sit at for `rows` rows (counts follow its two halves' items).
pub fn classicSharedItemsAt(rows: usize) usize {
    var n: usize = 2 * decode_max_rows;
    for (1..rows) |r| n += 3 * (2 * ((r + shared_tile - 1) / shared_tile)) + 2;
    return n;
}

const shared_words = classicSharedWordsUsed(); // Buffers.shared holds the classic and latent fixed plans alike

/// Sub-allocations of one device allocation, 256-byte aligned like the driver's own.
const Arena = struct {
    buf: cuda.DeviceBuffer,
    used: usize = 0,

    fn take(a: *Arena, bytes: usize) u64 {
        const at = std.mem.alignForward(usize, a.used, 256);
        a.used = at + bytes;
        std.debug.assert(a.used <= a.buf.len);
        return a.buf.ptr + at;
    }
};

/// A sequence's KV planes in the display carveout, given back when the sequence goes.
pub const Carved = struct {
    carve: *cuda.Carveout,
    kv: [2]cuda.DeviceBuffer,

    /// Both KV planes of `n` bytes each from `carve`, or null when it is off or cannot hold both.
    fn take(carve: ?*cuda.Carveout, n: usize) !?Carved {
        const cv = carve orelse return null;
        const k = (try cv.take(n)) orelse return null;
        errdefer cv.give(k);
        const v = (try cv.take(n)) orelse {
            cv.give(k);
            return null;
        };
        return .{ .carve = cv, .kv = .{ k, v } };
    }

    fn give(x: Carved) void {
        x.carve.give(x.kv[1]);
        x.carve.give(x.kv[0]);
    }

    /// Arena bytes for `sizes` with the carved planes left out.
    fn arenaBytes(x: ?Carved, sizes: []const usize) usize {
        var total: usize = 0;
        for (sizes, 0..) |n, i| total += if (x != null and i < 2) 0 else n + 256;
        return total;
    }
};

/// A sequence's own Buffers fields: cache and state planes (the first seven), window io and its sampled rule.
pub const seq_fields = [_][]const u8{ "k_cache", "v_cache", "ssm", "conv_base", "raw", "xc", "dt", "meta", "ids", "hidden", "sampled", "rule" };

/// Bytes of one token's key (or value) row in one attention layer: every KV head's dims in bf16.
pub fn kvRowBytes(c: Config) usize {
    return c.kv_heads * c.head_dim * 2;
}

/// Bytes of every Mamba layer's SSM and conv states (seq_fields' ssm, conv_base): a prompt mark keeps both whole.
pub fn mambaPlanes(c: Config) [2]usize {
    const nm: usize = c.count(.mamba);
    return .{ nm * c.mamba_heads * c.mamba_head_dim * c.state * 4, nm * 3 * c.convDim() * 2 };
}

fn seqSizes(c: Config, max_len: usize) [seq_fields.len]usize {
    const W: usize = max_rows;
    const nm: usize = c.count(.mamba);
    const kv = c.count(.attention) * max_len * kvRowBytes(c);
    const cd: usize = c.convDim();
    const m = mambaPlanes(c);
    return .{ kv, kv, m[0], m[1], nm * 2 * W * cd * 2, nm * 2 * W * cd * 2, nm * 2 * W * c.mamba_heads * 4, 16, W * 4, W * c.hidden * 2, W * 4, @sizeOf(sampler.Rule) };
}

const scratch_count = 43;

/// Scratch windows and chunks share on one stream: window logits, chunk io, activations, the expert plan.
fn scratchSizes(c: Config, nch: usize) [scratch_count]usize {
    const R: usize = pass_rows;
    const W: usize = decode_max_rows; // window logits and attention partials: every stream's rows together
    const D: usize = c.hidden;
    const ns: usize = c.slots();
    const qd: usize = c.heads * c.head_dim;
    const cd: usize = c.convDim();
    const xd: usize = c.inner();
    const pairs = R * ns;
    // a latent MoE plans pairs (row, pick, share held) over its share tables; its experts write fp32 to the exchange
    const lat = c.latent > 0;
    const own: usize = if (lat) c.ownShares() else 1;
    const plan_experts = if (lat) c.experts * own else c.experts + 2;
    const items = kern.maxItems(@intCast(pairs * own), plan_experts, 16);
    const ymoe = if (lat) c.world * latent.partFloats(c, R) * 4 else pairs * D * 4; // a region a rank
    const job = if (lat and c.world > 1) worker.jobBytes(c) else 0;
    const sw = if (lat) c.shared_width / c.shares else 0;
    // the checkpoint's math: e4m3 rows of the widest FP8 projection input, and a latent MoE's NVFP4 rows
    const ck8 = if (c.ck) R * @max(D, @max(xd, qd)) else 0;
    const ck4 = if (c.ck and lat) @import("cuda_latent_ck.zig").rowsBytes(c, R) else 0;
    return .{
        W * c.vocab * 2,                                              16,                                             R * 4,
        R * D * 2,                                                    c.vocab * 2,                                    16,
        R * D * 2,                                                    R * D * 2,                                      R * D * 2,
        R * D * 2,                                                    R * D / 64 * 4,                                 R * D * 2,
        R * c.projDim() * 2,                                          R * cd * 2,                                     R * xd * 2,
        R * xd * 2,                                                   R * xd / 64 * 4,                                R * c.qkvDim() * 2,
        R * qd * 2,                                                   R * qd * 2,                                     R * qd / 64 * 4,
        W * nch * qd * 4,                                             W * nch * c.heads * 4,                          W * nch * c.heads * 4,
        (if (lat) latent.routerSlices(D) else 6) * R * c.experts * 4, pairs * own * 4,                                R * ns * 4,
        pairs * own * 4,                                              items * 12,                                     8,
        pairs * own * 4,                                              (pairs * own + 1023) / 1024 * plan_experts * 4, pairs * c.expert_width * 2,
        ymoe,                                                         shared_words * 4,                               R * kern.pocket_width * 4,
        R * c.latent * 2,                                             R * c.latent * 2,                               R * own * sw * 2,
        R * own * 4,                                                  job,                                            ck8,
        ck4,
    };
}

/// One sequence: its own buffers (seq_fields, then its MTP head's) and where it stands while another is bound.
pub const Seq = struct {
    arena: ?Arena, // null: the engine's own buffers
    carved: ?Carved = null,
    ptr: [seq_fields.len]u64,
    head: [3]u64 = @splat(0), // the MTP head's seq_fields (cuda_mtp.zig)
    graphs: seq_graphs.Graphs = .{}, // what this sequence captured for itself (the own one: masked windows alone)
    epoch: u32 = 0, // the engine's graph epoch its graphs were captured in
    pos: usize = 0,
    parity: usize = 0,
    prev_keep: usize = 0,
    rows: usize = 0,
    head_pos: usize = 0,
    sampling: ?sampler.Sampling = null,
    slot: u32 = 0, // its lesson latch slot (lesson_route)
    decide: i64 = lesson_route.none, // the prompt row where its lessons decide whether they act on the reply
    untaught: bool = false, // reads the model as shipped: no learned neuron acts on its rows (a lesson writer's reads)

    /// The device bytes one sequence takes: its buffers for `max_len` cache rows and a head's `head` buffers.
    pub fn bytes(c: Config, max_len: usize, head: []const usize) usize {
        var total: usize = 0;
        for (seqSizes(c, max_len)) |n| total += n + 256;
        for (head) |n| total += n + 256;
        return total;
    }

    /// Cache and head buffers are zeroed on their owning stream; the KV pair goes to `carve` while it holds both.
    pub fn init(d: *const cuda.Driver, c: Config, max_len: usize, head: []const usize, stream: cuda.Stream, carve: ?*cuda.Carveout) !Seq {
        const sizes = seqSizes(c, max_len);
        const carved = try Carved.take(carve, sizes[0]);
        errdefer if (carved) |x| x.give();
        var total = Carved.arenaBytes(carved, &sizes);
        for (head) |n| total += n + 256;
        var a: Arena = .{ .buf = try cuda.DeviceBuffer.alloc(d, total) };
        errdefer a.buf.free();
        try a.buf.fill8(0, stream.handle);
        var s: Seq = .{ .arena = null, .ptr = undefined, .carved = carved };
        for (&s.ptr, sizes, 0..) |*p, n, i| p.* = if (carved != null and i < 2) carved.?.kv[i].ptr else a.take(n);
        for (s.head[0..head.len], head) |*p, n| p.* = a.take(n);
        s.arena = a;
        return s;
    }

    /// The engine's own buffers as a sequence.
    pub fn view(b: *const Buffers) Seq {
        var s: Seq = .{ .arena = null, .ptr = undefined };
        inline for (seq_fields, &s.ptr) |name, *p| p.* = @field(b, name);
        return s;
    }

    pub fn deinit(s: *Seq) void {
        if (s.arena) |*a| a.buf.free();
        if (s.carved) |x| x.give();
        s.* = undefined;
    }
};

pub const Buffers = struct {
    arena: Arena,
    carved: ?Carved, // the own sequence's KV planes, when the display carveout holds them
    // sequence state (Engine.STATE in the Python engine)
    k_cache: u64,
    v_cache: u64,
    ssm: u64,
    conv_base: u64,
    raw: u64,
    xc: u64,
    dt: u64,
    state_bytes: [7]usize,
    // a window's inputs and outputs
    meta: u64,
    ids: u64,
    hidden: u64,
    logits: u64,
    sampled: u64,
    // a prompt chunk's own inputs and outputs
    p_meta: u64,
    p_ids: u64,
    p_hidden: u64,
    p_logits: u64,
    p_sampled: u64,
    // scratch shared by windows and chunks (they never overlap on the stream)
    emb: u64,
    h: [2]u64,
    y: u64,
    xs: u64,
    delta: u64,
    proj: u64,
    p_xc: u64,
    sy: u64,
    g: u64,
    gxs: u64,
    qkv: u64,
    q: u64,
    att: u64,
    axs: u64,
    po: u64,
    pm: u64,
    pl: u64,
    part: u64,
    pick: u64,
    wts: u64,
    plan: kern.Plan,
    act: u64,
    ymoe: u64,
    rule: u64, // the sequence's sampled rule, as sample.cu reads it
    shared: u64, // the shared expert's fixed plans: members, then (items, counts) for 1..decode_max_rows rows
    pocket: u64, // the pocket's activations, fp32 [rows, pocket_width]
    lat: u64, // a latent MoE's rows in the latent width (bf16)
    comb: u64, // its routed pairs' latent sum a row (bf16)
    sact: u64, // its shared expert's activations (bf16)
    sids: u64, // its shared expert's pair ids, share i % own (cuda_latent.initShareIds)
    job: u64, // rank 0's job to the other ranks: a header and the rows their shares read (cuda_worker.zig)
    ck8: u64, // the checkpoint's math: e4m3 rows an FP8 projection reads
    ck4: u64, // and a latent MoE's NVFP4 rows (cuda_latent_ck.zig)

    /// Sizes every buffer for `max_len` cache rows and `nch` attention chunk partials a row; the own sequence's first.
    pub fn init(d: *const cuda.Driver, c: Config, max_len: usize, nch: usize, carve: ?*cuda.Carveout) !Buffers {
        const own = seqSizes(c, max_len);
        const scratch = scratchSizes(c, nch);
        const carved = try Carved.take(carve, own[0]);
        errdefer if (carved) |x| x.give();
        var total = Carved.arenaBytes(carved, &own);
        for (scratch) |n| total += n + 256;
        var a: Arena = .{ .buf = try cuda.DeviceBuffer.alloc(d, total) };
        errdefer a.buf.free();
        var b: Buffers = undefined;
        b.carved = carved;
        b.state_bytes = own[0..7].*;
        inline for (seq_fields, own, 0..) |name, n, i| @field(b, name) = if (carved != null and i < 2) carved.?.kv[i].ptr else a.take(n);
        for (b.scratchPtrs(), scratch) |f, n| f.* = a.take(n);
        b.arena = a;
        return b;
    }

    /// Its own scratch for another prompt segment, sharing `b`'s caches and state (follow); deinit frees the scratch.
    pub fn sibling(b: *const Buffers, d: *const cuda.Driver, c: Config, nch: usize) !Buffers {
        const scratch = scratchSizes(c, nch);
        var total: usize = 0;
        for (scratch) |n| total += n + 256;
        var s: Buffers = b.*;
        s.carved = null; // the owner gives its planes back
        s.arena = .{ .buf = try cuda.DeviceBuffer.alloc(d, total) };
        for (s.scratchPtrs(), scratch) |f, n| f.* = s.arena.take(n);
        return s;
    }

    /// A sibling takes `b`'s sequence buffers (they move when the engine binds another sequence).
    pub fn follow(s: *Buffers, b: *const Buffers) void {
        inline for (seq_fields) |name| @field(s, name) = @field(b, name);
        s.state_bytes = b.state_bytes;
    }

    /// Every scratch field, in scratchSizes' order.
    fn scratchPtrs(b: *Buffers) [scratch_count]*u64 {
        return .{
            &b.logits,    &b.p_meta,    &b.p_ids, &b.p_hidden, &b.p_logits, &b.p_sampled, &b.emb, &b.h[0],         &b.h[1],       &b.y,
            &b.xs,        &b.delta,     &b.proj,  &b.p_xc,     &b.sy,       &b.g,         &b.gxs, &b.qkv,          &b.q,          &b.att,
            &b.axs,       &b.po,        &b.pm,    &b.pl,       &b.part,     &b.pick,      &b.wts, &b.plan.members, &b.plan.items, &b.plan.counts,
            &b.plan.rank, &b.plan.hist, &b.act,   &b.ymoe,     &b.shared,   &b.pocket,    &b.lat, &b.comb,         &b.sact,       &b.sids,
            &b.job,       &b.ck8,       &b.ck4,
        };
    }

    /// A latent MoE's shared expert plan at `rows` rows: share s's pairs (pair p reads row p / own) in order.
    pub fn latentSharedPlan(b: *const Buffers, rows: usize, own: usize) kern.Plan {
        const items = b.shared + latentSharedItemsAt(rows, own) * 4;
        const tiles = (rows + shared_tile - 1) / shared_tile;
        return .{ .members = b.shared, .items = items, .counts = items + 3 * @as(u64, own * tiles) * 4, .rank = 0, .hist = 0 };
    }

    /// The shared expert's plan at `rows` rows: halves `experts` and `experts + 1` over slots top_k and top_k + 1.
    pub fn sharedPlan(b: *const Buffers, rows: usize) kern.Plan {
        const items = b.shared + classicSharedItemsAt(rows) * 4;
        const n_items = 2 * ((rows + shared_tile - 1) / shared_tile);
        return .{ .members = b.shared, .items = items, .counts = items + 3 * @as(u64, n_items) * 4, .rank = 0, .hist = 0 };
    }

    /// Writes every row count's shared plan (pairs in row order, one item a half since rows <= 16).
    pub fn initShared(b: *const Buffers, ops: kern.Ops, c: Config) !void {
        if (c.latent > 0) {
            try latent.initShareIds(ops.k.latent.?, ops.s, b.sids, pass_rows, c.ownShares());
            // the shared expert's pairs never route, so its decode plan is fixed: it lets the shared
            // expert run on the side stream while the routed pairs plan on the window's (cuda_latent.run)
            if (latentSharedFits(c.ownShares())) {
                const w = latentSharedWords(c.ownShares());
                try ops.upload(b.shared, std.mem.sliceAsBytes(&w));
            }
            return ops.s.synchronize();
        }
        var w: [shared_words]u32 = @splat(0);
        for (0..decode_max_rows) |r| {
            w[r] = @intCast(r * c.slots() + c.top_k);
            w[decode_max_rows + r] = @intCast(r * c.slots() + c.top_k + 1);
        }
        for (1..decode_max_rows + 1) |rows| {
            const at = classicSharedItemsAt(rows);
            const tiles = (rows + shared_tile - 1) / shared_tile;
            for (0..2) |half| for (0..tiles) |t| {
                const it = at + 3 * (half * tiles + t);
                w[it] = @intCast(c.experts + half);
                w[it + 1] = @intCast(half * decode_max_rows + t * shared_tile);
                w[it + 2] = @intCast(@min(shared_tile, rows - t * shared_tile));
            };
            w[at + 6 * tiles] = @intCast(2 * tiles);
            w[at + 6 * tiles + 1] = 2;
        }
        try ops.upload(b.shared, std.mem.sliceAsBytes(&w));
        try ops.s.synchronize();
    }

    pub fn deinit(b: *Buffers) void {
        b.arena.buf.free();
        if (b.carved) |x| x.give();
        b.* = undefined;
    }

    /// The cache and state planes' addresses, in seq_fields' order (the KV pair may live in the carveout).
    pub fn planes(b: *const Buffers) [7]u64 {
        return .{ b.k_cache, b.v_cache, b.ssm, b.conv_base, b.raw, b.xc, b.dt };
    }

    /// Bytes of every cache and state plane together.
    pub fn stateBytes(b: *const Buffers) usize {
        var total: usize = 0;
        for (b.state_bytes) |n| total += n;
        return total;
    }

    /// Engine.snapshot: a device copy of every cache and state plane, packed.
    pub fn snapshot(b: *const Buffers, ops: kern.Ops) !cuda.DeviceBuffer {
        var copy = try cuda.DeviceBuffer.alloc(ops.k.d, b.stateBytes());
        errdefer copy.free();
        var at: usize = 0;
        for (b.planes(), b.state_bytes) |p, n| {
            try ops.copy(copy.ptr + at, p, n);
            at += n;
        }
        return copy;
    }

    pub fn restore(b: *const Buffers, ops: kern.Ops, saved: cuda.DeviceBuffer) !void {
        var at: usize = 0;
        for (b.planes(), b.state_bytes) |p, n| {
            try ops.copy(p, saved.ptr + at, n);
            at += n;
        }
    }

    /// Engine.reset: every cache and state buffer zeroed, as a fresh request starts.
    pub fn reset(b: *const Buffers, ops: kern.Ops) !void {
        for (b.planes(), b.state_bytes) |p, n| try ops.fill32(p, 0, n / 4);
    }

    /// Bytes of the own sequence's planes in the display carveout.
    pub fn carvedBytes(b: *const Buffers) usize {
        return if (b.carved) |x| x.kv[0].len + x.kv[1].len else 0;
    }
};

/// Words a latent shared plan takes: `own` member blocks of decode_max_rows, then (items, counts) a row
/// count, each item tiling shared_tile pairs (one item a share while rows <= shared_tile).
fn latentSharedWordsUsed(own: usize) usize {
    var n: usize = decode_max_rows * own;
    for (1..decode_max_rows + 1) |rows| n += 3 * own * ((rows + shared_tile - 1) / shared_tile) + 2;
    return n;
}

/// Whether the fixed latent shared plans fit Buffers.shared (a decode window's rows, one item a share).
pub fn latentSharedFits(own: usize) bool {
    return own >= 1 and latentSharedWordsUsed(own) <= shared_words;
}

/// The word latentSharedPlan's items sit at for `rows` rows (counts follow its items).
pub fn latentSharedItemsAt(rows: usize, own: usize) usize {
    var n: usize = decode_max_rows * own;
    for (1..rows) |r| n += 3 * own * ((r + shared_tile - 1) / shared_tile) + 2;
    return n;
}

/// Every decode row count's latent shared plan: share s's members are pairs s, s + own, ... in pair
/// order (the generic plan of cuda_latent's share ids), its items tiling shared_tile pairs a share.
pub fn latentSharedWords(own: usize) [shared_words]u32 {
    var w: [shared_words]u32 = @splat(0);
    for (0..own) |s| for (0..decode_max_rows) |i| {
        w[s * decode_max_rows + i] = @intCast(i * own + s);
    };
    for (1..decode_max_rows + 1) |rows| {
        const at = latentSharedItemsAt(rows, own);
        const tiles = (rows + shared_tile - 1) / shared_tile;
        for (0..own) |s| for (0..tiles) |t| {
            const it = at + 3 * (s * tiles + t);
            w[it] = @intCast(s);
            w[it + 1] = @intCast(s * decode_max_rows + t * shared_tile);
            w[it + 2] = @intCast(@min(shared_tile, rows - t * shared_tile));
        };
        w[at + 3 * own * tiles] = @intCast(own * tiles);
        w[at + 3 * own * tiles + 1] = @intCast(own);
    }
    return w;
}

test "latent shared plans group each share's pairs in order, one item a share" {
    try std.testing.expect(latentSharedFits(1));
    try std.testing.expect(latentSharedFits(2));
    try std.testing.expect(!latentSharedFits(3));
    try std.testing.expect(!latentSharedFits(0));
    const w = latentSharedWords(2);
    // share 0's members, then share 1's: pair p of row p / 2, share p % 2
    try std.testing.expectEqualSlices(u32, &.{ 0, 2, 4, 6 }, w[0..4]);
    try std.testing.expectEqualSlices(u32, &.{ 1, 3, 5, 7 }, w[decode_max_rows..][0..4]);
    // three rows: items (expert, first member, pairs) a share, then counts (items, experts used)
    const at = latentSharedItemsAt(3, 2);
    try std.testing.expectEqualSlices(u32, &.{ 0, 0, 3, 1, decode_max_rows, 3, 2, 2 }, w[at..][0..8]);
    const one = latentSharedWords(1);
    const at1 = latentSharedItemsAt(decode_max_rows, 1);
    if (decode_max_rows <= shared_tile) {
        try std.testing.expectEqualSlices(u32, &.{ 0, 0, decode_max_rows, 1, 1 }, one[at1..][0..5]);
    } else {
        // past a tile the share's pairs split into tile-sized items, as the generic plan splits them
        try std.testing.expectEqualSlices(u32, &.{ 0, 0, shared_tile, 0, shared_tile, decode_max_rows - shared_tile, 2, 1 }, one[at1..][0..8]);
    }
    try std.testing.expectEqual(@as(u32, decode_max_rows - 1), one[decode_max_rows - 1]);
}

test "wide decode rows follow core's cap, a stream's window never does, and plans fit their words" {
    // the total width is core's, capped at 32; today (core at 16) every layout is the old 16-row one
    try std.testing.expectEqual(@as(usize, @min(32, core.draft_depth.max_rows)), decode_max_rows);
    try std.testing.expectEqual(@as(usize, 16), max_rows); // Mamba MR=32 kept+window staging binds a stream
    try std.testing.expect(decode_max_rows >= max_rows and decode_max_rows <= 32);
    // classic and latent fixed plans share Buffers.shared: both must fit it at the widest row count
    try std.testing.expectEqual(shared_words, classicSharedWordsUsed());
    try std.testing.expect(latentSharedWordsUsed(2) <= shared_words);
    try std.testing.expect(latentSharedWordsUsed(1) <= shared_words);
    // item offsets are strictly increasing in rows and the last plan ends inside the allocation
    for (1..decode_max_rows) |r| try std.testing.expect(classicSharedItemsAt(r) < classicSharedItemsAt(r + 1));
    for (1..decode_max_rows) |r| try std.testing.expect(latentSharedItemsAt(r, 2) < latentSharedItemsAt(r + 1, 2));
    // the opt-outs: wide off restores 16, an explicit cap clamps into the comptime width
    try std.testing.expectEqual(@as(usize, max_rows), decodeRowsFor(true, null));
    try std.testing.expectEqual(@as(usize, decode_max_rows), decodeRowsFor(false, null));
    try std.testing.expectEqual(@as(usize, decode_max_rows), decodeRowsFor(false, 10_000));
    try std.testing.expectEqual(@as(usize, 1), decodeRowsFor(false, 0));
    try std.testing.expectEqual(@as(usize, @min(7, decode_max_rows)), decodeRowsFor(false, 7));
}
