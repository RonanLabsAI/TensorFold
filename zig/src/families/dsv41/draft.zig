//! The DSpark drafter of the served lane's concurrent decoder (dspark.py's Drafter, DraftPool and BatchDraftGraph as
//! multi.py runs them) on one TP rank: the streams' window rings in one pool, the target's taps absorbed into them
//! (absorb after a prompt chunk; absorb_many of every drafting stream's window rows after a round's forward, the served
//! TF_DS_EAGER_ABSORB), and N streams' drafts and confidences from one pass: BatchDraftGraph._body with
//! TF_DS_DRAFT_FUSED and the hc switch (the three stages, each sublayer's post fused into the next mixes; q's RMSNorm
//! writing wq_b's rotated rows and q's RoPE in wq_b's epilogue; the block rows' keys normed and roped, stored nowhere;
//! the sparse attention over the stream's 128 newest absorbed positions and its own block rows; wo_a's epilogue
//! rotating wo_b's rows; the MoE at top 3 of the routed experts and the shared one), the Markov loop (markov.py: the
//! vocabulary split over the ranks, the bias rows of 256 frequent tokens cached, each step's bests gathered) and the
//! confidence head (one fp32 GEMV as torch issues it). The served L2 prefetch forks move no bytes and are left out.
//! The stages' partial gathers ride the fused BF16 RDMA ring on TP2 exactly as the target round's do
//! (round.gatherDecode; TF_DS_DRAFT_RDMA=0 opts back to NCCL), falling back to the fp32 ring / NCCL gather past a
//! ring slot; the Markov bests stay fp32 (their (value, index) pairs must stay exact) over the ring or neighbor
//! gather they already had.
const std = @import("std");
const cuda = @import("cuda");
const prompt = @import("prompt.zig");
const weights = @import("weights.zig");
const plan = @import("plan.zig");
const tri_basic = @import("tri_basic.zig");
const tri_hc = @import("tri_hc.zig");
const tri_norm = @import("tri_norm.zig");
const tri = @import("tri.zig");
const tri_attn = @import("tri_attn.zig");
const tri_markov = @import("tri_markov.zig");
const exl3_linear = @import("exl3_linear.zig");
const exl3_experts = @import("exl3_experts.zig");
const fp8_linear = @import("fp8_linear.zig");
const mxfp4_experts = @import("mxfp4_experts.zig");
const markov_tokens = @import("markov_tokens.zig");
const draft2d = @import("draft2d.zig");
const round = @import("round.zig"); // round.rdma_bf16: the resolved TF_RDMA_BF16 switch the stage gathers share
const ops_mod = @import("ops.zig"); // ops_mod.hc_w1_fuse: the resolved TF_DS_HC_W1_FUSE switch mix shares

const Engine = prompt.Engine;
const Chunk = prompt.Chunk;

/// MultiDecoder's stream slots in the served lane (--parallel 4): the pool's streams.
pub const max_streams = 32; // the most streams any stream setting (Model.streams) gives the pool
/// The served pool's streams when unset (--parallel 4); the four-node lane serves 16.
pub const default_streams = 4;
/// A pass's rows at most: every stream's block (four streams: 20). Past kernels.decode_rows() (16 rows: four streams) the MoE gate is a
/// cuBLAS matmul with the plain routing and the attention one split (its pick list padded to 16 columns of -1).
pub const max_rows = max_streams * 5; // every stream of the pool, a five-row block each
/// kernels.decode_rows(): the row-invariant decode kernels' rows at most.
/// sparse_attn's pick list of a single-split call: padded with -1 to a multiple of 16 entries.
const pick_pad = 16;
/// dspark.py: ring_size = window + 16.
pub const ring_extra = 16;
/// The stages (DSpark blocks) and a stream's block rows at most.
pub const max_stages = 4;
pub const max_block = 8;
/// absorb_many's rows at most: every drafting stream's verify window (up to round.max_rows).
pub const max_absorb = 128; // a round's drafting rows at most (round.max_rows)

/// DraftPool: one ring plane a stage, bf16 [slots * ring, head_dim]; slot s's rows [s * ring, (s + 1) * ring). Positions
/// below `absorbed[s]` are in slot s's rings.
pub const Pool = struct {
    rings: [max_stages]u64 = @splat(0),
    stages: usize,
    slots: usize,
    ring: usize,
    hd: usize,
    absorbed: [max_streams]usize = @splat(0),

    /// Zeros (torch.zeros), as the served pool starts.
    pub fn init(e: *const Engine, a: *prompt.Arena, slots: usize) !Pool {
        const ds = e.w.dspark orelse return error.NoDrafter;
        if (ds.blocks.len > max_stages or slots > max_streams) return error.DrafterTooLarge;
        var p: Pool = .{ .stages = ds.blocks.len, .slots = slots, .ring = e.c.window + ring_extra, .hd = e.c.head_dim };
        for (0..p.stages) |j| {
            p.rings[j] = try a.take(p.planeBytes());
            try prompt.fill(e, p.rings[j], 0, p.planeBytes());
        }
        return p;
    }

    pub fn planeBytes(p: *const Pool) usize {
        return p.slots * p.ring * p.hd * 2;
    }

    /// Slot s's rows of stage j's plane (DraftPool.views[s].rings[j]).
    pub fn view(p: *const Pool, j: usize, s: usize) u64 {
        return p.rings[j] + s * p.ring * p.hd * 2;
    }
};

/// The points of a pass a checker sees, in the order the served build's recorder takes them (stage j: layer
/// layers + j): each stage's attention input rows and its stage's ring plane, its partial and gather, the MoE's input
/// rows, partial and gather; the streams and pre after the stages; the head's logits (this rank's columns); the drafts.
pub const Point = enum { attn_in, attn_ring, attn_out, attn_gather, moe_in, moe_out, moe_gather, stages_h, stages_pre, local, markov };

/// A checker of a pass's buffers between its steps (synchronized first by the checker): false stops the pass.
pub const Probe = struct {
    ctx: *anyopaque,
    at: *const fn (ctx: *anyopaque, what: Point, stage: usize, dev: u64) anyerror!bool,

    fn check(pb: ?Probe, what: Point, stage: usize, dev: u64) !void {
        const p = pb orelse return;
        if (!try p.at(p.ctx, what, stage, dev)) return error.DraftMismatch;
    }
};

/// An absorb_many item: a drafting stream's slot, its window rows' taps (bf16 [n, taps * D], contiguous rows) and the
/// window's first position.
pub const Item = struct { slot: usize, taps: u64, n: usize, start: usize };

/// How a stage's fp32 partials [R, D] gather into [world, R, D]: the 2D pair gather on a four-node split, a local
/// copy at world 1, the fused BF16 RDMA ring on TP2 (round.gatherDecode's exact convention), the fp32 gather
/// (Engine.gatherF32: the RDMA ring when the slice fits a slot, else NCCL), or plain NCCL when the ring is
/// opted out (TF_DS_DRAFT_RDMA=0).
pub const StageGather = enum { pair, local, bf16_ring, f32, nccl };

/// The stage gather's route for `count` fp32 a rank. The BF16 ring takes it only as round.gatherDecode does:
/// TF_RDMA_BF16 resolved on, world 2 outside the 2D split, the count 8-aligned (gatherBf16 packs float4 pairs)
/// and the BF16 payload inside one ring slot (`count <= max_bytes / 2`, the same guard; gatherPacked rechecks
/// vectors * 16 <= max_bytes). A pass is at most max_rows (160) rows of D=5120: 819,200 fp32, a 1.6 MiB BF16
/// payload against the 33 MiB slot (model.ring_bytes), and a served pass (16 streams x the 5-row block = 80
/// rows) half that; anything past a slot falls to the fp32 gather, whose own slot guard falls to NCCL, so no
/// pass size can overrun the ring. Pure host arithmetic on values fixed before capture, so a pass graph bakes
/// the same route round's graphs bake for gatherBf16 (two kernel launches on the pass stream, no host sync).
pub fn stageGather(world: usize, two: bool, ring_bytes: ?usize, count: usize, rdma: bool, bf16: bool) StageGather {
    if (two) return .pair;
    if (world == 1) return .local;
    if (!rdma) return .nccl;
    if (ring_bytes) |mb| {
        if (bf16 and world == 2 and count % 8 == 0 and count <= mb / 2) return .bf16_ring;
    }
    return .f32;
}

/// The per-step gather of the Markov loop's bests: [world, rows, 4] fp32 into dst. It stays fp32 at every
/// setting: each row is (value, index) pairs whose indices BF16 would round, and at rows * 16 bytes (512 B at
/// most) the fp32 ring / neighbor gather is already latency-bound, not bandwidth-bound.
const MarkovGather = struct {
    e: *const Engine,
    dst: u64,
    nccl_only: bool = false, // TF_DS_DRAFT_RDMA=0 on TP2: the opt-out's NCCL, for a clean A/B of the ring

    fn run(ctx: *anyopaque, send: u64, rows: usize) anyerror!u64 {
        const g: *MarkovGather = @ptrCast(@alignCast(ctx));
        if (!g.nccl_only) {
            if (g.e.two) |tw| if (tw.neighbor_gather) |ng| {
                const neighbor = @import("neighbor.zig");
                const bytes = try std.math.mul(usize, rows, 16);
                if (neighbor.eligible(bytes)) {
                    try ng.gather(g.e.s, send, g.dst, bytes);
                    return g.dst;
                }
            };
            try g.e.gatherF32(send, g.dst, rows * 4);
            return g.dst;
        }
        try g.e.comm.allGather(send, g.dst, rows * 4, .f32, g.e.s);
        return g.dst;
    }
};

/// The drafter pass's CUDA graphs (BatchDraftGraph), one a (streams, steps): every pointer it reads is a fixed
/// buffer and every per-pass value (ids, positions, slots, the pick lists) is uploaded ahead of the replay.
pub const PassGraphs = struct {
    gpa: std.mem.Allocator,
    map: std.AutoHashMapUnmanaged(Key, cuda.graph.Exec) = .empty,

    pub const Key = struct { streams: u32, steps: u32 };

    pub fn init(gpa: std.mem.Allocator) PassGraphs {
        return .{ .gpa = gpa };
    }

    pub fn deinit(g: *PassGraphs) void {
        var it = g.map.valueIterator();
        while (it.next()) |x| x.deinit();
        g.map.deinit(g.gpa);
        g.* = undefined;
    }

    pub fn count(g: *const PassGraphs) usize {
        return g.map.count();
    }

    fn run(g: *PassGraphs, dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *const Pool, N: usize, steps: usize) !void {
        const key: Key = .{ .streams = @intCast(N), .steps = @intCast(steps) };
        if (g.map.getPtr(key)) |x| return x.launchOn(e.s);
        try cuda.graph.beginCapture(e.s, .thread_local);
        dr.body(e, ch, pool, N, steps, null) catch |err| {
            if (cuda.graph.endCapture(e.s)) |got| {
                var x = got;
                x.deinit();
            } else |_| {}
            return err;
        };
        var graph = try cuda.graph.endCapture(e.s);
        defer graph.deinit();
        var exec = try graph.instantiate();
        errdefer exec.deinit();
        try g.map.put(g.gpa, key, exec);
        try exec.launchOn(e.s);
    }
};

pub const Drafter = struct {
    ds: weights.DSpark,
    n: usize, // a stream's block rows: [token, noise x (n - 1)]
    noise: i64,
    topk: usize,
    slots_moe: usize, // the MoE's slots a row: top-k routed and the shared expert
    taps_w: usize, // the taps' row width: taps * D
    // the pass's index rows (int64, max_rows a row: ids, positions, window positions, ring bases, zeros, -1), bidx
    // [max_rows, n] (each row's stream's block rows; a single-split pass's padded to 16 columns of -1), wlo int64 [1] =
    // 0 (Model._zero)
    rows: u64,
    bidx: u64,
    wlo: u64,
    // the streams and the mHC state
    h: u64,
    h_alt: u64,
    x: u64,
    part: u64,
    pre: u64,
    pre_a: u64,
    pre_f: u64,
    post: u64,
    comb: u64,
    // attention
    qa: u64,
    ykv: u64,
    qr: u64,
    xhq: u64, // fp16 [R, q_lora]: wq_b's rotated input rows (the RMSNorm writes them)
    q: u64,
    kvb: u64, // bf16 [R, head_dim]: the block rows' keys
    o: u64,
    pm_: u64,
    pl_: u64,
    po_: u64,
    u: u64,
    xb: u64, // fp16 [R, wo_b.k]: wo_b's rotated input rows (wo_a's epilogue writes them)
    pa: u64,
    ga: u64,
    // MoE
    gl: u64,
    xf: u64, // fp32 [R, D]: a wide pass's rows for the gate's cuBLAS matmul
    gate_f: [max_stages]u64, // fp32 [experts, D]: each stage's gate widened (gate_w.float())
    pick: u64,
    mw: u64,
    pm: u64,
    gm: u64,
    xsd: exl3_experts.DecodeScratch,
    xs: exl3_experts.Scratch, // a pass of EXACT_ROWS rows or more (13+ streams): the chunk path on a scratch of its own (d48)
    mxs: mxfp4_experts.Scratch = .{},
    // the head
    xc: u64, // bf16 [R, D]: the collapsed streams (pre-norm: the confidence head reads them)
    xn: u64,
    local: u64, // fp32 [R, this rank's vocabulary columns]
    // the Markov loop
    mk: tri_markov.Markov,
    mk1: ?tri_markov.Markov = null, // world == 1: second vocabulary half (64640..129280) so _finish stays BP=64
    msc: tri_markov.Scratch,
    mg: u64, // fp32 [world, max_streams, 4]: a step's gathered bests (2 halves at world == 1)
    out: u64, // int64 [max_streams, n + 1]: each stream's last token, then its drafts
    // the confidence head
    embs: u64, // bf16 [max_rows, rank]: the Markov embedding rows of the tokens each step read
    xcf: u64, // fp32 [max_rows, D]
    ef: u64, // fp32 [max_rows, rank]
    conf_in: u64, // fp32 [max_rows, D + rank]
    confw: u64, // fp32 [D + rank]: the head's weight widened (conf.float())
    conf: u64, // fp32 [max_rows]
    // absorbs: the taps rows (one item's or the items' cat), main_proj's rows, main_x, each stage's wkv rows, the
    // keys' normed rows (kv_norm_rope's out, not read), positions and ring rows
    at: u64,
    ay: u64,
    ax: u64,
    ak: [max_stages]u64,
    ao: u64,
    apos: u64,
    arows: u64,
    // TF_DS_HC_SIDE (as round.Round.useSide/usePar): the mixes' Sinkhorn half on a stream of its own
    // (forked behind each mix, joined before the next mix and the final post: body always ends joined,
    // so a pass graph captures it like round's stretches), and the MXFP4 shared expert beside the routed
    // ones on par. Null (the default): the eager single-stream pass as ever.
    side: ?cuda.Stream = null,
    side_join: ?cuda.Event = null,
    sink: ?tri_hc.Sink = null,
    side_out: bool = false,
    par: ?cuda.Stream = null,
    par_fork: ?cuda.Event = null,
    par_join: ?cuda.Event = null,
    // the pass readback's pinned host staging (process-lifetime, as the arena's buffers; null: pageable)
    out_pinned: ?[*]i64 = null,
    conf_pinned: ?[*]f32 = null,
    // the pass's graphs (BatchDraftGraph: one a streams and steps; null: eager)
    graphs: ?*PassGraphs = null,
    // TF_DS_DRAFT_RDMA (default on): stages' gathers over RDMA ring (0 forces NCCL).
    // TF_DS_DRAFT_RDMA_BF16 (default off): opt-in BF16-narrowed draft stage gathers (lossless FP32 ring by default
    // so 3-stage DSpark acceptance does not dip on 2x GB300).
    draft_rdma: bool = true,
    draft_rdma_bf16: bool = false,
    // the last pass on the host: each stream's drafts and confidences (`steps` of them)
    streams: usize = 0,
    steps: usize = 0,
    drafts: [max_streams][max_block]i64 = undefined,
    confs: [max_streams][max_block]f32 = undefined,

    /// Every buffer for passes of up to max_rows rows and absorbs of up to a ring of rows; the Markov loop's cached
    /// bias rows (Markov.fill, at load as served) for rank s.rank of s.world.
    pub fn init(e: *const Engine, a: *prompt.Arena, sp: plan.Split) !Drafter {
        const c = e.c;
        const ds = e.w.dspark orelse return error.NoDrafter;
        if (ds.blocks.len > max_stages or c.dspark_block > max_block or c.dspark_block == 0) return error.DrafterTooLarge;
        const d = c.hidden;
        const hc = c.hc;
        const hd = c.head_dim;
        const R = max_rows;
        const b0 = ds.blocks[0];
        const hl = b0.wq_b.n / hd; // the blocks' heads (TP2's on a 2D node too: TP2 inside the pair)
        var dr: Drafter = undefined;
        dr.ds = ds;
        dr.n = c.dspark_block;
        dr.noise = c.dspark_noise;
        dr.topk = c.draft_top_k;
        dr.slots_moe = c.draft_top_k + 1;
        dr.taps_w = c.dspark_taps.slice().len * d;
        dr.streams = 0;
        dr.steps = 0;
        dr.side = null;
        dr.side_join = null;
        dr.sink = null;
        dr.side_out = false;
        dr.par = null;
        dr.par_fork = null;
        dr.par_join = null;
        dr.out_pinned = null;
        dr.conf_pinned = null;
        dr.graphs = null;
        dr.draft_rdma = if (std.c.getenv("TF_DS_DRAFT_RDMA")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        dr.draft_rdma_bf16 = if (std.c.getenv("TF_DS_DRAFT_RDMA_BF16")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
        if (!dr.draft_rdma) std.log.info("dsv41: DSpark gathers on NCCL (TF_DS_DRAFT_RDMA=0)", .{});
        dr.rows = try a.take(6 * R * 8);
        dr.bidx = try a.take(R * pick_pad * 8);
        dr.wlo = try a.take(8);
        try prompt.fill(e, dr.wlo, 0, 8);
        dr.h = try a.take(R * hc * d * 2);
        dr.h_alt = try a.take(R * hc * d * 2);
        dr.x = try a.take(R * d * 2);
        dr.part = try a.take(R * tri_basic.hc_blocks * 32 * 4);
        dr.pre = try a.take(R * hc * 4);
        dr.pre_a = try a.take(R * hc * 4);
        dr.pre_f = try a.take(R * hc * 4);
        dr.post = try a.take(R * hc * 4);
        dr.comb = try a.take(R * hc * hc * 4);
        dr.qa = try a.take(R * b0.wq_a.n * 2);
        dr.ykv = try a.take(R * hd * 2);
        dr.qr = try a.take(R * b0.wq_a.n * 2);
        dr.xhq = try a.take(R * b0.wq_b.k * 2);
        dr.q = try a.take(R * hl * hd * 2);
        dr.kvb = try a.take(R * hd * 2);
        dr.o = try a.take(R * hl * hd * 2);
        dr.pm_ = try a.take(R * hl * tri_attn.attn_splits * 4);
        dr.pl_ = try a.take(R * hl * tri_attn.attn_splits * 4);
        dr.po_ = try a.take(R * hl * tri_attn.attn_splits * hd * 4);
        dr.u = try a.take(R * b0.groups * b0.wo_a[0].n * 2);
        dr.xb = try a.take(R * b0.wo_b.k * 2);
        dr.pa = try a.take(R * d * 4);
        // TP=1 (no 2D split): stageGather is .local and gatherF32 skips dst == src, so alias ga/gm onto pa/pm
        // (round.zeroCopyGather: pa/pm are only rewritten after the pending post naming ga/gm is consumed)
        dr.ga = if (round.zeroCopyGather(e.world, e.two != null)) dr.pa else try a.take(e.world * R * d * 4);
        const ne: usize = b0.experts.count - 1;
        dr.gl = try a.take(@max(16 * (d / 256), R) * ne * 4);
        dr.xf = try a.take(R * d * 4);
        dr.gate_f = @splat(0);
        for (ds.blocks, 0..) |lay, j| {
            dr.gate_f[j] = try a.take(ne * d * 4);
            try e.ops.f16ToF32(e.s, lay.gate_w, dr.gate_f[j], ne * d);
        }
        dr.pick = try a.take(R * dr.slots_moe * 4);
        dr.mw = try a.take(R * dr.slots_moe * 4);
        dr.pm = try a.take(R * d * 4);
        dr.gm = if (round.zeroCopyGather(e.world, e.two != null)) dr.pm else try a.take(e.world * R * d * 4);
        // Model._moe_scratch(("moe", top-k + 1, the stages' experts, decode)): one decode scratch of their own
        dr.mxs = .{};
        if (c.quant == .fp8_mxfp4) {
            dr.xsd = std.mem.zeroes(exl3_experts.DecodeScratch);
            dr.xs = std.mem.zeroes(exl3_experts.Scratch);
            dr.mxs = try prompt.initMxfp4Scratch(e, a, R, dr.topk, b0.experts.dims, b0.experts.width, b0.experts.count - 1);
        } else {
            dr.xsd = try prompt.decodeScratch(e, a, b0.experts, dr.slots_moe);
            const ex = b0.experts;
            const sz = exl3_experts.Scratch.sizes(R, dr.slots_moe, ex.dims, ex.width, ex.count);
            dr.xs.rows = R;
            dr.xs.slots = dr.slots_moe;
            inline for (.{ "xg", "xu", "xd", "z", "no_y", "ids", "count", "counts", "members", "work_gu", "work_d" }, 0..) |f, j| {
                @field(dr.xs, f) = try a.take(sz[j]);
            }
        }
        dr.xc = try a.take(R * d * 2);
        dr.xn = try a.take(R * d * 2);
        dr.local = try a.take(R * e.w.head.n * 4);
        // the Markov loop: every token's slot -1 (none), then the cached rows of the first 256 frequent tokens
        const none = try a.take(c.vocab * 4);
        try e.d.check(e.d.api.cuMemsetD32Async(none, 0xffffffff, c.vocab, e.s.handle), "cuMemsetD32Async");
        dr.mk1 = null;
        if (e.two) |tw| {
            dr.mk = try draft2d.markov(c.*, tw, ds.markov_head, ds.markov_embed, none);
        } else if (e.world == 1) {
            dr.mk = try tri_markov.Markov.init(c.*, .{ .rank = 0, .world = 2 }, ds.markov_head, ds.markov_embed, none);
            dr.mk.lg_w = c.vocab;
            var mk1 = try tri_markov.Markov.init(c.*, .{ .rank = 1, .world = 2 }, ds.markov_head, ds.markov_embed, none);
            mk1.lg_w = c.vocab;
            dr.mk1 = mk1;
        } else {
            dr.mk = try tri_markov.Markov.init(c.*, sp, ds.markov_head, ds.markov_embed, none);
        }
        const k = markov_tokens.cached.len;
        const tok = try a.take(k * 8);
        try prompt.upload(e, tok, &markov_tokens.cached, k * 8);
        const cache = try a.take(k * dr.mk.cols * 2);
        const slot = try a.take(c.vocab * 4);
        {
            const host = try std.heap.page_allocator.alloc(i32, c.vocab);
            defer std.heap.page_allocator.free(host);
            @memset(host, -1);
            for (markov_tokens.cached, 0..) |t, j| host[@intCast(t)] = @intCast(j);
            try prompt.upload(e, slot, host.ptr, c.vocab * 4);
            try e.s.synchronize(); // (the host table is freed next)
        }
        try dr.mk.fill(e.t, tok, k, cache, slot);
        if (dr.mk1) |*mk1| {
            const cache1 = try a.take(k * mk1.cols * 2);
            try mk1.fill(e.t, tok, k, cache1, slot);
        }
        dr.msc = .{
            .pv = try a.take(max_streams * dr.mk.n_part * 4),
            .pi = try a.take(max_streams * dr.mk.n_part * 4),
            .send = try a.take(max_streams * 4 * 4),
            .stage = try a.take(max_streams * dr.mk.cols * 2),
        };
        try prompt.fill(e, dr.msc.send, 0, max_streams * 4 * 4);
        dr.mg = try a.take(dr.mk.world * max_streams * 4 * 4);
        try prompt.fill(e, dr.mg, 0, dr.mk.world * max_streams * 4 * 4);
        dr.out = try a.take(max_streams * (max_block + 1) * 8);
        // the confidence head
        const rank = c.markov_rank;
        dr.embs = try a.take(R * rank * 2);
        dr.xcf = try a.take(R * d * 4);
        dr.ef = try a.take(R * rank * 4);
        dr.conf_in = try a.take(R * (d + rank) * 4);
        dr.confw = try a.take((d + rank) * 4);
        try e.ops.f16ToF32(e.s, ds.conf, dr.confw, d + rank);
        dr.conf = try a.take(R * 4);
        // absorbs
        const ring = c.window + ring_extra;
        dr.at = try a.take(ring * dr.taps_w * 2);
        dr.ay = try a.take(ring * d * 2);
        dr.ax = try a.take(ring * d * 2);
        dr.ak = @splat(0);
        for (0..ds.blocks.len) |j| dr.ak[j] = try a.take(ring * hd * 2);
        dr.ao = try a.take(ring * hd * 2);
        dr.apos = try a.take(ring * 8);
        dr.arows = try a.take(ring * 8);
        // pinned readback staging (best effort: pass falls back to pageable copies without it)
        {
            var pinned_ptr: ?*anyopaque = null;
            if (e.d.api.cuMemHostAlloc(&pinned_ptr, max_streams * (max_block + 1) * 8, cuda.abi.host_alloc_portable) == cuda.abi.success) {
                if (pinned_ptr) |p| dr.out_pinned = @ptrCast(@alignCast(p));
            }
            pinned_ptr = null;
            if (e.d.api.cuMemHostAlloc(&pinned_ptr, max_streams * max_block * 4, cuda.abi.host_alloc_portable) == cuda.abi.success) {
                if (pinned_ptr) |p| dr.conf_pinned = @ptrCast(@alignCast(p));
            }
        }
        // TF_DS_HC_SIDE: the drafter's own side/par streams (round.Round's for the target, the same switch)
        if (std.c.getenv("TF_DS_HC_SIDE")) |v| if (!std.mem.eql(u8, std.mem.span(v), "0")) {
            dr.side = try cuda.Stream.init(e.d, true);
            dr.side_join = try cuda.Event.init(e.d, false);
            dr.sink = .{ .s = dr.side.?, .fork = try cuda.Event.init(e.d, false) };
            dr.par = try cuda.Stream.init(e.d, true);
            dr.par_fork = try cuda.Event.init(e.d, false);
            dr.par_join = try cuda.Event.init(e.d, false);
        };
        return dr;
    }

    fn row(dr: *const Drafter, i: usize) u64 {
        return dr.rows + i * max_rows * 8;
    }

    /// A stage's partials [R, D] fp32 gathered into [world, R, D] fp32 by stageGather's route: on TP2 with the
    /// ring open and TF_RDMA_BF16 on, the fused BF16 ring gather exactly as round.gatherDecode calls it
    /// (src and dst the same fixed fp32 buffers; the ring kernels narrow on stage and widen on collect, on the
    /// pass stream, so a pass graph captures them as round's graphs do). Both ranks narrow the same partials
    /// the same way, so the gathered rows agree bit for bit across ranks as the fp32 gather's did.
    fn gatherStage(dr: *const Drafter, e: *const Engine, src: u64, dst: u64, R: usize, d: usize) !void {
        const count = R * d;
        switch (stageGather(e.world, e.two != null, if (e.ring) |r| r.s.max_bytes else null, count, dr.draft_rdma, dr.draft_rdma_bf16 and round.rdma_bf16)) {
            .pair => try e.two.?.pairGather(e, src, dst, R, d, 4),
            .bf16_ring => try e.ring.?.gatherBf16(e.s, src, count, dst),
            .nccl => try e.comm.allGather(src, dst, count, .f32, e.s),
            .local, .f32 => try e.gatherF32(src, dst, count),
        }
    }

    /// absorb's per-stage kv norm-ropes of `rows` rows into each stage's ring plane `rings[j]` (ring_rows rows
    /// a plane) at dr.arows: TF_DS_ABSORB_FUSE (default on) runs them as one PDL launch (kvNormRopeMulti, the
    /// FP8 path's CUDA kv body at its own geometry) on fp8_mxfp4 at the fused shapes; =0, EXL3, or an off-shape
    /// keeps the launch-a-stage loop. dr.ao (shared, unread) ends with the last stage's rows either way.
    fn absorbKeys(dr: *Drafter, e: *const Engine, rings: [max_stages]u64, ring_rows: usize, rows: usize) !void {
        const S = dr.ds.blocks.len;
        if (ops_mod.absorb_fuse and e.c.quant == .fp8_mxfp4 and S > 0 and S <= 4 and ops_mod.Ops.kvFusedOk(e.c.head_dim, e.c.rope_dim)) {
            var a: ops_mod.Ops.KvNormRopeMulti = .{ .cos = e.plain.cos, .sin = e.plain.sin, .pos = dr.apos, .slot_of = dr.arows, .out = dr.ao, .eps = e.c.eps, .d = @intCast(e.c.head_dim), .rd = @intCast(e.c.rope_dim), .quant = 1, .out_stage = @intCast(S - 1) };
            for (dr.ds.blocks, 0..) |lay, j| a.stages[j] = .{ .y = dr.ak[j], .w = lay.kv_norm, .ring = rings[j] };
            return e.ops.kvNormRopeMulti(e.s, a, rows, S);
        }
        for (dr.ds.blocks, 0..) |lay, j| {
            try tri_norm.kvNormRope(e.t, dr.ak[j], lay.kv_norm, e.plain.cos, e.plain.sin, dr.apos, rings[j], ring_rows, dr.arows, e.c.eps, true, e.c.rope_dim, dr.ao, rows, e.c.head_dim);
        }
    }

    /// Drafter.absorb into slot `slot`'s view: the target's taps rows of positions start .. start + n - 1 (bf16
    /// [n, taps * D], contiguous) into every stage's ring, the last ring rows of them: main_x = RMSNorm(main_proj @
    /// taps), each stage's wkv of it normed and roped into its ring row (position % ring).
    pub fn absorb(dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *Pool, slot: usize, taps: u64, n: usize, start: usize) !void {
        if (n == 0 or slot >= pool.slots) return error.BadAbsorb;
        const keep = @min(n, pool.ring);
        if (keep > 128) return notPorted(@src()); // main_proj's prompt GEMM (the served lane's replay keeps 128 rows)
        const first = start + n - keep;
        var pos: [max_absorb * 9]i64 = undefined;
        var rows: [max_absorb * 9]i64 = undefined;
        for (0..keep) |r| {
            pos[r] = @intCast(first + r);
            rows[r] = @intCast((first + r) % pool.ring);
        }
        try prompt.upload(e, dr.apos, &pos, keep * 8);
        try prompt.upload(e, dr.arows, &rows, keep * 8);
        try dr.mainKeys(e, ch, taps + (n - keep) * dr.taps_w * 2, keep);
        var views: [max_stages]u64 = @splat(0);
        for (0..dr.ds.blocks.len) |j| views[j] = pool.view(j, slot);
        try dr.absorbKeys(e, views, pool.ring, keep);
        pool.absorbed[slot] = start + n;
    }

    /// Drafter.absorb_many: every item's rows in one pass over the pool's planes (ring row slot * ring + position %
    /// ring); the caller sets each slot's `absorbed` (eager: the kept length, known after sampling).
    pub fn absorbMany(dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *const Pool, items: []const Item) !void {
        var n: usize = 0;
        var pos: [max_absorb]i64 = undefined;
        var rows: [max_absorb]i64 = undefined;
        // Zero-copy fast path: the items' taps already tile one contiguous run in order (a single item
        // always; a verify round's windows when they cover rd.taps back to back): mainKeys reads them in
        // place instead of a copyRows a item into dr.at. Any gap, overlap or reordering keeps the copy.
        var tiled = items.len > 0;
        for (1..items.len) |i| {
            if (items[i].taps != items[i - 1].taps + items[i - 1].n * dr.taps_w * 2) tiled = false;
        }
        for (items) |it| {
            if (it.slot >= pool.slots or n + it.n > max_absorb) return error.BadAbsorb;
            if (!tiled) try e.ops.copyRows(e.s, it.taps, dr.taps_w * 2, dr.at + n * dr.taps_w * 2, dr.taps_w * 2, dr.taps_w * 2, it.n);
            for (0..it.n) |r| {
                const p = it.start + r;
                pos[n + r] = @intCast(p);
                rows[n + r] = @intCast(it.slot * pool.ring + p % pool.ring);
            }
            n += it.n;
        }
        if (n == 0) return;
        try prompt.upload(e, dr.apos, &pos, n * 8);
        try prompt.upload(e, dr.arows, &rows, n * 8);
        try dr.mainKeys(e, ch, if (tiled) items[0].taps else dr.at, n);
        try dr.absorbKeys(e, pool.rings, pool.slots * pool.ring, n);
    }

    /// main_x = RMSNorm(main_proj @ taps) of n rows, then every stage's wkv of it (stage_kv: one group).
    fn mainKeys(dr: *Drafter, e: *const Engine, ch: *const Chunk, taps: u64, n: usize) !void {
        const c = e.c;
        const d = c.hidden;
        const hd = c.head_dim;
        try prompt.grouped(e, ch, n, &.{dr.ds.main_proj}, &.{taps}, &.{dr.taps_w}, &.{dr.ay}, &.{d}, &.{.bf16});
        try tri_basic.rmsnorm(e.t, dr.ay, d, dr.ds.main_norm, dr.ax, d, c.eps, n, d);
        const S = dr.ds.blocks.len;
        var ls: [max_stages]weights.Linear = undefined;
        var xs: [max_stages]u64 = undefined;
        var ldxs: [max_stages]usize = undefined;
        var ldos: [max_stages]usize = undefined;
        var types: [max_stages]exl3_linear.DType = undefined;
        for (dr.ds.blocks, 0..) |lay, j| {
            ls[j] = lay.wkv;
            xs[j] = dr.ax;
            ldxs[j] = d;
            ldos[j] = hd;
            types[j] = .bf16;
        }
        try prompt.grouped(e, ch, n, ls[0..S], xs[0..S], ldxs[0..S], dr.ak[0..S], ldos[0..S], types[0..S]);
    }

    /// BatchDraftGraph.run for N streams (tokens at positions q0 in slots): each stream's `steps` drafts and their
    /// confidences into drafts / confs. Each slot's rings hold its positions before q0 (absorbed).
    pub fn pass(dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *const Pool, tokens: []const i64, q0: []const i64, slots: []const i64, steps: usize, probe: ?Probe) !void {
        const N = tokens.len;
        const n = dr.n;
        const R = N * n;
        if (N == 0 or N > max_streams or R > max_rows or q0.len != N or slots.len != N) return notPorted(@src());
        if (steps == 0 or steps > n) return error.BadDraftPass;
        // _body's index rows: ids [token, noise ...], positions q0 + j, window positions q0 - 1, ring bases
        var hv: [6 * max_rows]i64 = @splat(0);
        var hb: [max_rows * pick_pad]i64 = @splat(-1);
        const bw: usize = if (R > tri.decode_rows) pick_pad else n; // the pick list's columns
        for (0..N) |i| {
            if (slots[i] < 0 or slots[i] >= pool.slots) return error.BadSlot;
            for (0..n) |j| {
                const r = i * n + j;
                hv[0 * max_rows + r] = if (j == 0) tokens[i] else dr.noise;
                hv[1 * max_rows + r] = q0[i] + @as(i64, @intCast(j));
                hv[2 * max_rows + r] = q0[i] - 1;
                hv[3 * max_rows + r] = slots[i] * @as(i64, @intCast(pool.ring));
                hv[4 * max_rows + r] = 0;
                hv[5 * max_rows + r] = -1;
                for (0..n) |k| hb[r * bw + k] = @intCast(i * n + k);
            }
        }
        try prompt.upload(e, dr.rows, &hv, hv.len * 8);
        try prompt.upload(e, dr.bidx, &hb, R * bw * 8);
        // the Markov loop's out [N, steps + 1]: each stream's last token first
        const ts = steps + 1;
        var ho: [max_streams * (max_block + 1)]i64 = @splat(0);
        for (0..N) |i| ho[i * ts] = tokens[i];
        try prompt.upload(e, dr.out, &ho, N * ts * 8);
        if (dr.graphs != null and probe == null) try dr.graphs.?.run(dr, e, ch, pool, N, steps) else try dr.body(e, ch, pool, N, steps, probe);
        // one host read: the drafts and the confidences (pinned async staging + the pass's only sync
        // when init got pinned memory; else the pageable sync-then-copy as ever)
        var hc: [max_streams * max_block]f32 = undefined;
        if (dr.out_pinned != null and dr.conf_pinned != null) {
            try e.d.check(e.d.api.cuMemcpyDtoHAsync_v2(dr.out_pinned.?, dr.out, N * ts * 8, e.s.handle), "cuMemcpyDtoHAsync");
            try e.d.check(e.d.api.cuMemcpyDtoHAsync_v2(dr.conf_pinned.?, dr.conf, N * steps * 4, e.s.handle), "cuMemcpyDtoHAsync");
            try e.s.synchronize();
            @memcpy(ho[0 .. N * ts], dr.out_pinned.?[0 .. N * ts]);
            @memcpy(hc[0 .. N * steps], dr.conf_pinned.?[0 .. N * steps]);
        } else {
            try e.s.synchronize();
            try e.d.check(e.d.api.cuMemcpyDtoH_v2(&ho, dr.out, N * ts * 8), "cuMemcpyDtoH");
            try e.d.check(e.d.api.cuMemcpyDtoH_v2(&hc, dr.conf, N * steps * 4), "cuMemcpyDtoH");
        }
        for (0..N) |i| for (0..steps) |j| {
            dr.drafts[i][j] = ho[i * ts + 1 + j];
            dr.confs[i][j] = hc[i * steps + j];
        };
        dr.streams = N;
        dr.steps = steps;
    }

    /// The pass's device work for N streams of `steps` drafts, from the rows' embeddings to the confidence head (its
    /// inputs uploaded: the index rows, the pick lists, the Markov loop's first column): what a pass graph captures.
    fn body(dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *const Pool, N: usize, steps: usize, probe: ?Probe) !void {
        const c = e.c;
        const t = e.t;
        const n = dr.n;
        const R = N * n;
        const d = c.hidden;
        // the streams: every row's token embedding in each stream, pre (1, 0, 0, 0)
        try tri_basic.embedInit(t, e.w.embed, dr.row(0), dr.h, dr.pre, R, d, c.hc);
        // _stages_fused
        var h = dr.h;
        var spare = dr.h_alt;
        var pre = dr.pre;
        var pre_f = dr.pre_f;
        var pending: ?u64 = null;
        for (dr.ds.blocks, 0..) |lay, j| {
            h = try dr.mix(e, h, &spare, &pending, lay.hc_attn, pre, lay.attn_norm, dr.pre_a, R);
            try Probe.check(probe, .attn_in, j, dr.x);
            try Probe.check(probe, .attn_ring, j, pool.rings[j]);
            try dr.attention(e, ch, pool, j, R);
            try Probe.check(probe, .attn_out, j, dr.pa);
            try dr.gatherStage(e, dr.pa, dr.ga, R, d);
            try Probe.check(probe, .attn_gather, j, dr.ga);
            pending = dr.ga;
            h = try dr.mix(e, h, &spare, &pending, lay.hc_ffn, dr.pre_a, lay.ffn_norm, pre_f, R);
            try Probe.check(probe, .moe_in, j, dr.x);
            try dr.moe(e, ch, j, R);
            try Probe.check(probe, .moe_out, j, dr.pm);
            try dr.gatherStage(e, dr.pm, dr.gm, R, d);
            try Probe.check(probe, .moe_gather, j, dr.gm);
            pending = dr.gm;
            std.mem.swap(u64, &pre, &pre_f);
        }
        try dr.joinSide(e); // (a pass ends joined: the final post and the head read the side work's post/comb/pre)
        if (e.world == 1) {
            try e.ops.hcPostW1(e.s, dr.gm, h, dr.post, dr.comb, h, R, d);
        } else if (e.two == null and ops_mod.native_hc and ops_mod.Ops.hcNativeOk(e.world, d) and (dr.gm | h) % 16 == 0) {
            // TF_DS_NATIVE_HC (default on): _hc_post as one native PDL launch, as round.zig postPending.
            try e.ops.hcPostNative(e.s, dr.gm, e.world, h, dr.post, dr.comb, h, R, d);
        } else {
            try tri_basic.hcPost(t, dr.gm, h, dr.post, dr.comb, h, e.world, R, d);
        }
        const S = dr.ds.blocks.len;
        try Probe.check(probe, .stages_h, S, h);
        try Probe.check(probe, .stages_pre, S, pre);
        // the head on every row (this rank's columns: the Markov loop scores them without a gather)
        try tri_basic.collapse(t, h, pre, dr.xc, R, d);
        try tri_basic.rmsnorm(t, dr.xc, d, dr.ds.norm, dr.xn, d, c.eps, R, d);
        try prompt.grouped(e, ch, R, &.{e.w.head}, &.{dr.xn}, &.{d}, &.{dr.local}, &.{e.w.head.n}, &.{.f32});
        try Probe.check(probe, .local, S, dr.local);
        // the Markov loop: out [N, steps + 1], each stream's last token first
        const ts = steps + 1;
        if (dr.mk1) |mk1| {
            for (0..steps) |i| {
                var sc0 = dr.msc;
                sc0.send = dr.mg;
                _ = try dr.mk.localBest(t, dr.local, dr.out, ts, N, n, i, sc0);
                var sc1 = dr.msc;
                sc1.send = dr.mg + N * 4 * 4;
                _ = try mk1.localBest(t, dr.local + 4 * dr.mk.n_cols, dr.out, ts, N, n, i, sc1);
                try dr.mk.pick(t, dr.mg, 2, dr.out, ts, N, i);
            }
        } else {
            var g: MarkovGather = .{ .e = e, .dst = dr.mg, .nccl_only = !dr.draft_rdma and e.two == null and e.world > 1 };
            try dr.mk.steps(t, dr.local, dr.out, ts, N, n, steps, dr.msc, .{ .ctx = &g, .run = MarkovGather.run });
        }
        try Probe.check(probe, .markov, S, dr.out);
        // the confidence head: [xc (fp32), the embedding rows the steps read (fp32)] @ conf^T, a stream's first steps rows
        const rank = c.markov_rank;
        const w = d + rank;
        try e.d.check(e.d.api.cuMemsetD8Async(ch.invalid, 0, 4, e.s.handle), "cuMemsetD8Async");
        if (ops_mod.conf_fuse and steps <= n) {
            // TF_DS_CONF_FUSE (default on): the gathers, widenings, copies and xv below (2 * N + 4 launches)
            // as one launch; embs and ch.invalid keep their bytes, conf the same dot in a fixed tree order
            // (not cuBLAS's, so the last ulps can differ). =0 restores the chain.
            try e.ops.dsparkConf(e.s, dr.xc, dr.ds.markov_embed, dr.out, dr.confw, dr.conf, dr.embs, ch.invalid, N, steps, n, ts, d, rank, c.vocab);
            return;
        }
        for (0..N) |i| {
            try e.ops.gatherRows(e.s, dr.ds.markov_embed, c.vocab, dr.out + i * ts * 8, dr.embs + i * steps * rank * 2, rank * 2, steps, ch.invalid);
            try e.ops.toF32(e.s, dr.xc + i * n * d * 2, dr.xcf + i * steps * d * 4, steps * d);
        }
        try e.ops.toF32(e.s, dr.embs, dr.ef, N * steps * rank);
        try e.ops.copyRows(e.s, dr.xcf, d * 4, dr.conf_in, w * 4, d * 4, N * steps);
        try e.ops.copyRows(e.s, dr.ef, rank * 4, dr.conf_in + d * 4, w * 4, rank * 4, N * steps);
        try e.blas.xv(dr.conf_in, dr.confw, dr.conf, N * steps, w);
    }

    /// The main stream waits for the side work forked so far (round.Round.joinSide).
    fn joinSide(dr: *Drafter, e: *const Engine) !void {
        if (!dr.side_out) return;
        try e.s.wait(dr.side_join.?);
        dr.side_out = false;
    }

    /// pre_mix of _stages_fused: hc_pre2 of the streams h with the pending gathered partials posted in (into the spare
    /// buffer, which becomes the streams); returns the streams. With TF_DS_HC_SIDE the mixes' Sinkhorn half
    /// runs on dr.side as the target's mixes do (round.zig mix): forked behind this mix, joined at the next
    /// one (and before the final post in body), the same kernels and inputs, so the same bytes.
    fn mix(dr: *Drafter, e: *const Engine, h: u64, spare: *u64, pending: *?u64, params: [3]u64, pre_in: u64, norm: u64, pre_out: u64, R: usize) !u64 {
        const c = e.c;
        try dr.joinSide(e);
        defer if (dr.side) |s| if (dr.side_join.?.record(s)) {
            dr.side_out = true;
        } else |_| {};
        if (pending.*) |gp| {
            // TF_DS_HC_W1_FUSE (default on): move WORLD=1 _hc_mix_part + _hc_sinkhorn onto dr.sink (round.zig mix)
            if (e.world == 1) {
                if (round.hcW1FuseCollapse()) {
                    // TF_DS_HC_W1_FUSE=2 (opt-in A/B): post+collapse+RMSNorm fused, finish already done.
                    try e.ops.hcPostCollapseNormW1(e.s, gp, h, dr.post, dr.comb, pre_in, norm, spare.*, dr.x, c.eps, R, c.hidden);
                    const out = try tri_hc.hcPre2SideW1(e.t, spare.*, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, dr.x, pre_out, dr.post, dr.comb, dr.part, dr.sink, true, R, c.hidden);
                    pending.* = null;
                    spare.* = h;
                    return out;
                }
                try e.ops.hcPostW1(e.s, gp, h, dr.post, dr.comb, spare.*, R, c.hidden);
                const out = if (ops_mod.hc_w1_fuse)
                    try tri_hc.hcPre2SideW1(e.t, spare.*, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, dr.x, pre_out, dr.post, dr.comb, dr.part, dr.sink, false, R, c.hidden)
                else
                    try tri_hc.hcPre2(e.t, spare.*, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, dr.x, pre_out, dr.post, dr.comb, dr.part, null, dr.sink, R, c.hidden);
                pending.* = null;
                spare.* = h;
                return out;
            }
            const posted: tri_hc.Posted = .{ .gathered = gp, .world = e.world, .h_out = spare.* };
            // TF_DS_NATIVE_HC (default on), as round.zig mix: hc_dots' main-stream pair as one native pass.
            const out = if (e.two == null and dr.sink != null and tri_hc.nativeHcOk(e.world, c.hidden, gp, h, spare.*, dr.x, norm))
                try tri_hc.hcPre2NativePost(e.t, e.ops, h, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, dr.x, pre_out, dr.post, dr.comb, dr.part, posted, dr.sink.?, R, c.hidden)
            else
                try tri_hc.hcPre2(e.t, h, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, dr.x, pre_out, dr.post, dr.comb, dr.part, posted, dr.sink, R, c.hidden);
            pending.* = null;
            spare.* = h;
            return out;
        }
        return tri_hc.hcPre2(e.t, h, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, dr.x, pre_out, dr.post, dr.comb, dr.part, null, dr.sink, R, c.hidden);
    }

    /// BatchDraftGraph._attention (fused): stage j's attention partial pa [R, D] fp32 from its mixed rows x.
    fn attention(dr: *Drafter, e: *const Engine, ch: *const Chunk, pool: *const Pool, j: usize, R: usize) !void {
        const c = e.c;
        const t = e.t;
        const lay = dr.ds.blocks[j];
        const hd = c.head_dim;
        const rd = c.rope_dim;
        const hl = lay.wq_b.n / hd; // the block's heads (TP2's on a 2D node too)
        const rope = e.plain; // a window-only stage (Model._cs: ratio 0)
        const pos = dr.row(1);
        const split_h = c.quant == .fp8_mxfp4 and hl == 64;
        const hh: usize = if (split_h) 32 else hl;
        const q0 = dr.q;
        const q1 = dr.q + R * hh * hd * 2;
        const o0 = dr.o;
        const o1 = dr.o + R * hh * hd * 2;
        // attn_in(comp=False): wq_a and wkv, one group
        try prompt.grouped(e, ch, R, &.{ lay.wq_a, lay.wkv }, &.{ dr.x, dr.x }, &.{ c.hidden, c.hidden }, &.{ dr.qa, dr.ykv }, &.{ lay.wq_a.n, hd }, &.{ .bf16, .bf16 });
        if (c.quant == .fp8_mxfp4) {
            try tri_basic.rmsnorm(t, dr.qa, lay.wq_a.n, lay.q_norm, dr.qr, lay.wq_a.n, c.eps, R, lay.wq_a.n);
            const q_rope: exl3_linear.RopeOut = .{ .cos = rope.cos, .sin = rope.sin, .pos = pos, .hd = @intCast(hd), .rd = @intCast(rd) };
            if (split_h) {
                const wb = Engine.splitLinearHalf(lay.wq_b);
                var qc = [_]exl3_linear.Call{
                    .{ .layer = wb[0], .x = dr.qr, .ldx = @intCast(lay.wq_a.n), .x_dtype = .bf16, .xh = 0, .y = q0, .ldy = @intCast(hh * hd), .y_dtype = .bf16, .counters = 0, .rope = q_rope },
                    .{ .layer = wb[1], .x = dr.qr, .ldx = @intCast(lay.wq_a.n), .x_dtype = .bf16, .xh = 0, .y = q1, .ldy = @intCast(hh * hd), .y_dtype = .bf16, .counters = 0, .rope = q_rope },
                };
                try prompt.groupedRotated(e, ch, R, &qc);
            } else {
                var qc = [_]exl3_linear.Call{.{ .layer = lay.wq_b, .x = dr.qr, .ldx = @intCast(lay.wq_a.n), .x_dtype = .bf16, .xh = 0, .y = dr.q, .ldy = @intCast(lay.wq_b.n), .y_dtype = .bf16, .counters = 0, .rope = q_rope }};
                try prompt.groupedRotated(e, ch, R, &qc);
            }
        } else {
            // q_proj with rope (rot_q): q's RMSNorm writes wq_b's rotated rows; wq_b's epilogue applies q's RoPE
            const rot = [_]tri_norm.Rot{.{ .suh = lay.wq_b.suh, .h = dr.xhq }};
            try tri_norm.rmsnormRot(t, dr.qa, lay.wq_a.n, lay.q_norm, c.eps, &rot, dr.qr, lay.wq_a.n, R, lay.wq_a.n);
            var qc = [_]exl3_linear.Call{.{ .layer = lay.wq_b, .x = 0, .ldx = 0, .x_dtype = .bf16, .xh = dr.xhq, .y = dr.q, .ldy = @intCast(lay.wq_b.n), .y_dtype = .bf16, .counters = 0, .rope = .{ .cos = rope.cos, .sin = rope.sin, .pos = pos, .hd = @intCast(hd), .rd = @intCast(rd) } }};
            try prompt.groupedRotated(e, ch, R, &qc);
        }
        // the block rows' keys: normed and roped, stored nowhere (ring row -1)
        const plane_rows = pool.slots * pool.ring;
        if (c.quant == .fp8_mxfp4) {
            try fp8_linear.kvNormRope(e.fp8.?, e.s, dr.ykv, lay.kv_norm, rope.cos, rope.sin, pos, pool.rings[j], plane_rows, dr.row(5), c.eps, true, rd, dr.kvb, R, hd);
        } else {
            try tri_norm.kvNormRope(t, dr.ykv, lay.kv_norm, rope.cos, rope.sin, pos, pool.rings[j], plane_rows, dr.row(5), c.eps, true, rd, dr.kvb, R, hd);
        }
        // each row sees its stream's 128 newest absorbed positions (to q0 - 1) and every block row of its stream
        const attn_base: tri_attn.Attn = .{
            .q = q0,
            .out = o0,
            .rows = R,
            .h = hh,
            .hd = hd,
            .sink = lay.sink,
            .wsrc = pool.rings[j],
            .wsrc_rows = plane_rows,
            .wlo = dr.wlo,
            .ring = true,
            .comp = .{ .bf16 = dr.kvb },
            .idx = dr.bidx,
            .n_idx = dr.n,
            .pos = dr.row(2),
            .scale = prompt.scale(hd),
            .window = c.window,
            .wbase = dr.row(3),
            .cbase = dr.row(4),
            .ring_rows = pool.ring,
            .parts = .{ .pm = dr.pm_, .pl = dr.pl_, .po = dr.po_ },
        };
        const use_native_attn = c.quant == .fp8_mxfp4 and e.fp8 != null and round.nativeAttnOn() and (hd == 128 or hd == 512) and hl % 16 == 0 and (!split_h or hl % 32 == 0) and (rd == 64);
        if (use_native_attn) {
            var attn_native = attn_base;
            attn_native.h = hl;
            // pass() packs bidx with stride pick_pad (16) when R > tri.decode_rows, padded with -1.
            attn_native.n_idx = if (R > tri.decode_rows) pick_pad else dr.n;
            try fp8_linear.sparseAttnDecodeRopeBf16(e.fp8.?, e.s, attn_native, rope.cos, rope.sin, pos, split_h);
        } else {
            try tri_attn.sparseAttn(t, attn_base);
            if (split_h) {
                var attn_hi = attn_base;
                attn_hi.q = q1;
                attn_hi.out = o1;
                attn_hi.sink = lay.sink + hh * 4;
                try tri_attn.sparseAttn(t, attn_hi);
                try fp8_linear.ropeHeads(e.fp8.?, e.s, o0, rope.cos, rope.sin, pos, rd, true, R, hh, hd);
                try fp8_linear.ropeHeads(e.fp8.?, e.s, o1, rope.cos, rope.sin, pos, rd, true, R, hh, hd);
            } else if (c.quant == .fp8_mxfp4) {
                try fp8_linear.ropeHeads(e.fp8.?, e.s, dr.o, rope.cos, rope.sin, pos, rd, true, R, hl, hd);
            } else {
                try tri_norm.ropeHeads(t, dr.o, rope.cos, rope.sin, pos, rd, true, R, hl, hd);
            }
        }
        // wo_ab: wo_a's inputs rotated from o's column blocks, its epilogue writing wo_b's rotated rows; wo_b (fp32)
        const uw = lay.groups * lay.wo_a[0].n;
        const gw = hl * hd / lay.groups;
        if (c.quant == .fp8_mxfp4) {
            var xs: [8]u64 = undefined;
            var outs: [8]u64 = undefined;
            var lds: [8]usize = undefined;
            var oss: [8]usize = undefined;
            const half_g = lay.groups / 2;
            const o_ld = hh * hd;
            var col: usize = 0;
            for (lay.wo_a[0..lay.groups], 0..) |wo, gi| {
                xs[gi] = if (split_h) (if (gi < half_g) o0 else o1) + (gi % half_g) * gw * 2 else dr.o + gi * gw * 2;
                outs[gi] = dr.u + col * 2;
                lds[gi] = o_ld;
                oss[gi] = uw;
                col += wo.n;
            }
            const dts: [8]exl3_linear.DType = @splat(.bf16);
            try prompt.grouped(e, ch, R, lay.wo_a[0..lay.groups], xs[0..lay.groups], lds[0..lay.groups], outs[0..lay.groups], oss[0..lay.groups], dts[0..lay.groups]);
            try prompt.grouped(e, ch, R, &.{lay.wo_b}, &.{dr.u}, &.{uw}, &.{dr.pa}, &.{lay.wo_b.n}, &.{.f32});
        } else {
            var calls: [exl3_linear.gmax]exl3_linear.Call = undefined;
            var col: usize = 0;
            var off: usize = 0;
            for (lay.wo_a[0..lay.groups], 0..) |wo, gi| {
                calls[gi] = .{ .layer = wo, .x = dr.o + gi * gw * 2, .ldx = @intCast(hl * hd), .x_dtype = .bf16, .xh = ch.gxh + off * 2, .y = dr.u + col * 2, .ldy = @intCast(uw), .y_dtype = .bf16, .counters = try prompt.counterOf(ch, wo), .rot = .{ .suh = lay.wo_b.suh, .xh = dr.xb, .ldr = @intCast(lay.wo_b.k), .off = @intCast(col) } };
                col += wo.n;
                off += R * wo.k;
            }
            try exl3_linear.rotMany(e.lin, e.s, calls[0..lay.groups], R, true);
            try exl3_linear.glinear(e.lin, e.s, calls[0..lay.groups], R, ch.gz, true, true);
            var cb = [_]exl3_linear.Call{.{ .layer = lay.wo_b, .x = 0, .ldx = 0, .x_dtype = .bf16, .xh = dr.xb, .y = dr.pa, .ldy = @intCast(lay.wo_b.n), .y_dtype = .f32, .counters = 0 }};
            try prompt.groupedRotated(e, ch, R, &cb);
        }
    }

    /// Model.moe(lay, x, topk) of a pass's rows: the gate's chunk sums (rowmm_gate; past decode_rows rows the gate's fp32
    /// matmul), the routing at the stages' top-k with the shared expert in every row's last slot, the routed experts'
    /// decode path on the stages' own scratch.
    fn moe(dr: *Drafter, e: *const Engine, ch: *const Chunk, j: usize, R: usize) !void {
        const c = e.c;
        const lay = dr.ds.blocks[j];
        const ne: usize = lay.experts.count - 1;
        var kc: usize = 0;
        if (R <= tri.decode_rows) {
            kc = try tri_norm.rowmmGate(e.t, dr.x, c.hidden, lay.gate_w, dr.gl, R, c.hidden, ne);
        } else {
            // x.float() @ gate_w.float().t() through cuBLAS, then the plain routing
            try e.ops.toF32(e.s, dr.x, dr.xf, R * c.hidden);
            try e.blas.xwT(dr.xf, dr.gate_f[j], dr.gl, R, c.hidden, ne);
        }
        const routed = if (e.fp8 != null and round.nativeRouteOn())
            try fp8_linear.route(e.fp8.?, e.s, dr.gl, kc, lay.gate_b, dr.topk, c.routed_scaling, lay.experts.count - 1, dr.pick, dr.mw, R, ne, dr.slots_moe)
        else
            false;
        if (!routed) try tri_norm.route(e.t, dr.gl, kc, lay.gate_b, dr.topk, c.routed_scaling, lay.experts.count - 1, dr.pick, dr.mw, R, ne, dr.slots_moe);
        if (lay.experts.mxfp4 != null) {
            // The target round's decode window directly (mxfp4_experts.prompt forwards here at these
            // shapes): the BN=32 decode kernels, with the shared expert beside the routed ones on
            // dr.par under TF_DS_HC_SIDE (par_blas null: the FP8 shared kernels there; without par
            // the sequential shared of the prompt call, bit for bit). Drafts only steer acceptance,
            // so the decode path needs no output-parity proof against the chunk path.
            if (R <= 128 and R * dr.topk <= 768) {
                return mxfp4_experts.decode(e.mx.?, e.fp8.?, e.blas, null, e.s, dr.par, dr.par_fork, dr.par_join, lay.experts, dr.mxs, dr.x, c.hidden, dr.pick, dr.mw, dr.pm, R, dr.slots_moe, c.swiglu_limit);
            }
            return mxfp4_experts.prompt(e.mx.?, e.fp8.?, e.blas, e.s, ch.ws.w, lay.experts, dr.mxs, dr.x, c.hidden, dr.pick, dr.mw, dr.pm, R, dr.slots_moe, c.swiglu_limit);
        }
        // routed(): fewer than EXACT_ROWS rows take the decode window's fused path, more the chunk's (13+ streams)
        if (R < exl3_experts.exact_rows) return exl3_experts.decode(e.ex, e.s, lay.experts, dr.xsd, dr.x, c.hidden, dr.pick, dr.mw, dr.pm, R, c.swiglu_limit);
        try exl3_experts.prompt(e.ex, e.s, lay.experts, dr.xs, dr.x, c.hidden, dr.pick, dr.mw, dr.pm, R, c.swiglu_limit);
    }
};

/// Optional TF_DS_PARALLEL_DEPTH=k1,k2,k3,k4 override: returns the per-concurrency draft cap when set, else null.
pub fn parallelDepthCap(live: usize) ?usize {
    const raw = std.c.getenv("TF_DS_PARALLEL_DEPTH") orelse return null;
    var by = [_]usize{ 5, 5, 3, 3 };
    var it = std.mem.splitScalar(u8, std.mem.span(raw), ',');
    var idx: usize = 0;
    while (it.next()) |tok| : (idx += 1) {
        if (idx >= by.len) break;
        if (std.fmt.parseInt(usize, std.mem.trim(u8, tok, " "), 10)) |v| by[idx] = v else |_| {}
    }
    return by[@min(@max(live, 1), by.len) - 1];
}

/// MultiDecoder._depth: the most drafts a stream verifies in a round of `live` streams (TF_DS_PARALLEL_DEPTH unset:
/// 5, 5, 3, 3 for round_rows <= 64; full `drafts` up to round_rows / live - 1 when round_rows > 64, e.g. 96/128).
/// Optional TF_DS_PARALLEL_DEPTH=k1,k2,k3,k4 overrides `by` (e.g., 5,5,3,2 for EVICT-style C4 expert-union cap).
pub fn depth(live: usize, drafts: usize, round_rows: usize) usize {
    const by = [_]usize{ 5, 5, 3, 3 };
    const k = if (parallelDepthCap(live)) |cap| cap else if (round_rows > 64) drafts else by[@min(@max(live, 1), by.len) - 1];
    return @min(@min(k, drafts), (round_rows / @max(live, 1)) -| 1);
}

/// The batched pass's Markov steps for N drafting streams (BatchDraftGraph's `steps` under the served "conf" policy):
/// as deep as any round with N or more live streams may verify.
pub fn passSteps(n_streams: usize, slots: usize, drafts: usize, round_rows: usize, block: usize) usize {
    var s: usize = 0;
    var live = n_streams;
    while (live <= slots) : (live += 1) s = @max(s, depth(live, drafts, round_rows));
    return @max(1, @min(block, s));
}

/// The served ROUND_MS table (TF_DS_ROUND_MS unset): a round's forward ms by its rows, and DRAFT_MS.
pub const round_ms = [_]f64{ 30.0, 35.2, 39.9, 44.9, 48.6, 52.1, 55.6, 59.1, 62.7, 66.3, 69.6, 72.9, 75.5, 78.2, 81.3, 84.4, 87.5, 90.6, 93.7, 96.8, 99.9, 103.0, 106.1, 109.2 };
pub const draft_ms: f64 = 3.5;

/// Calibrated V14 2x GB300 fp8-mxfp4 forward curve (V13 measured: C1 D0 5.82 ms, native attention
/// unlocked at kk <= 512 and the Engram decode stall removed in V14): 128 entries, piecewise-linear
/// between the anchors 5.55 ms at R=1, 8.80 at R=16, 12.80 at R=32, 19.50 at R=64, 27.00 at R=96,
/// 35.00 at R=128. `gb300_fp8_draft_ms` is the per-step DSpark cost.
pub const gb300_fp8_round_ms = [_]f64{
    5.55,  5.77,  5.98,  6.20,  6.42,  6.63,  6.85,  7.07,
    7.28,  7.50,  7.72,  7.93,  8.15,  8.37,  8.58,  8.80,
    9.05,  9.30,  9.55,  9.80,  10.05, 10.30, 10.55, 10.80,
    11.05, 11.30, 11.55, 11.80, 12.05, 12.30, 12.55, 12.80,
    13.01, 13.22, 13.43, 13.64, 13.85, 14.06, 14.27, 14.48,
    14.68, 14.89, 15.10, 15.31, 15.52, 15.73, 15.94, 16.15,
    16.36, 16.57, 16.78, 16.99, 17.20, 17.41, 17.62, 17.82,
    18.03, 18.24, 18.45, 18.66, 18.87, 19.08, 19.29, 19.50,
    19.73, 19.97, 20.20, 20.44, 20.67, 20.91, 21.14, 21.38,
    21.61, 21.84, 22.08, 22.31, 22.55, 22.78, 23.02, 23.25,
    23.48, 23.72, 23.95, 24.19, 24.42, 24.66, 24.89, 25.12,
    25.36, 25.59, 25.83, 26.06, 26.30, 26.53, 26.77, 27.00,
    27.25, 27.50, 27.75, 28.00, 28.25, 28.50, 28.75, 29.00,
    29.25, 29.50, 29.75, 30.00, 30.25, 30.50, 30.75, 31.00,
    31.25, 31.50, 31.75, 32.00, 32.25, 32.50, 32.75, 33.00,
    33.25, 33.50, 33.75, 34.00, 34.25, 34.50, 34.75, 35.00,
};
pub const gb300_fp8_draft_ms: f64 = 0.50;

extern "c" fn exp(x: f64) f64;

/// MultiDecoder._choose_k: the k in 0 .. kmax with the most expected tokens a millisecond (1 + the prefix survivals'
/// sum, survival the sigmoid of each confidence, over the round's table cost with the other streams at their table
/// depth), in Python's float64 arithmetic (libm's exp, as Python's math.exp calls it); the first best wins.
pub fn chooseK(conf: []const f32, kmax: usize, live: usize, drafts: usize, round_rows: usize) usize {
    return chooseKWith(conf, kmax, live, drafts, round_rows, &round_ms, draft_ms);
}

pub fn chooseKWith(conf: []const f32, kmax: usize, live: usize, drafts: usize, round_rows: usize, table: []const f64, d_ms: f64) usize {
    const others = (live - 1) * (depth(live, drafts, round_rows) + 1);
    var best: usize = 0;
    var best_v: f64 = -1.0;
    var surv: f64 = 1.0;
    var exp_tokens: f64 = 1.0;
    for (0..kmax + 1) |kk| {
        if (kk > 0) {
            surv *= 1.0 / (1.0 + exp(-@as(f64, conf[kk - 1])));
            exp_tokens += surv;
        }
        const rows = @min(table.len, others + kk + 1);
        const v = exp_tokens * @as(f64, @floatFromInt(live)) / (table[rows - 1] + d_ms);
        if (v > best_v) {
            best = kk;
            best_v = v;
        }
    }
    return best;
}

test "draft depths and pass steps as multi.py takes them" {
    // 16-row rounds, 5 drafts: 5 alone or beside one other stream, 3 at three or four
    try std.testing.expectEqual(@as(usize, 5), depth(1, 5, 16));
    try std.testing.expectEqual(@as(usize, 5), depth(2, 5, 16));
    try std.testing.expectEqual(@as(usize, 3), depth(3, 5, 16));
    try std.testing.expectEqual(@as(usize, 3), depth(4, 5, 16));
    try std.testing.expectEqual(@as(usize, 5), passSteps(1, 4, 5, 16, 5));
    try std.testing.expectEqual(@as(usize, 5), passSteps(2, 4, 5, 16, 5));
    try std.testing.expectEqual(@as(usize, 3), passSteps(3, 4, 5, 16, 5));
    try std.testing.expectEqual(@as(usize, 3), passSteps(4, 4, 5, 16, 5));
    // GB300 128-row fp8 table covers full 128-row rounds monotonically (no clamping at C8-C16) at the
    // V14 calibration anchors, and supports high-concurrency chooseKWith
    try std.testing.expectEqual(@as(usize, 128), gb300_fp8_round_ms.len);
    for (1..gb300_fp8_round_ms.len) |i| try std.testing.expect(gb300_fp8_round_ms[i] > gb300_fp8_round_ms[i - 1]);
    try std.testing.expectEqual(@as(f64, 5.55), gb300_fp8_round_ms[0]);
    try std.testing.expectEqual(@as(f64, 8.80), gb300_fp8_round_ms[15]);
    try std.testing.expectEqual(@as(f64, 12.80), gb300_fp8_round_ms[31]);
    try std.testing.expectEqual(@as(f64, 19.50), gb300_fp8_round_ms[63]);
    try std.testing.expectEqual(@as(f64, 27.00), gb300_fp8_round_ms[95]);
    try std.testing.expectEqual(@as(f64, 35.00), gb300_fp8_round_ms[127]);
    try std.testing.expectEqual(@as(f64, 0.50), gb300_fp8_draft_ms);
    const high_conf = [_]f32{ 3.0, 2.5, 2.0 };
    try std.testing.expectEqual(@as(usize, 3), chooseKWith(&high_conf, 3, 16, 5, 64, &gb300_fp8_round_ms, gb300_fp8_draft_ms));
    // C1: medium-confidence chat/code drafts deeper on GB300 costs than on the EXL3-era table
    const med_conf = [_]f32{ 0.5, 0.5, 0.5, 0.5, 0.5 };
    try std.testing.expect(chooseKWith(&med_conf, 5, 1, 5, 128, &gb300_fp8_round_ms, gb300_fp8_draft_ms) >= 4);
    try std.testing.expectEqual(@as(usize, 3), chooseKWith(&med_conf, 5, 1, 5, 128, &round_ms, draft_ms));
    // C8-C16: full-depth drafting on strong confidences, and k never rises as confidence falls
    const low_conf = [_]f32{ -1.0, -1.0, -1.0, -1.0, -1.0 };
    const top_conf = [_]f32{ 3.0, 2.5, 2.0, 1.5, 1.0 };
    for ([_]usize{ 8, 16 }) |live| {
        try std.testing.expectEqual(@as(usize, 5), chooseKWith(&top_conf, 5, live, 5, 128, &gb300_fp8_round_ms, gb300_fp8_draft_ms));
        const k_med = chooseKWith(&med_conf, 5, live, 5, 128, &gb300_fp8_round_ms, gb300_fp8_draft_ms);
        const k_low = chooseKWith(&low_conf, 5, live, 5, 128, &gb300_fp8_round_ms, gb300_fp8_draft_ms);
        try std.testing.expect(k_med >= k_low and k_low < 5);
    }
    // ROUND_ROWS = 96 / 128 unlocks full k=5 drafts even at C16
    try std.testing.expectEqual(@as(usize, 5), depth(16, 5, 96));
    try std.testing.expectEqual(@as(usize, 5), depth(16, 5, 128));
}

test "stage gathers ride the BF16 ring on TP2 inside a slot, and fall back in order outside it" {
    const mb: usize = 33 * 1024 * 1024; // model.ring_bytes
    const d: usize = 5120; // the served hidden width
    // served passes (16 streams x the 5-row block, and the 160-row ceiling) fit a slot at BF16 width
    try std.testing.expectEqual(StageGather.bf16_ring, stageGather(2, false, mb, 80 * d, true, true));
    try std.testing.expectEqual(StageGather.bf16_ring, stageGather(2, false, mb, max_rows * d, true, true));
    try std.testing.expect(80 * d * 2 <= mb and max_rows * d * 2 <= mb); // the BF16 payloads, 0.8 and 1.6 MiB
    // the slot guard's edge: exactly half the slot in fp32 count takes the ring, one float4 pair past it not
    try std.testing.expectEqual(StageGather.bf16_ring, stageGather(2, false, mb, mb / 2, true, true));
    try std.testing.expectEqual(StageGather.f32, stageGather(2, false, mb, mb / 2 + 8, true, true));
    // an 8-unaligned count, TF_RDMA_BF16 off, or no ring: the fp32 gather (its own ring slot guard, else NCCL)
    try std.testing.expectEqual(StageGather.f32, stageGather(2, false, mb, 80 * d + 4, true, true));
    try std.testing.expectEqual(StageGather.f32, stageGather(2, false, mb, 80 * d, true, false));
    try std.testing.expectEqual(StageGather.f32, stageGather(2, false, null, 80 * d, true, true));
    // TF_DS_DRAFT_RDMA=0 bypasses the ring entirely; world 1 is local; the 2D split keeps its pair gather
    try std.testing.expectEqual(StageGather.nccl, stageGather(2, false, mb, 80 * d, false, true));
    try std.testing.expectEqual(StageGather.local, stageGather(1, false, null, 80 * d, true, true));
    try std.testing.expectEqual(StageGather.pair, stageGather(2, true, mb, 80 * d, true, true));
    try std.testing.expectEqual(StageGather.pair, stageGather(2, true, mb, 80 * d, false, true));
}

/// error.NotPortedYet with its site on stderr (a request that reaches a path the port lacks names it in the log).
fn notPorted(src: std.builtin.SourceLocation) error{NotPortedYet} {
    std.debug.print("{{\"not_ported\": \"{s}:{d}\"}}\n", .{ src.file, src.line });
    return error.NotPortedYet;
}
