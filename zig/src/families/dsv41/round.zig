//! A decode round on one TP rank: the served build's RoundDecoder (rounds.py) for the rows of one or more streams' windows,
//! with the served switches (hc fused with the Sinkhorn half deferred and the posted mixes' dots on it; glue, rot_q,
//! rot_attn, rot_wob, idx, comp, rowmm on; hc_rot and SHARED_OVERLAP off): the rows' streams from their token ids
//! (embed_init), then a stretch at a time (cut before each Engram layer) every layer's attention mixes with the last
//! sublayer's post fused in, its DSpark tap, attention (_attention2 and _kv_idx: the q norm with the window KV into the
//! ring and the rotations folded in, q's RoPE in wq_b's epilogue, the compressor and the indexer, the sparse attention
//! whose merge applies the inverse RoPE and rotates wo_a's inputs, wo_a's epilogue rotating wo_b's), its gather, the
//! FFN mixes, the MoE and its gather; a stretch's last post alone; the head on every row. The served side streams (the
//! Sinkhorn half, the L2 prefetches) run in this stream's order here, the RDMA gathers are NCCL all-gathers (the same
//! bytes), and the round's index arithmetic (rounds.py _ix: integer ops on the positions and the stream's extent) is
//! made on the host. A node of the four-node 2D split takes its column parts and their exchanges through round2d.zig's
//! hooks (Engine.two).
const std = @import("std");
const cuda = @import("cuda");
const prompt = @import("prompt.zig");
const weights = @import("weights.zig");
const tri = @import("tri.zig");
const tri_basic = @import("tri_basic.zig");
const tri_hc = @import("tri_hc.zig");
const tri_norm = @import("tri_norm.zig");
const tri_attn = @import("tri_attn.zig");
const tri_index = @import("tri_index.zig");
const exl3_linear = @import("exl3_linear.zig");
const exl3_experts = @import("exl3_experts.zig");
const fp8_linear = @import("fp8_linear.zig");
const mxfp4_experts = @import("mxfp4_experts.zig");
const round2d = @import("round2d.zig");
const exl3_experts2d = @import("exl3_experts2d.zig");
const exact = @import("exact.zig");
const ops_mod = @import("ops.zig");
const idx_split = @import("idx_split.zig");
const cublas = @import("cublas.zig");
const engram = @import("engram.zig");
const engram_io = @import("engram_io.zig");

const Engine = prompt.Engine;
const Chunk = prompt.Chunk;
const Caches = prompt.Caches;

/// kernels.ROUND_ROWS (TF_DS_ROUND_ROWS unset: TF_DS_DECODE_ROWS, 16): a round's rows at most.
pub const max_rows = 128; // the most rows any round-row setting (Engine.round_rows) gives a round
/// The served round-row bound when TF_DS_ROUND_ROWS is unset (kernels.DECODE_ROWS); the four-node lane serves 48.
pub const default_rows = 16;
/// graph.py BUCKET_MIN (TF_DS_BUCKET_MIN unset).
pub const bucket_min = 1024;
/// The window ring's rows a slot (model.py: window + RING_EXTRA).
const ring_extra = prompt.ring_extra;
/// The compressor's positional store's rows a slot (model.py RAW).
const raw_rows = prompt.raw_rows;

/// graph.py bucket_for: the context bucket of a round whose deepest row sees n positions, in a pool of `cap`.
pub fn bucketFor(n: usize, cap: usize) usize {
    var b: usize = bucket_min;
    while (b < n) b *= 2;
    return @min(b, @max(cap, bucket_min));
}

/// The points a round exchanges or ends with, in the order the served build's recorder sees them (a checker's hook).
pub const Point = enum { engram_proj, engram_gather, attn_in, attn_out, attn_gather, moe_in, moe_out, moe_gather, head_cols, head_gather, logits, taps };

/// A checker of a round's buffers between its steps (synchronized first by the checker): false stops the round.
pub const Probe = struct {
    ctx: *anyopaque,
    at: *const fn (ctx: *anyopaque, what: Point, layer: usize, dev: u64) anyerror!bool,

    fn check(pb: ?Probe, what: Point, layer: usize, dev: u64) !void {
        const p = pb orelse return;
        if (!try p.at(p.ctx, what, layer, dev)) return error.RoundMismatch;
    }
};

/// A round's rows: token ids at positions pos. One stream's (consecutive positions) in pool slot 0 with its extent [base,
/// end) of positions; or a concurrent round's (MultiDecoder: several streams' windows, each window's rows contiguous):
/// each row's pool slot and its stream's extent, and each window's first row with its stream's ids through the window.
pub const Rows = struct {
    ids: []const i64,
    pos: []const i64,
    base: i64 = 0,
    end: i64 = 0,
    slots: ?[]const i64 = null,
    bases: ?[]const i64 = null,
    ends: ?[]const i64 = null,
    windows: ?[]const Window = null,

    fn slotOf(r: Rows, i: usize) i64 {
        return if (r.slots) |v| v[i] else 0;
    }
    fn baseOf(r: Rows, i: usize) i64 {
        return if (r.bases) |v| v[i] else r.base;
    }
    fn endOf(r: Rows, i: usize) i64 {
        return if (r.ends) |v| v[i] else r.end;
    }
};

/// A window of a concurrent round: its first row, its rows, its stream's ids through the window (Engram's n-grams).
pub const Window = struct { row: usize, n: usize, seq: []const i32 };

/// The index tensors rounds.py's _ix makes from a round's inputs, by row (int64 [R] each, gi [R, 2]).
const Glue = enum(u8) { wslot, wbase, cbase1, ctarget1, gpos1, vis1, cbase2, ctarget2, gpos2, vis2, rslot, svis1, svis2, gi };

/// TF_DS_DEC_IDX_SPLIT: decode rounds' pre-candidate-source indexer rows of at least this many columns split by
/// columns over the two ranks (idx_split.zig's argument, as prompt.splitKeyed runs it for chunks: each rank's k
/// largest keys of its columns, all-gathered, merged — the same k keys, so the same columns out). Unset: on from
/// prompt.split_from (TF_DS_IDX_SPLIT's floor); 1: that floor or idx_split.default_min; a larger number: from
/// that many; 0: off. The branch depends only on the round's bucket and the config, and every launch is a plain
/// stream launch, so CUDA graph capture takes it as it takes the served path.
pub var dec_split_from: usize = 0;

pub fn decSplitFrom(v: ?[*:0]const u8, split_from: usize) !usize {
    const s = v orelse return split_from;
    const x = std.fmt.parseInt(usize, std.mem.span(s), 10) catch return error.BadDecIdxSplit;
    return if (x == 1) @max(split_from, idx_split.default_min) else x;
}

test "decSplitFrom: unset follows TF_DS_IDX_SPLIT, 1 takes its floor, 0 is off" {
    try std.testing.expectEqual(@as(usize, 0), try decSplitFrom(null, 0));
    try std.testing.expectEqual(@as(usize, 4096), try decSplitFrom(null, 4096));
    try std.testing.expectEqual(idx_split.default_min, try decSplitFrom("1", 0));
    try std.testing.expectEqual(@as(usize, 65536), try decSplitFrom("1", 65536));
    try std.testing.expectEqual(@as(usize, 0), try decSplitFrom("0", 4096));
    try std.testing.expectEqual(@as(usize, 8192), try decSplitFrom("8192", 4096));
    try std.testing.expectError(error.BadDecIdxSplit, decSplitFrom("x", 0));
}

pub fn decSplitEnv() !void {
    dec_split_from = try decSplitFrom(std.c.getenv("TF_DS_DEC_IDX_SPLIT"), prompt.split_from);
    if (dec_split_from != 0) std.log.info("decode indexer rows of {d} columns or more split over the ranks (TF_DS_DEC_IDX_SPLIT)", .{dec_split_from});
}
const glue_n = @as(usize, @backingInt(Glue.gi)) + 2; // gi (the last) takes two

/// A round's buffers for up to max_rows rows (Python allocates them a round; their contents never carry over).
pub const Round = struct {
    r: usize = 0,
    bucket: usize = 0,
    glue: u64, // int64 [glue_n, max_rows]
    // RoundDecoder.inputs: one int64 [5, R] buffer (ids, positions, slots, the extent's base and end), so a round's
    // positions sit R * 8 bytes in: the alignment its kernels were specialized for (16-byte at even R only)
    inputs: u64,
    ids: u64 = 0,
    pos: u64 = 0,
    zero: u64, // int64 [1] = 0: m._zero, sparse_attn's WLO in ring mode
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
    qa: u64, // bf16 [R, q_lora]
    ykv: u64, // bf16 [R, head_dim]
    ckv: u64, // the compressor's kv projection: bf16 (ratio 1) or fp32 [R, head_dim]
    cgate: u64, // fp32 [R, head_dim]
    qr: u64, // bf16 [R, q_lora]
    kout: u64, // bf16 [R, head_dim]: q_kv_norm's KV rows
    xhq: u64, // fp16 [wq_b, idx_wq_b][R, q_lora]: their rotated input rows (q_proj's group buffers)
    q: u64, // bf16 [R, heads, head_dim]
    iq: u64, // bf16 [R, index_heads, index_head_dim]
    iq4: u64, // its fp4_qd bytes
    iw: u64, // bf16 [R, index_heads]
    keys: u64, // int64 [R, nb]
    score: u64, // fp32 [R, nb]
    cand: u64, // u8 [R, nb / candidate_block]
    has_cand: bool = false,
    // past candidate_blocks blocks (TF_DS_CAND_ONLY, served on): the candidate source's block maxima, their top blocks
    // and the pool as block ids (int32 [R, candidate_blocks], -1 none) the later layers score alone
    bmax: u64, // fp32 [R, nb / candidate_block]
    pidx: u64, // int64 [R, candidate_blocks]
    cblk: u64, // int32 [R, candidate_blocks]
    has_cblk: bool = false,
    cidx: u64, // int64 [R, index_topk]
    kk: usize = 0,
    ktop: u64, // int64 [R, index_topk]: torch's top-k values
    split_top: u64 = 0, // int64 [R, index_topk]: TF_DS_DEC_IDX_SPLIT's this-rank keys (0: split off)
    key_cap: usize = 0, // keys' int64 elements (the split's all-gather and merge share keys)
    tmax: u64, // int64 [R, nb / 64]: each 64-key tile's largest key (past TOPK_FUSED_MAX keys)
    pbufs: tri_index.PrunedBufs, // topk_select_pruned's tpos [R, k], cand [R, k * 64] and every [R]
    kvg: u64, // fp32 [R, 2, head_dim]: the group's positional-store rows
    sg: u64,
    lat2: u64, // bf16 [R, head_dim]: the pair's weighted sum
    lat: u64, // bf16 [R, head_dim]: the compressed latent
    ikp: u64, // bf16 [R, index_head_dim]: idx_wk's projection
    ik: u64, // bf16 [R, index_head_dim]: the index key
    o: u64, // bf16 [R, heads, head_dim]
    pm_: u64, // fp32 [R, heads, 8]: the split keys' partials
    pl_: u64,
    po_: u64, // fp32 [R, heads, 8, head_dim]
    xhwo: u64, // fp16 [wo_a group][R, K]: wo_a's rotated input rows (the merge writes them)
    xb: u64, // fp16 [R, wo_b.k]: wo_b's rotated input rows (wo_a's epilogue writes them)
    u: u64, // bf16 [R, groups * o_lora]
    pa: u64, // fp32 [R, D]
    ga: u64, // fp32 [world, R, D]
    pa16: u64, // bf16 [R, D]: TF_RDMA_BF16=1 half-bandwidth decode all-gather staging
    ga16: u64, // bf16 [world, R, D]: TF_RDMA_BF16=1 half-bandwidth decode all-gather output
    // MoE
    gl: u64, // fp32 [R, D / 256, experts]: the gate's chunk sums
    pick: u64, // int32 [R, slots]
    mw: u64, // fp32 [R, slots]
    pm: u64, // fp32 [R, D]
    gm: u64, // fp32 [world, R, D]
    // Engram
    e_in: [2]u64, // bf16 [R, cols * engram_head_dim] per Engram layer (L1, L14 separate for async pinned H2D!)
    ek: u64, // fp32 [R, engram_wkv.n]
    ekg: u64, // fp32 [world, R, engram_wkv.n]
    ekv: u64, // bf16 [R, engram_wkv.n]
    // the head and the taps
    xc: u64, // bf16 [R, D]
    hl: u64, // fp32 [R, columns]
    hg: u64, // fp32 [world, R, columns]
    logits: u64, // fp32 [R, world * columns]: the rows' logits, the ranks' columns in rank order
    amax_loc: u64, // uint4 [R]: per-rank greedy head partial argmax {val_bits, idx, row0_nan, 0}
    amax_g: u64, // uint4 [world, R]: gathered per-rank greedy partial argmax (16 B/row vs 258 KB/row!)
    amax_out: u64, // u32 [R]: reduced global greedy tokens
    greedy_head: bool = false, // when true on TP=2 (no probe), skip 33 MiB logit gather and reduce local argmax
    taps: u64, // bf16 [R, taps * D]
    // wo_a's suh concatenated a layer (wo_a_rot: torch.cat of the slices' suh, cached on the layer)
    wo_suh: []u64,
    sink: tri_hc.Sink,
    // the mixes' side work (their dots and the Sinkhorn: useSide) on a stream of its own, joined at the next mix
    side: ?cuda.Stream = null,
    join: ?cuda.Event = null,
    side_out: bool = false,
    // the paced L2 prefetch (usePrefetch): the next kernels' weights touched into L2 on a stream of its own
    pf: ?cuda.Stream = null,
    pf_fork: ?cuda.Event = null,
    pf_join: ?cuda.Event = null,
    // a parity split's rest gate / up (or FP8/BF16 shared expert) beside the main one (usePar): its stream, cuBLAS handle, and fork / join events
    par: ?cuda.Stream = null,
    par_fork: ?cuda.Event = null,
    par_join: ?cuda.Event = null,
    par_blas: ?cublas.Blas = null,
    pf_out: bool = false,
    timer: ?*PhaseTimer = null, // eager rounds' GPU time by phase (a profile)
    // a profile's GPU clocks a round (Model.useClock): at the forward's start, then before and after each stretch
    // a profile's kernel launches by the phase they end in (eager rounds: in a graph only its capture launches)
    launches: [32]u64 = @splat(0),
    launch_mark: u64 = 0,
    clk_layers: bool = false, // a clock at each layer's end alone (tag 64 + the layer), TF_DS_CLOCK_MARKS=2
    clk_marks: bool = false,
    clk_ratio: ?u8 = null, // phase clocks only in the layers of this compress ratio (TF_DS_CLOCK_MARKS=3: ratio 2)
    cur_ratio: u8 = 0, // the layer a stretch is on (its compress ratio) // clocks at every phase mark too (Model.useClock(true)), not only around the stretches
    clk: u64 = 0, // [1 + 2 * max_clocks] u64: the count, then each clock and its phase (PhaseTimer.Phase or clock_*)

    pub fn init(e: *const Engine, a: *prompt.Arena, gpa: std.mem.Allocator, pool_cap: usize) !Round {
        const c = e.c;
        const w = e.w;
        const R = e.round_rows;
        if (R < default_rows or R > max_rows) return error.BadRoundRows;
        const d = c.hidden;
        const hc = c.hc;
        const hd = c.head_dim;
        const hl = e.heads();
        const l0 = w.layers[0];
        const nb_max = bucketFor(pool_cap, pool_cap);
        var rd: Round = undefined;
        rd.r = 0;
        // the profile's clocks off until Model.useClock (rd starts undefined: a field default does not apply)
        rd.launches = @splat(0);
        rd.launch_mark = 0;
        rd.clk_layers = false;
        rd.clk_marks = false;
        rd.clk_ratio = null;
        rd.cur_ratio = 0;
        rd.clk = 0;
        rd.bucket = 0;
        rd.has_cand = false;
        rd.kk = 0;
        rd.glue = try a.take(glue_n * max_rows * 8); // glue rows at max_rows apart
        rd.inputs = try a.take(5 * R * 8);
        rd.ids = rd.inputs;
        rd.pos = rd.inputs;
        rd.zero = try a.take(8);
        try prompt.fill(e, rd.zero, 0, 8);
        rd.h = try a.take(R * hc * d * 2);
        rd.h_alt = try a.take(R * hc * d * 2);
        rd.x = try a.take(R * d * 2);
        rd.part = try a.take(R * tri_basic.hc_blocks * 32 * 4);
        rd.pre = try a.take(R * hc * 4);
        rd.pre_a = try a.take(R * hc * 4);
        rd.pre_f = try a.take(R * hc * 4);
        rd.post = try a.take(R * hc * 4);
        rd.comb = try a.take(R * hc * hc * 4);
        rd.qa = try a.take(R * c.q_lora * 2);
        rd.ykv = try a.take(R * hd * 2);
        rd.ckv = try a.take(R * hd * 4);
        rd.cgate = try a.take(R * hd * 4);
        rd.qr = try a.take(R * c.q_lora * 2);
        rd.kout = try a.take(R * hd * 2);
        rd.xhq = try a.take(2 * R * c.q_lora * 2);
        rd.q = try a.take(R * hl * hd * 2);
        rd.iq = try a.take(R * c.index_heads * c.index_head_dim * 2);
        rd.iq4 = try a.take(R * c.index_heads * c.index_head_dim * 2);
        rd.iw = try a.take(R * c.index_heads * 2);
        rd.keys = try a.take(R * nb_max * 8);
        rd.key_cap = R * nb_max;
        rd.split_top = if (dec_split_from != 0 and e.comm.world == 2) try a.take(R * c.index_topk * 8) else 0;
        rd.score = try a.take(R * nb_max * 4);
        rd.cand = try a.take(R * (nb_max / c.candidate_block + 1));
        rd.bmax = try a.take(R * (nb_max / c.candidate_block + 1) * 4);
        rd.pidx = try a.take(R * c.candidate_blocks * 8);
        rd.cblk = try a.take(R * c.candidate_blocks * 4);
        rd.has_cblk = false;
        rd.cidx = try a.take(R * c.index_topk * 8);
        rd.ktop = try a.take(R * c.index_topk * 8);
        rd.tmax = try a.take(R * (nb_max / tri_index.tile + 1) * 8);
        rd.pbufs = .{ .tpos = try a.take(R * c.index_topk * 8), .cand = try a.take(R * c.index_topk * tri_index.tile * 8), .every = try a.take(R * 8) };
        {
            // topk_select_pruned's `every`: a visible count past every tile position (torch.full, each call)
            var ev: [max_rows]i64 = @splat(tri_index.every_vis);
            try prompt.upload(e, rd.pbufs.every, &ev, R * 8);
        }
        rd.kvg = try a.take(R * 2 * hd * 4);
        rd.sg = try a.take(R * 2 * hd * 4);
        rd.lat2 = try a.take(R * hd * 2);
        rd.lat = try a.take(R * hd * 2);
        rd.ikp = try a.take(R * c.index_head_dim * 2);
        rd.ik = try a.take(R * c.index_head_dim * 2);
        rd.o = try a.take(R * hl * hd * 2);
        rd.pm_ = try a.take(R * hl * tri_attn.attn_splits * 4);
        rd.pl_ = try a.take(R * hl * tri_attn.attn_splits * 4);
        rd.po_ = try a.take(R * hl * tri_attn.attn_splits * hd * 4);
        var wo_k: usize = 0;
        for (l0.wo_a[0..l0.groups]) |wo| wo_k += wo.k;
        rd.xhwo = try a.take(R * wo_k * 2);
        rd.xb = try a.take(R * l0.wo_b.k * 2);
        rd.u = try a.take(R * l0.groups * l0.wo_a[0].n * 2);
        rd.pa = try a.take(R * d * 4);
        // TP=1 (no 2D split): the gather is a local copy, so alias ga/gm onto pa/pm and Engine.gatherF32 skips it
        // (dst == src). Safe: pa is written by attention, then pending == ga is only read by the FFN mix before the
        // next attention writes pa; pm is written by moe, then pending == gm is only read by the next layer's
        // Engram flush or attention mix (or the final post) before the next moe writes pm. 86 D2D copies a round.
        rd.ga = if (zeroCopyGather(e.world, e.two != null)) rd.pa else try a.take(e.world * R * d * 4);
        rd.pa16 = try a.take(R * d * 2);
        rd.ga16 = try a.take(e.world * R * d * 2);
        rd.gl = try a.take(R * (d / 256) * c.experts * 4);
        rd.pick = try a.take(R * e.slots() * 4);
        rd.mw = try a.take(R * e.slots() * 4);
        rd.pm = try a.take(R * d * 4);
        rd.gm = if (zeroCopyGather(e.world, e.two != null)) rd.pm else try a.take(e.world * R * d * 4);
        rd.e_in = .{ 0, 0 };
        rd.ek = 0;
        rd.ekg = 0;
        rd.ekv = 0;
        for (w.layers) |lay| {
            const ew = lay.engram_wkv orelse continue;
            rd.e_in[0] = try a.take(R * ew.k * 2);
            rd.e_in[1] = try a.take(R * ew.k * 2);
            const en = if (e.two) |tw| tw.engramWidth() else ew.n; // the summed projection's width (2D: both pairs')
            rd.ek = try a.take(R * ew.n * 4);
            // at world == 1 ekg is never read (ek goes straight to toBf16(ek -> ekv)); alias it onto ek
            rd.ekg = if (zeroCopyGather(e.world, e.two != null)) rd.ek else try a.take(e.world * R * en * 4);
            rd.ekv = try a.take(R * en * 2);
            break;
        }
        rd.xc = try a.take(R * d * 2);
        const hh = if (e.two) |tw| tw.hw[0] + tw.hw[1] else w.head.n; // a rank's vocabulary half (2D: both pairs' parts)
        rd.hl = try a.take(R * w.head.n * 4);
        rd.hg = try a.take(e.world * R * hh * 4);
        rd.logits = try a.take(R * e.world * hh * 4);
        rd.amax_loc = try a.take(R * 16);
        rd.amax_g = try a.take(e.world * R * 16);
        rd.amax_out = try a.take(R * 4);
        rd.greedy_head = false;
        rd.taps = try a.take(R * @max(c.dspark_taps.slice().len, 1) * d * 2);
        // wo_a_rot's suh: the slices' suh one after another (EXL3 only; FP8 needs no Hadamard rotation)
        rd.wo_suh = try gpa.alloc(u64, w.layers.len);
        if (c.quant == .fp8_mxfp4) {
            @memset(rd.wo_suh, 0);
        } else {
            for (w.layers, 0..) |lay, li| {
                var k: usize = 0;
                for (lay.wo_a[0..lay.groups]) |wo| k += wo.k;
                const dst = try a.take(k * 2);
                var off: usize = 0;
                for (lay.wo_a[0..lay.groups]) |wo| {
                    try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(dst + off * 2, wo.suh, wo.k * 2, e.s.handle), "cuMemcpyDtoDAsync");
                    off += wo.k;
                }
                rd.wo_suh[li] = dst;
            }
        }
        var ev = try cuda.Event.init(e.d, false);
        errdefer ev.deinit();
        // the Sinkhorn half's side stream is this stream (useSide gives it one of its own): its launches keep their
        // order and plain (no-PDL) launches
        rd.sink = .{ .s = e.s, .fork = ev };
        rd.side = null;
        rd.join = null;
        rd.side_out = false;
        rd.pf = null;
        rd.pf_fork = null;
        rd.pf_join = null;
        rd.par = null;
        rd.par_fork = null;
        rd.par_join = null;
        rd.par_blas = null;
        rd.pf_out = false;
        rd.timer = null;
        return rd;
    }

    /// The mixes' side work (the dots of the stored streams and the Sinkhorn) on a stream of its own, as the served
    /// build runs it: forked behind each mix's finish, joined before the next mix reads what it wrote. Its kernels and
    /// their inputs are the same, so the bytes are.
    pub fn useSide(rd: *Round, e: *const Engine) !void {
        if (rd.side != null) return;
        var s = try cuda.Stream.init(e.d, true);
        errdefer s.deinit();
        rd.join = try cuda.Event.init(e.d, false);
        rd.side = s;
        rd.sink.s = s;
    }

    pub fn dropSide(rd: *Round, e: *const Engine) void {
        if (rd.join) |*j| j.deinit();
        if (rd.side) |*s| s.deinit();
        rd.join = null;
        rd.side = null;
        rd.sink.s = e.s;
    }

    /// The paced L2 prefetch, as the served build's trace shows it: three launches a layer on a stream of its own, each
    /// touching the next kernels' weights into L2 while the current ones run (after the q/kv linears: wo_a and wo_b;
    /// after wo_b: the router; after the experts: the next layer's input linears). It writes nothing.
    /// A parity split's rest gate / up on a stream of its own, beside the main gate / up (exl3_experts2d
    /// decodeGateUpParity): the same launches, the rest's blocks running alongside instead of after.
    pub fn usePar(rd: *Round, e: *const Engine, a: *prompt.Arena) !void {
        if (rd.par != null) return;
        var s = try cuda.Stream.init(e.d, true);
        errdefer s.deinit();
        rd.par_fork = try cuda.Event.init(e.d, false);
        errdefer {
            rd.par_fork.?.deinit();
            rd.par_fork = null;
        }
        rd.par_join = try cuda.Event.init(e.d, false);
        errdefer {
            rd.par_join.?.deinit();
            rd.par_join = null;
        }
        if (e.c.quant == .fp8_mxfp4) {
            const ws = try a.take(cublas.Blas.side_workspace_bytes);
            rd.par_blas = cublas.Blas.openSized(s, ws, cublas.Blas.side_workspace_bytes) catch null;
        }
        rd.par = s;
    }

    pub fn dropPar(rd: *Round) void {
        if (rd.par_blas) |*b| b.close();
        if (rd.par_fork) |*x| x.deinit();
        if (rd.par_join) |*x| x.deinit();
        if (rd.par) |*s| s.deinit();
        rd.par_blas = null;
        rd.par_fork = null;
        rd.par_join = null;
        rd.par = null;
    }

    pub fn usePrefetch(rd: *Round, e: *const Engine) !void {
        if (rd.pf != null) return;
        var s = try cuda.Stream.init(e.d, true);
        errdefer s.deinit();
        rd.pf_fork = try cuda.Event.init(e.d, false);
        rd.pf_join = try cuda.Event.init(e.d, false);
        rd.pf = s;
    }

    pub fn dropPrefetch(rd: *Round) void {
        if (rd.pf_fork) |*x| x.deinit();
        if (rd.pf_join) |*x| x.deinit();
        if (rd.pf) |*s| s.deinit();
        rd.pf_fork = null;
        rd.pf_join = null;
        rd.pf = null;
    }

    /// These ranges touched into L2 behind the work queued so far, on the prefetch stream.
    /// One paced L2 prefetch launch on its stream: `ranges` in order, the last one cut where the launch reaches `budget`
    /// bytes (the served launches move at most 16 MiB, 8 MiB behind wo_b).
    fn prefetch(rd: *Round, e: *const Engine, ranges: []const [2]u64, budget: u64) !void {
        const s = rd.pf orelse return;
        var a: ops_mod.Prefetch = .{};
        var left = budget;
        for (ranges) |r| {
            if (r[1] == 0 or a.n == 16 or left == 0) continue;
            const take = @min(r[1], left);
            a.ptr[@intCast(a.n)] = r[0];
            a.bytes[@intCast(a.n)] = take;
            a.n += 1;
            left -= take;
        }
        if (a.n == 0) return;
        try rd.pf_fork.?.record(e.s);
        try s.wait(rd.pf_fork.?);
        try e.ops.l2Prefetch(s, a);
        try rd.pf_join.?.record(s);
        rd.pf_out = true;
    }

    /// The main stream waits for the prefetches forked so far (a stretch ends joined: its graph's every stream).
    fn joinPrefetch(rd: *Round, e: *const Engine) !void {
        if (!rd.pf_out) return;
        try e.s.wait(rd.pf_join.?);
        rd.pf_out = false;
    }

    pub const max_clocks = 512;
    pub const clock_start = 250; // the forward's start
    pub const clock_wait = 251; // before a stretch: the GPU waiting on the host since the last clock
    pub const clock_tail = 252; // after a stretch: its work past its last phase

    /// A clock kernel on the main stream (captured into a graph like any kernel, its slot fixed by the round's order).
    fn clock(rd: *Round, e: *const Engine, ph: u8) !void {
        if (rd.clk == 0) return;
        try e.ops.gpuClock(e.s, rd.clk, ph, ph == clock_start, max_clocks);
    }

    fn mark(rd: *Round, e: *const Engine, p: PhaseTimer.Phase) !void {
        if (rd.clk != 0 and rd.clk_marks and (rd.clk_ratio == null or rd.clk_ratio.? == rd.cur_ratio)) {
            const now = cuda.launch.count;
            rd.launches[@backingInt(p)] += now -% rd.launch_mark;
            rd.launch_mark = now;
            try rd.clock(e, @backingInt(p));
        }
        if (rd.timer) |t| try t.mark(e.s, p);
    }

    /// The main stream waits for the side work forked so far.
    fn joinSide(rd: *Round, e: *const Engine) !void {
        if (!rd.side_out) return;
        try e.s.wait(rd.join.?);
        rd.side_out = false;
    }

    fn g(rd: *const Round, k: Glue) u64 {
        return rd.glue + @as(u64, @backingInt(k)) * max_rows * 8;
    }
};

/// rounds.py _ix's tensors for these rows (each row's slot and extent), made on the host and uploaded in one copy.
fn setGlue(e: *const Engine, rd: *Round, rows: Rows) !void {
    const R = rows.ids.len;
    var hg: [glue_n * max_rows]i64 = @splat(0);
    const rs: i64 = @intCast(e.c.window + ring_extra);
    const raw: i64 = raw_rows;
    for (0..R) |i| {
        const p = rows.pos[i];
        const at = struct {
            fn f(buf: []i64, k: Glue, r: usize) *i64 {
                return &buf[@as(usize, @backingInt(k)) * max_rows + r];
            }
        }.f;
        const slot = rows.slotOf(i);
        const base = rows.baseOf(i);
        // wbase = slot * RS, wslot = wbase + pos % RS
        at(&hg, .wbase, i).* = slot * rs;
        at(&hg, .wslot, i).* = slot * rs + @mod(p, rs);
        // ratio 1: cbase = base, ctarget = cbase + pos, gpos = pos, vis = pos + 1
        at(&hg, .cbase1, i).* = base;
        at(&hg, .ctarget1, i).* = base + p;
        at(&hg, .gpos1, i).* = p;
        at(&hg, .vis1, i).* = p + 1;
        // ratio 2: groups = pos // 2, target = groups if the group is complete else the extent's last row (scratch)
        const cb2 = @divFloor(base, 2);
        const groups = @divFloor(p, 2);
        const scratch = @divFloor(rows.endOf(i), 2) - 1 - cb2;
        at(&hg, .cbase2, i).* = cb2;
        at(&hg, .ctarget2, i).* = cb2 + (if (@mod(p + 1, 2) == 0) groups else scratch);
        at(&hg, .gpos2, i).* = groups * 2;
        at(&hg, .vis2, i).* = @divFloor(p + 1, 2);
        // TF_DS_DEC_IDX_SPLIT: this rank's visible columns of the bucket's rows (its span of each ratio's nb;
        // rd.bucket is set before setGlue). Off (or world 1): the row's own vis, never read.
        const w2: usize = e.comm.world;
        at(&hg, .svis1, i).* = if (rd.split_top != 0) idx_split.nodeVis(@intCast(p + 1), idx_split.span(rd.bucket, w2, e.comm.rank)) else p + 1;
        at(&hg, .svis2, i).* = if (rd.split_top != 0) idx_split.nodeVis(@intCast(@divFloor(p + 1, 2)), idx_split.span(rd.bucket / 2, w2, e.comm.rank)) else @divFloor(p + 1, 2);
        // rslot = slot * RAW + pos % RAW; gi = rbase + (groups * 2 + [0, 1]) % RAW, rbase = slot * RAW
        at(&hg, .rslot, i).* = slot * raw + @mod(p, raw);
        const gi0 = @as(usize, @backingInt(Glue.gi)) * max_rows;
        hg[gi0 + 2 * i] = slot * raw + @mod(groups * 2, raw);
        hg[gi0 + 2 * i + 1] = slot * raw + @mod(groups * 2 + 1, raw);
    }
    try prompt.upload(e, rd.glue, &hg, hg.len * 8);
    // RoundDecoder.set: [ids, pos, slots, base, end] in one [5, R] copy
    var in: [5 * max_rows]i64 = @splat(0);
    for (0..R) |i| {
        in[i] = rows.ids[i];
        in[R + i] = rows.pos[i];
        in[2 * R + i] = rows.slotOf(i);
        in[3 * R + i] = rows.baseOf(i);
        in[4 * R + i] = rows.endOf(i);
    }
    try prompt.upload(e, rd.inputs, &in, 5 * R * 8);
    rd.ids = rd.inputs;
    rd.pos = rd.inputs + R * 8;
}

/// The layer's RoPE table rows (model.py _cs: the compressed table for a compressed layer).
fn ropeOf(e: *const Engine, lay: weights.Layer) prompt.Rope {
    return if (lay.ratio != 0) e.compressed else e.plain;
}

/// _attention2 with _kv_idx (kv_done: q_kv_norm wrote the window KV), the served switches, xh none (hc_rot off): the
/// layer's attention partial pa [R, D] fp32 from its mixed rows x.
fn attention(e: *const Engine, rd: *Round, ch: *const Chunk, cs: *const Caches, rings: []const u64, sh: *prompt.Shared, li: usize) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const t = e.t;
    const R = rd.r;
    const hd = c.head_dim;
    const rd_dim = c.rope_dim;
    const hl = e.heads();
    const ratio: usize = lay.ratio;
    const rope = ropeOf(e, lay);
    const ring = rings[li];
    const ring_rows = c.window + ring_extra;
    const pos = rd.pos;
    // attn_in: wq_a, wkv and (a kv source of a compressed layer) the compressor's, one group
    const has_comp = ratio != 0 and lay.comp_wkv != null;
    const ck_dt: exl3_linear.DType = if (ratio == 1) .bf16 else .f32;
    {
        var ls: [4]weights.Linear = undefined;
        var outs: [4]u64 = undefined;
        var lds: [4]usize = undefined;
        var dts: [4]exl3_linear.DType = undefined;
        var n: usize = 0;
        ls[n] = lay.wq_a;
        outs[n] = rd.qa;
        lds[n] = lay.wq_a.n;
        dts[n] = .bf16;
        n += 1;
        ls[n] = lay.wkv;
        outs[n] = rd.ykv;
        lds[n] = hd;
        dts[n] = .bf16;
        n += 1;
        if (has_comp) {
            ls[n] = lay.comp_wkv.?;
            outs[n] = rd.ckv;
            lds[n] = hd;
            dts[n] = ck_dt;
            n += 1;
            if (lay.comp_wgate) |cg| {
                ls[n] = cg;
                outs[n] = rd.cgate;
                lds[n] = hd;
                dts[n] = .f32;
                n += 1;
            }
        }
        const xs = [_]u64{ rd.x, rd.x, rd.x, rd.x };
        const ldxs = [_]usize{ c.hidden, c.hidden, c.hidden, c.hidden };
        try prompt.grouped(e, ch, R, ls[0..n], xs[0..n], ldxs[0..n], outs[0..n], lds[0..n], dts[0..n]);
    }
    try rd.mark(e, .a_in);
    // the indexer's top-k takes every entry it scans (short contexts): its selection needs no scores
    const has_idx = ratio != 0 and lay.idx_wq_b != null;
    const nb: usize = if (ratio != 0) rd.bucket / ratio else 0;
    const idx_all = has_idx and li != c.candidate_source and nb <= c.index_topk;
    const need_iq = has_idx and !idx_all;
    const split_h = c.quant == .fp8_mxfp4 and hl == 64;
    const hh: usize = if (split_h) 32 else hl;
    const q0 = rd.q;
    const q1 = rd.q + R * hh * hd * 2;
    const o0 = rd.o;
    const o1 = rd.o + R * hh * hd * 2;
    // q_proj with kv: FP8 skips Hadamard rotations (rmsnorm + kvNormRope + grouped wq_b[+RoPE], idx_wq_b)
    if (c.quant == .fp8_mxfp4) {
        if (ops_mod.qkv_fuse and ops_mod.Ops.qKvFusedOk(lay.wq_a.n, hd, rd_dim)) {
            // TF_DS_QKV_FUSE (default on): q's RMSNorm and the KV norm-rope as one PDL launch (the KV half at
            // fp8_linear.kvNormRope's own geometry and roundings; the q half a fixed tree, not _rmsnorm's
            // tl.sum order). =0 restores the two launches. (The EXL3 path below is already one _q_kv_norm.)
            try e.ops.qKvNormRope(e.s, rd.qa, lay.wq_a.n, lay.q_norm, rd.qr, lay.wq_a.n, rd.ykv, lay.kv_norm, rope.cos, rope.sin, pos, rd.kout, ring, rd.g(.wslot), c.eps, true, R, lay.wq_a.n, hd, rd_dim);
        } else {
            try tri_basic.rmsnorm(t, rd.qa, lay.wq_a.n, lay.q_norm, rd.qr, lay.wq_a.n, c.eps, R, lay.wq_a.n);
            try fp8_linear.kvNormRope(e.fp8.?, e.s, rd.ykv, lay.kv_norm, rope.cos, rope.sin, pos, ring, ring_rows, rd.g(.wslot), c.eps, true, rd_dim, rd.kout, R, hd);
        }
        var calls: [3]exl3_linear.Call = undefined;
        var n: usize = 0;
        const q_rope: exl3_linear.RopeOut = .{ .cos = rope.cos, .sin = rope.sin, .pos = pos, .hd = @intCast(hd), .rd = @intCast(rd_dim) };
        if (split_h) {
            const wb = Engine.splitLinearHalf(lay.wq_b);
            calls[0] = .{ .layer = wb[0], .x = rd.qr, .ldx = @intCast(lay.wq_a.n), .x_dtype = .bf16, .xh = 0, .y = q0, .ldy = @intCast(hh * hd), .y_dtype = .bf16, .counters = 0, .rope = q_rope };
            calls[1] = .{ .layer = wb[1], .x = rd.qr, .ldx = @intCast(lay.wq_a.n), .x_dtype = .bf16, .xh = 0, .y = q1, .ldy = @intCast(hh * hd), .y_dtype = .bf16, .counters = 0, .rope = q_rope };
            n = 2;
        } else {
            calls[0] = .{ .layer = lay.wq_b, .x = rd.qr, .ldx = @intCast(lay.wq_a.n), .x_dtype = .bf16, .xh = 0, .y = rd.q, .ldy = @intCast(lay.wq_b.n), .y_dtype = .bf16, .counters = 0, .rope = q_rope };
            n = 1;
        }
        if (need_iq) {
            const l = lay.idx_wq_b.?;
            calls[n] = .{ .layer = l, .x = rd.qr, .ldx = @intCast(lay.wq_a.n), .x_dtype = .bf16, .xh = 0, .y = rd.iq, .ldy = @intCast(l.n), .y_dtype = .bf16, .counters = 0 };
            n += 1;
        }
        try prompt.groupedRotated(e, ch, R, calls[0..n]);
    } else {
        var rot: [2]tri_norm.Rot = undefined;
        var calls: [2]exl3_linear.Call = undefined;
        var n: usize = 0;
        const qls = [_]?weights.Linear{ lay.wq_b, if (need_iq) lay.idx_wq_b else null };
        const outs = [_]u64{ rd.q, rd.iq };
        for (qls) |ol| {
            const l = ol orelse continue;
            const xh = rd.xhq + n * R * c.q_lora * 2;
            rot[n] = .{ .suh = l.suh, .h = xh };
            calls[n] = .{ .layer = l, .x = 0, .ldx = 0, .x_dtype = .bf16, .xh = xh, .y = outs[n], .ldy = @intCast(l.n), .y_dtype = .bf16, .counters = 0 };
            if (n == 0) calls[n].rope = .{ .cos = rope.cos, .sin = rope.sin, .pos = pos, .hd = @intCast(hd), .rd = @intCast(rd_dim) };
            n += 1;
        }
        try tri_norm.qKvNorm(t, rd.qa, lay.wq_a.n, lay.q_norm, c.eps, rot[0..n], rd.ykv, lay.kv_norm, rope.cos, rope.sin, pos, ring, ring_rows, rd.g(.wslot), true, rd_dim, rd.qr, rd.kout, R, lay.wq_a.n, hd);
        try prompt.groupedRotated(e, ch, R, calls[0..n]);
    }
    // the prefetch: this layer's wo_a and wo_b behind q's linears
    {
        const use_bf16 = R >= fp8_linear.bf16_min_m;
        var r: [9][2]u64 = @splat(.{ 0, 0 });
        for (lay.wo_a[0..lay.groups], 0..) |wo, j| r[j] = linearBytes(wo, use_bf16);
        r[lay.groups] = linearBytes(lay.wo_b, use_bf16);
        if (l2_skip & 1 == 0) try rd.prefetch(e, r[0 .. lay.groups + 1], l2_mb[0] << 20);
    }
    try rd.mark(e, .a_q);
    // _kv_idx: the compressor's caches (a kv source) and the indexer's selection
    var comp: tri_attn.Comp = .none;
    var cbase: ?u64 = null;
    if (ratio != 0) {
        const cb_k: Glue = if (ratio == 1) .cbase1 else .cbase2;
        cbase = rd.g(cb_k);
        if (lay.comp_wkv != null) {
            if (ratio == 1) {
                try tri_basic.rmsnorm(t, rd.ckv, hd, lay.comp_norm, rd.lat, hd, c.eps, R, hd);
            } else if (ratio == 2) {
                // rk[rslot] = kv, rs[rslot] = score; the group's two rows back (rk[gi], rs[gi]); the pair's softmax-
                // weighted sum to bf16 (torch's ops: exact.compress2's bytes), then the RMSNorm (Triton's). The
                // scatter stays its own launch ahead of the gather (a token's pair may read a slot this same round
                // wrote); TF_DS_COMP2_FUSE=0 restores the unfused chain.
                if (ops_mod.comp2_fuse) {
                    try e.ops.scatterRows2(e.s, rd.ckv, rd.cgate, hd * 4, rd.g(.rslot), cs.raw_kv[li], cs.raw_score[li], hd * 4, hd * 4, R);
                    try e.ops.gatherCompress2(e.s, cs.raw_kv[li], cs.raw_score[li], cs.slots * raw_rows, rd.g(.gi), rd.kvg, rd.sg, rd.lat2, ch.invalid, R, hd);
                } else {
                    try e.ops.scatterRows(e.s, rd.ckv, hd * 4, rd.g(.rslot), cs.raw_kv[li], hd * 4, hd * 4, R);
                    try e.ops.scatterRows(e.s, rd.cgate, hd * 4, rd.g(.rslot), cs.raw_score[li], hd * 4, hd * 4, R);
                    try e.d.check(e.d.api.cuMemsetD8Async(ch.invalid, 0, 4, e.s.handle), "cuMemsetD8Async");
                    try e.ops.gatherRows(e.s, cs.raw_kv[li], cs.slots * raw_rows, rd.g(.gi), rd.kvg, hd * 4, 2 * R, ch.invalid);
                    try e.ops.gatherRows(e.s, cs.raw_score[li], cs.slots * raw_rows, rd.g(.gi), rd.sg, hd * 4, 2 * R, ch.invalid);
                    try e.exact.compress2(e.s, rd.kvg, rd.sg, rd.lat2, R, hd);
                }
                try tri_basic.rmsnorm(t, rd.lat2, hd, lay.comp_norm, rd.lat, hd, c.eps, R, hd);
            } else return notPorted(@src());
            sh.kv_layer = li;
            const ctarget = rd.g(if (ratio == 1) .ctarget1 else .ctarget2);
            const gpos = rd.g(if (ratio == 1) .gpos1 else .gpos2);
            if (lay.idx_wk) |iwk| {
                const id = c.index_head_dim;
                try prompt.grouped(e, ch, R, &.{iwk}, &.{rd.lat}, &.{hd}, &.{rd.ikp}, &.{id}, &.{.bf16});
                try tri_basic.rmsnorm(t, rd.ikp, id, lay.idx_k_norm, rd.ik, id, c.eps, R, id);
                try tri_norm.ropeHeads(t, rd.ik, rope.cos, rope.sin, gpos, rd_dim, false, R, 1, id);
                try tri_attn.fp4Store(t, rd.ik, id, cs.idx_codes[li], cs.idx_scales[li], ctarget, R, id, 32, false);
            }
            // the latent rotated in place (it is not read again), then stored
            try tri_norm.ropeHeads(t, rd.lat, rope.cos, rope.sin, gpos, rd_dim, false, R, 1, hd);
            try tri_attn.fp4Store(t, rd.lat, hd, cs.comp_codes[li], cs.comp_scales[li], ctarget, R, hd, 16, true);
        }
        const src = sh.kv_layer orelse return error.NoKvSource;
        const vis = rd.g(if (ratio == 1) .vis1 else .vis2);
        if (idx_all) {
            // topk_indices of every scanned key is 0 .. nb - 1 whatever the scores, then the visible mask (on the
            // device: no host round trip in the round)
            if (nb > 512) return notPorted(@src());
            try e.ops.iotaVis(e.s, vis, rd.cidx, nb, R);
            rd.kk = nb;
        } else if (lay.idx_wq_b != null) {
            const ih = c.index_heads;
            const id = c.index_head_dim;
            const k: tri_index.IndexK = .{ .fp4 = .{ .codes = cs.idx_codes[src], .scales = cs.idx_scales[src] } };
            if (c.quant == .fp8_mxfp4) {
                try fp8_linear.ropeHeads(e.fp8.?, e.s, rd.iq, rope.cos, rope.sin, pos, rd_dim, false, R, ih, id);
            } else {
                try tri_norm.ropeHeads(t, rd.iq, rope.cos, rope.sin, pos, rd_dim, false, R, ih, id);
            }
            try tri_attn.fp4QdP2(t, rd.iq, rd.iq4, R * ih * id);
            try tri_norm.rowmmWts(t, rd.x, c.hidden, lay.idx_proj_h, exact.indexScale(c.index_head_dim, c.index_heads), rd.iw, R, c.hidden, ih);
            const kk = @min(c.index_topk, nb);
            const pow2 = kk & (kk - 1) == 0;
            const after_src = c.candidate_source < li;
            const top: tri_index.TopK = .{ .top = rd.ktop, .ctx = @ptrCast(@constCast(e)), .run = prompt.torchTopk };
            if (pow2 and after_src and rd.has_cblk) {
                // past the pool's width: the pool's blocks scored alone (the same keys there; the -inf keys elsewhere
                // left out: the same top-k), then the selection
                const nblk = c.candidate_blocks;
                try tri_index.indexKeysCand(t, rd.iq4, k, rd.iw, vis, nb, rd.cblk, nblk, nblk, c.candidate_block, cbase, rd.keys, R, ih, id);
                try tri_index.topkSelect(t, rd.keys, nblk * c.candidate_block, kk, vis, rd.cidx, top, R, nblk * c.candidate_block);
            } else if (pow2 and li != c.candidate_source and !after_src and rd.split_top != 0 and R <= tri.decode_rows and
                nb >= @max(dec_split_from, 2 * @as(usize, e.comm.world) * kk) and 2 * @as(usize, e.comm.world) * R * kk <= rd.key_cap and
                idx_split.span(nb, e.comm.world, e.comm.rank).n >= kk)
            {
                // TF_DS_DEC_IDX_SPLIT (idx_split.zig, as prompt.splitKeyed for chunks): this rank scores its
                // span's columns (the same index_score keys there, its rows' pool base kept), keeps their k
                // largest, rebases them to the row's columns; the ranks' keys all-gather into keys and merge
                // takes the k largest — the same k keys the fused path below selects over the whole row.
                const world: usize = e.comm.world;
                const sp = idx_split.span(nb, world, e.comm.rank);
                const svis = rd.g(if (ratio == 1) .svis1 else .svis2);
                const vr = if (svis % 16 == 0) svis else blk: {
                    try e.ops.copyRows(e.s, svis, R * 8, rd.score, R * 8, R * 8, 1);
                    break :blk rd.score;
                };
                const sp_k = idx_split.nodeKeys(k, sp.c0, id);
                if (e.fp8 == null or ih != 32 or id != 128 or !try fp8_linear.indexScoreDecode(e.fp8.?, e.s, rd.iq4, sp_k, rd.iw, vr, sp.n, rd.keys, cbase, true, rd.tmax, R))
                    try tri_index.indexScore(t, rd.iq4, sp_k, rd.iw, vr, sp.n, rd.keys, cbase, true, rd.tmax, false, R, ih, id);
                try tri_index.topKeysPruned(t, rd.keys, sp.n, rd.tmax, kk, rd.split_top, rd.pbufs, top, R, sp.n);
                try e.ops.keysRebase(e.s, rd.split_top, kk, kk, sp.n, sp.c0, R);
                try e.comm.allGather(rd.split_top, rd.keys, R * kk, .i64, e.s);
                try idx_split.merge(t, e.ops, e.s, rd.keys, rd.keys + world * R * kk * 8, world, R, kk, vis, rd.cidx, top);
            } else if (pow2 and li != c.candidate_source) {
                // scores -> (the pool's mask) -> top-k keys in one launch, then the selection
                if (after_src and nb > c.candidate_blocks * c.candidate_block) return error.NoCandidatePool;
                const cand: ?tri_index.Cand = if (after_src) (if (rd.has_cand) .{ .mask = rd.cand, .stride = nb / c.candidate_block } else return error.NoCandidatePool) else null;
                if (nb > tri_index.topk_fused_max) {
                    // long buckets: each 64-key tile's maximum too; topk_select_pruned (the k best tiles, or torch's
                    // top-k of every key when there are no more tiles than k)
                    if (cand != null or e.fp8 == null or ih != 32 or id != 128 or !try fp8_linear.indexScoreDecode(e.fp8.?, e.s, rd.iq4, k, rd.iw, vis, nb, rd.keys, cbase, true, rd.tmax, R))
                        try tri_index.indexKeys(t, rd.iq4, k, rd.iw, vis, nb, cbase, cand, c.candidate_block, rd.tmax, kk, rd.keys, R, ih, id);
                    try tri_index.topkSelectPruned(t, rd.keys, nb, rd.tmax, kk, vis, rd.cidx, rd.pbufs, top, R, nb);
                } else {
                    if (cand != null or e.fp8 == null or ih != 32 or id != 128 or !try fp8_linear.indexScoreDecode(e.fp8.?, e.s, rd.iq4, k, rd.iw, vis, nb, rd.keys, cbase, true, null, R))
                        try tri_index.indexKeys(t, rd.iq4, k, rd.iw, vis, nb, cbase, cand, c.candidate_block, null, kk, rd.keys, R, ih, id);
                    try tri_index.topkSelect(t, rd.keys, nb, kk, vis, rd.cidx, top, R, nb);
                }
            } else if (pow2 and li == c.candidate_source) {
                // the candidate source: the scores, the pool from them, then their keys' top-k
                if (e.fp8 == null or ih != 32 or id != 128 or !try fp8_linear.indexScoreDecode(e.fp8.?, e.s, rd.iq4, k, rd.iw, vis, nb, rd.score, cbase, false, null, R))
                    try tri_index.indexScore(t, rd.iq4, k, rd.iw, vis, nb, rd.score, cbase, false, null, false, R, ih, id);
                const cb = c.candidate_block;
                if (nb > c.candidate_blocks * cb) {
                    // _candidate_blocks: the block maxima (the newest pinned), their candidate_blocks best (ties to the
                    // lower block, ascending), those with a finite maximum as block ids, the rest -1
                    const nbk = (nb + cb - 1) / cb;
                    try e.ops.blockMax(e.s, rd.score, nb, nb, cb, vis, rd.bmax, nbk, R);
                    try e.ops.topkIndices(e.s, rd.bmax, nbk, R, nbk, c.candidate_blocks, rd.pbufs.every, rd.pidx);
                    try e.ops.poolPick(e.s, rd.bmax, nbk, nbk, rd.pidx, c.candidate_blocks, 0, 0, rd.cblk, R);
                    rd.has_cblk = true;
                } else {
                    if (nb % cb != 0) return notPorted(@src()); // _candidates' padded path (buckets are whole blocks)
                    try e.ops.candFast(e.s, rd.score, nb, nb / cb, cb, vis, rd.cand, nb / cb, R);
                    rd.has_cand = true;
                }
                if (nb > tri_index.topk_fused_max) {
                    try tri_index.scoreKeys(t, rd.score, rd.tmax, rd.keys, R, nb);
                    try tri_index.topkSelectPruned(t, rd.keys, nb, rd.tmax, kk, vis, rd.cidx, rd.pbufs, top, R, nb);
                } else {
                    try tri_index.scoreKeys(t, rd.score, null, rd.keys, R, nb);
                    try tri_index.topkSelect(t, rd.keys, nb, kk, vis, rd.cidx, top, R, nb);
                }
            } else return notPorted(@src()); // the scores' topk_indices path (a top-k of no power of two)
            rd.kk = kk;
        }
        comp = .{ .fp4 = .{ .codes = cs.comp_codes[src], .scales = cs.comp_scales[src] } };
    }
    try rd.mark(e, .a_idx);
    // rot_attn: the merge applies the inverse RoPE and writes wo_a's rotated input rows; wo_ab with its fold
    const gk = lay.wo_a[0].k;
    const attn_base: tri_attn.Attn = .{
        .q = q0,
        .out = o0,
        .rows = R,
        .h = hh,
        .hd = hd,
        .sink = lay.sink,
        .wsrc = ring,
        .wsrc_rows = ring_rows,
        .wlo = rd.zero,
        .ring = true,
        .comp = comp,
        .idx = if (ratio != 0) rd.cidx else 0,
        .n_idx = if (ratio != 0) rd.kk else 0,
        .pos = pos,
        .scale = prompt.scale(hd),
        .window = c.window,
        .wbase = rd.g(.wbase),
        .cbase = cbase,
        .ring_rows = ring_rows,
        .rot = if (c.quant == .fp8_mxfp4) null else .{ .cos = rope.cos, .sin = rope.sin, .rd = rd_dim, .suh = rd.wo_suh[li], .xh = rd.xhwo, .gh = gk / hd },
        .parts = .{ .pm = rd.pm_, .pl = rd.pl_, .po = rd.po_ },
    };
    const use_native_attn = c.quant == .fp8_mxfp4 and e.fp8 != null and nativeAttnOn() and (hd == 128 or hd == 512) and hl % 16 == 0 and (!split_h or hl % 32 == 0) and (rd_dim == 64) and (ratio == 0 or rd.kk <= nativeAttnMaxKkFor(split_h));
    if (use_native_attn) {
        var attn_native = attn_base;
        attn_native.h = hl;
        try fp8_linear.sparseAttnDecodeRope(e.fp8.?, e.s, attn_native, rope.cos, rope.sin, split_h);
    } else {
        try tri_attn.sparseAttn(t, attn_base);
        if (split_h) {
            var attn_hi = attn_base;
            attn_hi.q = q1;
            attn_hi.out = o1;
            attn_hi.sink = lay.sink + hh * 4;
            try tri_attn.sparseAttn(t, attn_hi);
            try fp8_linear.ropeHeads(e.fp8.?, e.s, o0, rope.cos, rope.sin, pos, rd_dim, true, R, hh, hd);
            try fp8_linear.ropeHeads(e.fp8.?, e.s, o1, rope.cos, rope.sin, pos, rd_dim, true, R, hh, hd);
        } else if (c.quant == .fp8_mxfp4) {
            try fp8_linear.ropeHeads(e.fp8.?, e.s, rd.o, rope.cos, rope.sin, pos, rd_dim, true, R, hl, hd);
        }
    }
    try rd.mark(e, .a_core);
    const uw = lay.groups * lay.wo_a[0].n;
    if (c.quant == .fp8_mxfp4) {
        var xs: [8]u64 = undefined;
        var outs: [8]u64 = undefined;
        var lds: [8]usize = undefined;
        var oss: [8]usize = undefined;
        const half_g = lay.groups / 2;
        const o_ld = hh * hd;
        var col: usize = 0;
        for (lay.wo_a[0..lay.groups], 0..) |wo, gi| {
            xs[gi] = if (split_h) (if (gi < half_g) o0 else o1) + (gi % half_g) * gk * 2 else rd.o + gi * gk * 2;
            outs[gi] = rd.u + col * 2;
            lds[gi] = o_ld;
            oss[gi] = uw;
            col += wo.n;
        }
        const dts: [8]exl3_linear.DType = @splat(.bf16);
        try prompt.grouped(e, ch, R, lay.wo_a[0..lay.groups], xs[0..lay.groups], lds[0..lay.groups], outs[0..lay.groups], oss[0..lay.groups], dts[0..lay.groups]);
        try rd.mark(e, .a_woa);
        try rd.mark(e, .a_x);
        try prompt.grouped(e, ch, R, &.{lay.wo_b}, &.{rd.u}, &.{uw}, &.{rd.pa}, &.{lay.wo_b.n}, &.{.f32});
    } else {
        var calls: [exl3_linear.gmax]exl3_linear.Call = undefined;
        var col: usize = 0;
        var off: usize = 0;
        for (lay.wo_a[0..lay.groups], 0..) |wo, gi| {
            const rot: exl3_linear.RotOut = if (e.two) |tw| round2d.woRot(tw, lay, col) else .{ .suh = lay.wo_b.suh, .xh = rd.xb, .ldr = @intCast(lay.wo_b.k), .off = @intCast(col) };
            calls[gi] = .{ .layer = wo, .x = 0, .ldx = 0, .x_dtype = .bf16, .xh = rd.xhwo + off * 2, .y = rd.u + col * 2, .ldy = @intCast(uw), .y_dtype = .bf16, .counters = 0, .rot = rot };
            col += wo.n;
            off += R * wo.k;
        }
        try prompt.groupedRotated(e, ch, R, calls[0..lay.groups]);
        try rd.mark(e, .a_woa);
        if (e.two) |tw| try round2d.woExchange(tw, e, rd.xb, R); // 2D: the column partner's half of wo_b's input rows
        try rd.mark(e, .a_x);
        var cb_call = [_]exl3_linear.Call{.{ .layer = lay.wo_b, .x = 0, .ldx = 0, .x_dtype = .bf16, .xh = rd.xb, .y = rd.pa, .ldy = @intCast(lay.wo_b.n), .y_dtype = .f32, .counters = 0 }};
        try prompt.groupedRotated(e, ch, R, &cb_call);
    }
    // the prefetch behind wo_b: the ffn mix's weights, the router, the shared expert's gate
    if (l2_skip & 2 == 0) try rd.prefetch(e, &.{ .{ lay.hc_ffn[0], hcFnBytes(c) }, .{ lay.gate_w, @as(u64, c.experts) * c.hidden * 2 }, lay.experts.shared_gate, lay.experts.shared_up, lay.experts.shared_down }, l2_mb[1] << 20);
}

/// Model.moe of a decode window (shared_side off: SHARED_OVERLAP unset in the served lane): the gate's chunk sums
/// (rowmm_gate), the routing with the shared expert in every row's last slot, the routed experts' decode path.
fn moe(e: *const Engine, rd: *Round, ch: *const Chunk, li: usize) !void {
    const lay = e.w.layers[li];
    const c = e.c;
    const R = rd.r;
    const sl = e.slots();
    const kc: usize = if (R > 8 and lay.gate_w_bf16 != 0) blk: {
        // Deterministic cublasLt tcgen05 BF16 (fixed sk=4, ~6 us flat across R=9..128; R<=8 stays on faster 3.5 us rowmmGate)
        try e.blas.linearBf16Strided(rd.x, c.hidden, lay.gate_w_bf16, rd.gl, c.experts, true, R, c.hidden, c.experts);
        break :blk 0;
    } else if (R > 32 and e.fp8 != null) blk: {
        try fp8_linear.routerGate(e.fp8.?, e.s, rd.x, c.hidden, lay.gate_w, rd.gl, R, c.hidden, c.experts);
        break :blk 0;
    } else try tri_norm.rowmmGate(e.t, rd.x, c.hidden, lay.gate_w, rd.gl, R, c.hidden, c.experts);
    const routed = if (e.fp8 != null and nativeRouteOn())
        try fp8_linear.route(e.fp8.?, e.s, rd.gl, kc, lay.gate_b, c.top_k, c.routed_scaling, lay.experts.count - 1, rd.pick, rd.mw, R, c.experts, sl)
    else
        false;
    if (!routed) try tri_norm.route(e.t, rd.gl, kc, lay.gate_b, c.top_k, c.routed_scaling, lay.experts.count - 1, rd.pick, rd.mw, R, c.experts, sl);
    try rd.mark(e, .m_rt);
    if (lay.experts.mxfp4 != null) {
        const pb: ?*const cublas.Blas = if (rd.par_blas) |*b| b else null;
        try mxfp4_experts.decode(e.mx.?, e.fp8.?, e.blas, pb, e.s, rd.par, rd.par_fork, rd.par_join, lay.experts, ch.mxs, rd.x, c.hidden, rd.pick, rd.mw, rd.pm, R, sl, c.swiglu_limit);
    } else if (e.two) |tw| if (tw.ir != 0) {
        // 2D with the parity split: the rest's gate / up in the main launch (else beside it), the packs exchanged and
        // assembled, down
        if (e.par) |pk|
            try exl3_experts2d.decodeGateUpOne(e.ex, pk, e.s, lay.experts, ch.xsd, tw.rest_dec.?, rd.x, c.hidden, rd.pick, rd.mw, rd.pm, R, c.swiglu_limit)
        else
            try exl3_experts2d.decodeGateUpParity(e.ex, e.ops, e.s, rd.par, rd.par_fork, rd.par_join, lay.experts, ch.xsd, tw.rest_dec.?, rd.x, c.hidden, rd.pick, rd.mw, rd.pm, R, c.swiglu_limit);
        try rd.mark(e, .m_gu);
        try tw.assembleParity(e, lay.experts, ch.xsd.xd, rd.pick, R * ch.xsd.slots);
        try rd.mark(e, .m_x);
        try exl3_experts2d.decodeDown(e.ex, e.s, lay.experts, ch.xsd, tw.xd_full, rd.pick, rd.mw, rd.pm, R);
    } else {
        // 2D (round2d.experts, the profile's marks between): gate / up, the intermediate's exchange, down
        try exl3_experts2d.decodeGateUp(e.ex, e.s, lay.experts, ch.xsd, rd.x, c.hidden, rd.pick, rd.mw, rd.pm, R, c.swiglu_limit);
        try rd.mark(e, .m_gu);
        try tw.catRank(e, ch.xsd.xd, tw.xd_full, R * ch.xsd.slots, tw.gu, 2);
        try rd.mark(e, .m_x);
        try exl3_experts2d.decodeDown(e.ex, e.s, lay.experts, ch.xsd, tw.xd_full, rd.pick, rd.mw, rd.pm, R);
    } else try exl3_experts.decode(e.ex, e.s, lay.experts, ch.xsd, rd.x, c.hidden, rd.pick, rd.mw, rd.pm, R, c.swiglu_limit);
    // the prefetch behind the experts: the next layer's attention mix and input linears (an Engram layer: the first
    // 4 MiB of its wkv), after the last layer the head
    if (li + 1 < e.w.layers.len) {
        const use_bf16 = R >= fp8_linear.bf16_min_m;
        const nx = e.w.layers[li + 1];
        if (nx.engram_wkv) |ew| {
            if (l2_skip & 4 == 0) try rd.prefetch(e, &.{linearBytes(ew, use_bf16)}, l2_mb[3] << 20);
        } else {
            if (l2_skip & 4 == 0) try rd.prefetch(e, &.{ .{ nx.hc_attn[0], hcFnBytes(c) }, linearBytes(nx.wq_a, use_bf16), linearBytes(nx.wkv, use_bf16), if (nx.comp_wkv) |x| linearBytes(x, use_bf16) else .{ 0, 0 }, if (nx.comp_wgate) |x| linearBytes(x, use_bf16) else .{ 0, 0 }, linearBytes(nx.wq_b, use_bf16) }, l2_mb[2] << 20);
        }
    } else try rd.prefetch(e, &.{linearBytes(e.w.head, R >= fp8_linear.bf16_min_m)}, l2_mb[2] << 20);
}

/// A linear's weight bytes (for L2 prefetch): EXL3 trellis, cached BF16, or FP8 (1 B/elem) / BF16 (2 B/elem).
fn linearBytes(l: weights.Linear, use_bf16: bool) [2]u64 {
    if (l.is_fp8) {
        if (use_bf16 and l.bf16 != 0) return .{ l.bf16, @as(u64, l.k) * l.n * 2 };
        return .{ l.words, @as(u64, l.k) * l.n * (if (l.suh != 0) @as(u64, 1) else 2) };
    }
    return .{ l.words, @as(u64, l.k) * l.n * l.k2 / 16 };
}

/// Halve decode RoCE v2 RDMA all-gather payload (f32 -> bf16 -> gather -> f32) for attn/MoE partials (TF_RDMA_BF16=0|1).
pub var rdma_bf16: bool = false;

/// Decode all-gather of attention / MoE partials [R, D] fp32 into [world, R, D] fp32.
/// When rdma_bf16 is active on TP=2, converts f32->bf16, gathers half the bytes over RDMA/NCCL, and widens back to f32.
fn gatherDecode(e: *const Engine, rd: *const Round, src: u64, dst: u64, count: usize) !void {
    if (rdma_bf16 and e.world == 2 and e.two == null and count % 8 == 0) {
        if (e.ring) |r| {
            if (count <= r.s.max_bytes / 2) return r.gatherBf16(e.s, src, count, dst);
        }
        try e.ops.f32ToBf16Vec8(e.s, src, rd.pa16, count);
        try e.comm.allGather(rd.pa16, rd.ga16, count * 2, .u8, e.s);
        try e.ops.bf16ToF32Vec8(e.s, rd.ga16, dst, e.world * count);
        return;
    }
    try e.gatherF32(src, dst, count);
}

/// Whether a rank's decode all-gather is the identity, so the gathered buffer may alias the partial it gathers
/// (Engine.gatherF32 skips dst == src at world == 1; the 2D split's quarters/pair gathers really move bytes).
/// The alias is sound only under the round's pending discipline: the partial (pa/pm, dr.pa/dr.pm) is written,
/// then pending names the gathered buffer, and that pending post is consumed (read-only) by the next mix before
/// the partial's producer runs again — verified at every pa/ga/pm/gm site in round.zig and draft.zig.
pub fn zeroCopyGather(world: usize, two: bool) bool {
    return world == 1 and !two;
}

test "zero-copy TP=1 gathers alias only when the gather is the identity" {
    try std.testing.expect(zeroCopyGather(1, false));
    try std.testing.expect(!zeroCopyGather(1, true));
    try std.testing.expect(!zeroCopyGather(2, false));
    try std.testing.expect(!zeroCopyGather(2, true));
    try std.testing.expect(!zeroCopyGather(4, true));
}

/// A measurement's L2 prefetches left out (TF_DS_L2_SKIP, read at Model.open: bit 1 the "attn" fork after q, 2 the "moe"
/// fork after wo_b, 4 the "next" fork after the experts); 0 in service.
pub var l2_skip: u8 = 0;

/// The forks' MiB (the served L2_ATTN_MB, L2_MOE_MB, L2_NEXT_MB and L2_STRETCH_END_MB: 16, 8, 16, 4; TF_DS_L2_ATTN_MB,
/// TF_DS_L2_MOE_MB, TF_DS_L2_NEXT_MB, TF_DS_L2_STRETCH_END_MB at Model.open).
pub var l2_mb: [4]u64 = .{ 16, 8, 16, 4 };

/// An mHC mix's weights hc_*_fn: fp32 [24, hc * d].
fn hcFnBytes(c: anytype) u64 {
    return 24 * @as(u64, c.hc) * c.hidden * 4;
}

/// A round's GPU time by phase (tf-dsv41-lanes --profile 2): a timing event on the main stream at each phase's end,
/// the elapsed times read after the round. Eager rounds only (in a graph the events would be captured).
pub const PhaseTimer = struct {
    pub const Phase = enum(u8) { start, embed, engram, mix_attn, attn, gather_a, mix_ffn, moe, gather_m, post, head, a_in, a_q, a_idx, a_core, a_woa, a_x, m_rt, m_gu, m_x };
    pub const phases = @typeInfo(Phase).@"enum".field_names;
    const max_marks = 1024;
    events: []cuda.Event,
    phase: [max_marks]Phase = undefined,
    n: usize = 0,
    ms: [phases.len]f64 = @splat(0),
    rounds: u64 = 0,
    gpa: std.mem.Allocator,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver) !PhaseTimer {
        const ev = try gpa.alloc(cuda.Event, max_marks);
        var made: usize = 0;
        errdefer {
            for (ev[0..made]) |*x| x.deinit();
            gpa.free(ev);
        }
        for (ev) |*x| {
            x.* = try cuda.Event.init(d, true);
            made += 1;
        }
        return .{ .events = ev, .gpa = gpa };
    }

    pub fn deinit(t: *PhaseTimer) void {
        for (t.events) |*x| x.deinit();
        t.gpa.free(t.events);
    }

    pub fn mark(t: *PhaseTimer, s: cuda.Stream, p: Phase) !void {
        if (t.n == max_marks) return;
        try t.events[t.n].record(s);
        t.phase[t.n] = p;
        t.n += 1;
    }

    /// The round's marks read: each phase's time is from the mark before it to its own.
    pub fn finish(t: *PhaseTimer) !void {
        if (t.n == 0) return;
        try t.events[t.n - 1].synchronize();
        for (1..t.n) |i| t.ms[@backingInt(t.phase[i])] += try cuda.Event.elapsedMs(t.events[i - 1], t.events[i]);
        t.n = 0;
        t.rounds += 1;
    }
};

/// What a stretch of a round leaves the next on the host: the stream buffers' roles, the taps written, the latest kv
/// source and selection, the indexer's pool flags and k. Every round starts from the same roles (the buffers' contents
/// never carry over), so a stretch's launches and what it leaves depend on its rows and bucket alone.
const Carry = struct {
    h: u64,
    spare: u64,
    pre: u64,
    pre_f: u64,
    ntap: usize = 0,
    sh: prompt.Shared = .{},
    kk: usize = 0,
    has_cand: bool = false,
    has_cblk: bool = false,
};

/// The rounds' stretches as CUDA graphs (the served graph.py: one capture a rows and context bucket, the round cut
/// before each Engram layer, whose rows the host reads between the stretches): a stretch is captured the first time
/// its (rows, bucket, stretch) comes up and replayed after, with what it leaves. The same launches with the same
/// arguments as the eager round, so the same bytes.
pub const Graphs = struct {
    gpa: std.mem.Allocator,
    map: std.AutoHashMapUnmanaged(Key, Entry) = .empty,

    pub const Key = struct { rows: u32, bucket: u64, stretch: u32, greedy: bool = false };
    const Entry = struct { exec: cuda.graph.Exec, start: Carry, end: Carry };

    pub fn init(gpa: std.mem.Allocator) Graphs {
        return .{ .gpa = gpa };
    }

    pub fn deinit(g: *Graphs) void {
        var it = g.map.valueIterator();
        while (it.next()) |en| en.exec.deinit();
        g.map.deinit(g.gpa);
        g.* = undefined;
    }

    /// The captured stretches.
    pub fn count(g: *const Graphs) usize {
        return g.map.count();
    }

    fn run(g: *Graphs, key: Key, e: *const Engine, rd: *Round, ch: *const Chunk, cs: *const Caches, rings: []const u64, cy: *Carry, li: usize, end: usize) !void {
        if (g.map.getPtr(key)) |en| {
            if (!std.meta.eql(en.start, cy.*)) return error.GraphStateMismatch;
            try en.exec.launchOn(e.s);
            cy.* = en.end;
            rd.kk = cy.kk;
            rd.has_cand = cy.has_cand;
            rd.has_cblk = cy.has_cblk;
            return;
        }
        const start = cy.*;
        try cuda.graph.beginCapture(e.s, .thread_local);
        stretch(e, rd, ch, cs, rings, cy, li, end, null) catch |err| {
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
        try g.map.put(g.gpa, key, .{ .exec = exec, .start = start, .end = cy.* });
        try exec.launchOn(e.s);
    }
};

/// A round of these rows through every layer and the head: rd.logits [R, vocab] and rd.taps. The caches (ring, the
/// compressed rows, the positional store) are the prompt's, extended by the rows; eh: the Engram host (the rows' n-grams
/// hashed from `seq`, the whole sequence's ids through the rows'). With `graphs` each stretch runs as its graph and a
/// probe sees only the round's end (its logits and taps).
pub fn forward(e: *const Engine, rd: *Round, ch: *const Chunk, cs: *const Caches, rings: []const u64, eh: ?*prompt.EngramHost, seq: []const i32, rows: Rows, pool_cap: usize, probe: ?Probe, graphs: ?*Graphs) !void {
    const w = e.w;
    const R = rows.ids.len;
    if (R == 0 or R > e.round_rows or rows.pos.len != R) return error.BadRound;
    rd.r = R;
    // kernels.round_rows(): up to the round's bound its rows take the row-invariant decode kernels
    const bound = tri.decode_rows;
    tri.decode_rows = e.round_rows;
    defer tri.decode_rows = bound;
    var deepest: usize = 0;
    for (rows.pos) |p| deepest = @max(deepest, @as(usize, @intCast(p)) + 1);
    rd.bucket = bucketFor(deepest, pool_cap);
    rd.has_cand = false;
    rd.has_cblk = false;
    rd.kk = 0;
    try setGlue(e, rd, rows);
    var cy: Carry = .{ .h = rd.h, .spare = rd.h_alt, .pre = rd.pre, .pre_f = rd.pre_f };
    // the round's Engram reads, every layer's at once (AIO): hashed and submitted once the first stretch is issued
    // (its GPU time covers the reads), landed on the host before each Engram layer's stretch
    var ah: Ahead = .{};
    var ahead = e.c.engram_layers.slice().len == 0;
    // the stretches: cut before each Engram layer (TF_DS_ENGRAM_SPLIT on), its rows read on the host before it
    var li: usize = 0;
    var sn: u32 = 0;
    try rd.clock(e, Round.clock_start);
    rd.launch_mark = cuda.launch.count;
    // Fast path: when all Engram tables are RAM-mapped (e.g., 494 GiB GB300), hash + decode + pinned async-upload
    // EVERY Engram layer into its own rd.e_in[j] upfront, then run ALL 40 layers + head in ONE unified CUDA graph!
    const elayers = e.c.engram_layers.slice();
    const all_mapped = elayers.len > 0 and elayers.len <= 2 and eh != null and blk: {
        for (elayers) |eli| {
            const tbl = eh.?.tables.layers.get(eli) orelse break :blk false;
            if (!tbl.isMapped()) break :blk false;
        }
        break :blk true;
    };
    if (all_mapped) {
        try engramPrepAllMapped(e, rd, eh.?, seq, rows);
        try rd.clock(e, Round.clock_wait);
        if (graphs) |g| {
            try g.run(.{ .rows = @intCast(R), .bucket = rd.bucket, .stretch = 0, .greedy = rd.greedy_head }, e, rd, ch, cs, rings, &cy, 0, w.layers.len);
        } else try stretch(e, rd, ch, cs, rings, &cy, 0, w.layers.len, probe);
        try rd.clock(e, Round.clock_tail);
    } else {
        while (li < w.layers.len) : (sn += 1) {
            var end = li + 1;
            while (end < w.layers.len and w.layers[end].engram_wkv == null) end += 1;
            if (w.layers[li].engram_wkv != null) {
                const eh_nn = eh orelse return error.NoEngramTables;
                if (!ahead) {
                    try engramAheadHash(e, eh_nn, seq, rows, &ah);
                    ahead = true;
                }
                const j = std.mem.indexOfScalar(u16, elayers, @intCast(li)) orelse return error.NotAnEngramLayer;
                if (ah.aio and !ah.submitted[j]) try engramAheadSubmit(e, eh_nn, &ah, j);
                try engramLand(e, rd, eh_nn, &ah, li);
            }
            try rd.clock(e, Round.clock_wait);
            if (graphs) |g| {
                try g.run(.{ .rows = @intCast(R), .bucket = rd.bucket, .stretch = sn, .greedy = rd.greedy_head and end == w.layers.len }, e, rd, ch, cs, rings, &cy, li, end);
            } else try stretch(e, rd, ch, cs, rings, &cy, li, end, probe);
            try rd.clock(e, Round.clock_tail);
            // Staggered AIO submit: hash once after stretch 0, and submit ONLY the next Engram layer while the GPU runs
            // this stretch (so L14's io_submit + NVMe read runs completely behind L1..L13 instead of stalling after L0!).
            if (end < w.layers.len and w.layers[end].engram_wkv != null) {
                const eh_nn = eh orelse return error.NoEngramTables;
                if (!ahead) {
                    try engramAheadHash(e, eh_nn, seq, rows, &ah);
                    ahead = true;
                }
                const next_j = std.mem.indexOfScalar(u16, elayers, @intCast(end)) orelse return error.NotAnEngramLayer;
                if (ah.aio and !ah.submitted[next_j]) try engramAheadSubmit(e, eh_nn, &ah, next_j);
            }
            li = end;
        }
    }
    if (graphs != null) {
        try Probe.check(probe, .logits, w.layers.len, rd.logits);
        if (cy.ntap > 0) try Probe.check(probe, .taps, w.layers.len, rd.taps);
    }
}

/// Layers li .. end of a round (the first stretch starts with the rows' streams, the last ends with the head), from
/// what the stretch before left (cy), which it updates. No host step: the Engram rows are in rd.e_in already.
fn stretch(e: *const Engine, rd: *Round, ch: *const Chunk, cs: *const Caches, rings: []const u64, cy: *Carry, li: usize, end: usize, probe: ?Probe) !void {
    const c = e.c;
    const w = e.w;
    const t = e.t;
    const R = rd.r;
    const d = c.hidden;
    if (li == 0) {
        try rd.mark(e, .start);
        try tri_basic.embedInit(t, w.embed, rd.ids, cy.h, cy.pre, R, d, c.hc);
        try rd.mark(e, .embed);
    }
    var sh = cy.sh;
    var h = cy.h;
    var spare = cy.spare;
    var pre = cy.pre;
    var pre_f = cy.pre_f;
    var ntap = cy.ntap;
    var pending: ?u64 = null;
    for (li..end) |l| {
        const lay = w.layers[l];
        rd.cur_ratio = lay.ratio;
        if (lay.engram_wkv) |ew| {
            // TF_DS_ENGRAM_FUSE (default on): the projection, gather and rank sum read only rd.e_in (ready
            // since the round's start), so they issue ahead of the pending post's joinSide -- neither the
            // side-stream wait nor the post then delays this rank's ek staging behind the last MoE gather,
            // and the post (purely local) runs while the ek gather is in flight. =0: the post first.
            const early = engram.fuseOn() and pending != null;
            if (!early) if (pending) |gp| {
                try rd.joinSide(e);
                try postPending(e, rd, gp, h, h, R, d);
                pending = null;
            };
            const ej = std.mem.indexOfScalar(u16, c.engram_layers.slice(), @intCast(l)) orelse return error.NotAnEngramLayer;
            try prompt.grouped(e, ch, R, &.{ew}, &.{rd.e_in[ej]}, &.{ew.k}, &.{rd.ek}, &.{ew.n}, &.{.f32});
            try Probe.check(probe, .engram_proj, l, rd.ek);
            const en = if (e.two) |tw| tw.engramWidth() else ew.n;
            if (e.world == 1) {
                try Probe.check(probe, .engram_gather, l, rd.ek);
                try e.ops.toBf16(e.s, rd.ek, rd.ekv, R * en);
            } else {
                // the ek -> ekg gather stays FP32: two Engram layers a round, R * ew.n values — a BF16 wire
                // would round every rank's projection for no measurable time (the lossless choice)
                if (e.two) |tw| try tw.quarters(e, rd.ek, rd.ekg, R, tw.ew, 4) else try e.gatherF32(rd.ek, rd.ekg, R * ew.n);
                try Probe.check(probe, .engram_gather, l, rd.ekg);
                if (e.world != 2) return notPorted(@src());
                try e.ops.add2Bf16(e.s, rd.ekg, rd.ekg + R * en * 4, rd.ekv, R * en);
            }
            if (early) {
                try rd.joinSide(e);
                try postPending(e, rd, pending.?, h, h, R, d);
                pending = null;
            }
            try tri_basic.engramGate(t, h, rd.ekv, lay.engram_qk, spare, c.eps, R, d);
            std.mem.swap(u64, &h, &spare);
            try rd.mark(e, .engram);
        }
        // the attention mixes, the pending post fused in (pre_mix)
        h = try mix(e, rd, h, &spare, &pending, lay.hc_attn, pre, lay.attn_norm, rd.pre_a, R);
        try rd.mark(e, .mix_attn);
        if (std.mem.indexOfScalar(u16, c.dspark_taps.slice(), @intCast(l)) != null) {
            // one launch a tap, straight into its block of the taps buffer
            try tri_basic.tap(t, h, rd.taps + ntap * d * 2, c.dspark_taps.slice().len * d, R, d);
            ntap += 1;
        }
        try Probe.check(probe, .attn_in, l, rd.x);
        try attention(e, rd, ch, cs, rings, &sh, l);
        try rd.mark(e, .attn);
        try Probe.check(probe, .attn_out, l, rd.pa);
        if (e.two) |tw| try tw.quarters(e, rd.pa, rd.ga, R, tw.ow, 4) else try gatherDecode(e, rd, rd.pa, rd.ga, R * d);
        try rd.mark(e, .gather_a);
        try Probe.check(probe, .attn_gather, l, rd.ga);
        pending = rd.ga;
        h = try mix(e, rd, h, &spare, &pending, lay.hc_ffn, rd.pre_a, lay.ffn_norm, pre_f, R);
        try rd.mark(e, .mix_ffn);
        try Probe.check(probe, .moe_in, l, rd.x);
        try moe(e, rd, ch, l);
        try rd.mark(e, .moe);
        try Probe.check(probe, .moe_out, l, rd.pm);
        if (e.two) |tw| try tw.quarters(e, rd.pm, rd.gm, R, tw.dw, 4) else try gatherDecode(e, rd, rd.pm, rd.gm, R * d);
        try rd.mark(e, .gather_m);
        if (rd.clk_layers) try rd.clock(e, @intCast(64 + l));
        try Probe.check(probe, .moe_gather, l, rd.gm);
        pending = rd.gm;
        std.mem.swap(u64, &pre, &pre_f);
    }
    try rd.joinSide(e); // (a stretch ends joined: the post reads the side work's post and comb)
    try rd.joinPrefetch(e);
    if (pending) |gp| try postPending(e, rd, gp, h, h, R, d);
    try rd.mark(e, .post);
    cy.* = .{ .h = h, .spare = spare, .pre = pre, .pre_f = pre_f, .ntap = ntap, .sh = sh, .kk = rd.kk, .has_cand = rd.has_cand, .has_cblk = rd.has_cblk };
    if (end < w.layers.len) return;
    // the head on every row: the logits, the ranks' columns in rank order (g.permute(1, 0, 2))
    try tri_basic.collapseNorm(t, h, pre, w.norm, rd.xc, c.eps, R, d);
    const hn: usize = w.head.n;
    try prompt.grouped(e, ch, R, &.{w.head}, &.{rd.xc}, &.{d}, &.{rd.hl}, &.{hn}, &.{.f32});
    try Probe.check(probe, .head_cols, w.layers.len, rd.hl);
    const hh = if (e.two) |tw| tw.hw[0] + tw.hw[1] else hn; // a rank's vocabulary half (2D: both pairs' quarters)
    if (rd.greedy_head and probe == null and e.world == 2 and e.two == null) {
        // Greedy TP=2 shortcut: local argmax over hn cols -> gather R*16 B instead of R*hn*4 B (33 MiB at R=128) -> reduce.
        try e.ops.argmaxValIdx(e.s, rd.hl, hn, hn, R, rd.amax_loc);
        try e.gatherF32(rd.amax_loc, rd.amax_g, R * 4);
        try e.ops.argmaxReduce2(e.s, rd.amax_g, R, hn, rd.amax_out);
        try rd.mark(e, .head);
        if (ntap > 0) try Probe.check(probe, .taps, w.layers.len, rd.taps);
        return;
    }
    if (e.two) |tw| try tw.quarters(e, rd.hl, rd.hg, R, tw.hw, 4) else try e.gatherF32(rd.hl, rd.hg, R * hn);
    try Probe.check(probe, .head_gather, w.layers.len, rd.hg);
    for (0..e.world) |k| try e.ops.copyRows(e.s, rd.hg + k * R * hh * 4, hh * 4, rd.logits + k * hh * 4, e.world * hh * 4, hh * 4, R);
    try rd.mark(e, .head);
    try Probe.check(probe, .logits, w.layers.len, rd.logits);
    if (ntap > 0) try Probe.check(probe, .taps, w.layers.len, rd.taps);
}

/// TF_DS_NATIVE_ATTN_MAX_KK (default 512 on split_h H=64 TP=1, 128 on H=32 TP=2): the largest indexer pick count
/// the native attention takes. `rd.kk` depends only on layer/context, never on R, so D0==D1 parity never depends on R.
pub fn parseNativeAttnMaxKkFor(text: ?[]const u8, split_h: bool) usize {
    const def: usize = if (split_h) 512 else 128;
    const t = text orelse return def;
    return std.fmt.parseInt(usize, t, 10) catch def;
}

pub fn parseNativeAttnMaxKk(text: ?[]const u8) usize {
    return parseNativeAttnMaxKkFor(text, true);
}

pub fn nativeAttnMaxKkFor(split_h: bool) usize {
    const S = struct {
        var init: bool = false;
        var override: ?usize = null;
    };
    if (!S.init) {
        if (std.c.getenv("TF_DS_NATIVE_ATTN_MAX_KK")) |v| {
            S.override = std.fmt.parseInt(usize, std.mem.span(v), 10) catch null;
        }
        S.init = true;
    }
    return S.override orelse (if (split_h) @as(usize, 512) else 128);
}

pub fn nativeAttnMaxKk() usize {
    return nativeAttnMaxKkFor(true);
}

/// TF_DS_HC_W1_FUSE=2 (default off): at world == 1 a mix posts through the fused
/// hcPostCollapseNormW1 + hcPre2SideW1(collapsed=true) instead of hcPostW1 + collapsed=false,
/// for a clean live A/B. Any other value (including "1") keeps the default path.
pub fn parseHcW1FuseCollapse(text: ?[]const u8) bool {
    const t = text orelse return false;
    return std.mem.eql(u8, t, "2");
}

pub fn hcW1FuseCollapse() bool {
    const S = struct {
        var init: bool = false;
        var val: bool = false;
    };
    if (!S.init) {
        S.val = parseHcW1FuseCollapse(if (std.c.getenv("TF_DS_HC_W1_FUSE")) |v| std.mem.span(v) else null);
        S.init = true;
    }
    return S.val;
}

/// TF_DS_NATIVE_ROUTE (default on): bit-exact native sm_103a top-k MoE routing kernel (fp8_linear.route).
pub fn nativeRouteOn() bool {
    const S = struct {
        var init: bool = false;
        var val: bool = true;
    };
    if (!S.init) {
        if (std.c.getenv("TF_DS_NATIVE_ROUTE")) |v| S.val = !std.mem.eql(u8, std.mem.span(v), "0");
        S.init = true;
    }
    return S.val;
}

/// TF_DS_NATIVE_ATTN (default on): native sm_103a sparse attention decode + fused inverse RoPE on fp8_mxfp4
/// (row-invariant across R=1..96; gated only on layer/context `rd.kk <= nativeAttnMaxKk()` so D0==D1 parity never depends on R).
pub fn nativeAttnOn() bool {
    const S = struct {
        var init: bool = false;
        var val: bool = true;
    };
    if (!S.init) {
        if (std.c.getenv("TF_DS_NATIVE_ATTN")) |v| S.val = !std.mem.eql(u8, std.mem.span(v), "0");
        S.init = true;
    }
    return S.val;
}

/// A pending gathered partials' post alone (an Engram layer's, a stretch's last): hcPostW1 at world == 1, else
/// hcPostNative under TF_DS_NATIVE_HC, else _hc_post. The caller joins the side stream first (post/comb).
fn postPending(e: *const Engine, rd: *Round, gp: u64, h: u64, out: u64, R: usize, d: usize) !void {
    if (e.world == 1) return e.ops.hcPostW1(e.s, gp, h, rd.post, rd.comb, out, R, d);
    if (e.two == null and ops_mod.native_hc and ops_mod.Ops.hcNativeOk(e.world, d) and (gp | h | out) % 16 == 0)
        return e.ops.hcPostNative(e.s, gp, e.world, h, rd.post, rd.comb, out, R, d);
    return tri_basic.hcPost(e.t, gp, h, rd.post, rd.comb, out, e.world, R, d);
}

/// rounds.py pre_mix: hc_pre2 of the streams h with the pending gathered partials posted in (into the spare buffer,
/// which becomes the streams), the Sinkhorn half deferred to the side stream (this one); returns the streams.
fn mix(e: *const Engine, rd: *Round, h: u64, spare: *u64, pending: *?u64, params: [3]u64, pre_in: u64, norm: u64, pre_out: u64, R: usize) !u64 {
    const c = e.c;
    try rd.joinSide(e);
    defer if (rd.side) |s| if (rd.join.?.record(s)) {
        rd.side_out = true;
    } else |_| {};
    if (pending.*) |gp| {
        if (e.world == 1) {
            if (hcW1FuseCollapse()) {
                // TF_DS_HC_W1_FUSE=2 (opt-in A/B): post+collapse+RMSNorm fused, finish already done.
                try e.ops.hcPostCollapseNormW1(e.s, gp, h, rd.post, rd.comb, pre_in, norm, spare.*, rd.x, c.eps, R, c.hidden);
                const out = try tri_hc.hcPre2SideW1(e.t, spare.*, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, rd.x, pre_out, rd.post, rd.comb, rd.part, rd.sink, true, R, c.hidden);
                pending.* = null;
                spare.* = h;
                return out;
            }
            if (!ops_mod.hc_w1_fuse) {
                try e.ops.hcPostW1(e.s, gp, h, rd.post, rd.comb, spare.*, R, c.hidden);
                const out = try tri_hc.hcPre2(e.t, spare.*, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, rd.x, pre_out, rd.post, rd.comb, rd.part, null, rd.sink, R, c.hidden);
                pending.* = null;
                spare.* = h;
                return out;
            }
            // WORLD=1 hc_dots: post (+ collapse+norm) on main stream, _hc_mix_part(WORLD=1,POSTED=0) + _hc_sinkhorn on side stream.
            try e.ops.hcPostW1(e.s, gp, h, rd.post, rd.comb, spare.*, R, c.hidden);
            const out = try tri_hc.hcPre2SideW1(e.t, spare.*, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, rd.x, pre_out, rd.post, rd.comb, rd.part, rd.sink, false, R, c.hidden);
            pending.* = null;
            spare.* = h;
            return out;
        }
        const posted: tri_hc.Posted = .{ .gathered = gp, .world = e.world, .h_out = spare.* };
        // TF_DS_NATIVE_HC (default on): hc_dots' main-stream pair (_hc_post_only + the deferred finish's
        // collapse, the second reading the streams the first just wrote) as one native pass; the side
        // _hc_mix_part + _hc_sinkhorn are hcPre2's own. =0 restores the two Triton launches.
        const out = if (e.two == null and tri_hc.nativeHcOk(e.world, c.hidden, gp, h, spare.*, rd.x, norm))
            try tri_hc.hcPre2NativePost(e.t, e.ops, h, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, rd.x, pre_out, rd.post, rd.comb, rd.part, posted, rd.sink, R, c.hidden)
        else
            try tri_hc.hcPre2(e.t, h, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, rd.x, pre_out, rd.post, rd.comb, rd.part, posted, rd.sink, R, c.hidden);
        pending.* = null;
        spare.* = h;
        return out;
    }
    return tri_hc.hcPre2(e.t, h, params[0], params[1], params[2], pre_in, norm, c.eps, c.hc_eps, c.hc_iters, rd.x, pre_out, rd.post, rd.comb, rd.part, null, rd.sink, R, c.hidden);
}

/// A round's Engram reads, ahead of the stretches that use them: every window's n-grams hashed once (all the Engram
/// layers), each layer's ids in its own part of the host buffers; with AIO each layer's reads are submitted right
/// after the stretch immediately preceding it is launched (staggered so L14's io_submit runs during L1..L13).
const Ahead = struct { ids: [2]u64 = .{ 0, 0 }, submitted: [2]bool = .{ false, false }, aio: bool = false, R: usize = 0 };

/// Layer slot j's first row in the Engram host's buffers (a round's rows of each Engram layer apart).
fn aheadRow(j: usize) usize {
    return j * max_rows;
}

fn engramAheadHash(e: *const Engine, eh: *prompt.EngramHost, seq: []const i32, rows: Rows, ah: *Ahead) !void {
    const c = e.c;
    const R = rows.ids.len;
    const cols = eh.hasher.cols();
    const k = eh.hi - eh.lo;
    const one = [_]Window{.{ .row = 0, .n = R, .seq = seq }};
    const windows = rows.windows orelse &one;
    if (c.engram_layers.slice().len > 2 or eh.flat.len < 2 * max_rows * k) return error.EngramShape;
    const t0 = stamp(eh);
    for (windows) |w| {
        const start: usize = @intCast(rows.pos[w.row]);
        if (w.row + w.n > R or w.seq.len < start + w.n) return error.ShortSequence;
        const per = eh.hasher.layers * cols;
        eh.hasher.hashes(w.seq, start, w.n, eh.hashes[w.row * per .. (w.row + w.n) * per]);
    }
    ah.* = .{ .aio = eh.aio != null, .R = R };
    for (c.engram_layers.slice(), 0..) |_, j| {
        const f0 = aheadRow(j) * k;
        for (0..R) |r| {
            for (0..k) |q| eh.flat[f0 + r * k + q] = eh.hashes[(r * eh.hasher.layers + j) * cols + eh.lo + q];
        }
    }
    if (eh.io != null) eh.t_hash += stamp(eh) - t0;
}

fn engramAheadSubmit(e: *const Engine, eh: *prompt.EngramHost, ah: *Ahead, j: usize) !void {
    const aio = eh.aio orelse return;
    const li = e.c.engram_layers.slice()[j];
    const tbl = eh.tables.layers.get(li) orelse return error.MissingEngramTable;
    const k = eh.hi - eh.lo;
    const f0 = aheadRow(j) * k;
    const t0 = stamp(eh);
    ah.ids[j] = try aio.start(tbl, eh.flat[f0..][0 .. ah.R * k], eh.w[f0 * tbl.row_w ..][0 .. ah.R * k * tbl.row_w], eh.s[f0 * tbl.row_s ..][0 .. ah.R * k * tbl.row_s]);
    ah.submitted[j] = true;
    if (eh.io != null) eh.t_hash += stamp(eh) - t0;
}

/// Layer li's Engram rows of the round's rows (Engram.hashes of each row's stream's ids through the row, this rank's
/// columns, the tables' FP8 rows decoded to bf16 as Engram._decode does) into rd.e_in: their reads landed (or made
/// now), decoded, uploaded.
fn engramLand(e: *const Engine, rd: *Round, eh: *prompt.EngramHost, ah: *const Ahead, li: usize) !void {
    const c = e.c;
    const j = std.mem.indexOfScalar(u16, c.engram_layers.slice(), @intCast(li)) orelse return error.NotAnEngramLayer;
    const tbl = eh.tables.layers.get(@intCast(li)) orelse return error.MissingEngramTable;
    const k = eh.hi - eh.lo;
    const f0 = aheadRow(j) * k;
    const m = ah.R * k;
    const t1 = stamp(eh);
    if (ah.aio) {
        try eh.aio.?.wait(ah.ids[j]);
    } else try eh.pool.gather(tbl, eh.flat[f0..][0..m], eh.w[f0 * tbl.row_w ..][0 .. m * tbl.row_w], eh.s[f0 * tbl.row_s ..][0 .. m * tbl.row_s]);
    const t2 = stamp(eh);
    const w0 = f0 * tbl.row_w;
    const s0 = f0 * tbl.row_s;
    const dst_rows = eh.pinned_rows orelse eh.rows;
    try eh.pool.decodeBuf(eh.w[w0..][0 .. m * tbl.row_w], eh.s[s0..][0 .. m * tbl.row_s], dst_rows[w0..][0 .. m * tbl.row_w], m, tbl.row_w, tbl.row_s);
    const t3 = stamp(eh);
    try prompt.upload(e, rd.e_in[j], dst_rows[w0..].ptr, m * tbl.row_w * 2);
    if (eh.io != null) {
        eh.t_read += t2 - t1;
        eh.t_decode += t3 - t2;
        eh.t_upload += stamp(eh) - t3;
        eh.calls += 1;
    }
}

/// Zero-IO RAM-mapped Engram prep: hashes all windows once, decodes directly from mmap into pinned host memory
/// (parallelized across eh.pool when m >= 64, zero syscalls), and queues non-blocking async H2D into rd.e_in[0..elayers.len].
fn engramPrepAllMapped(e: *const Engine, rd: *Round, eh: *prompt.EngramHost, seq: []const i32, rows: Rows) !void {
    const c = e.c;
    const R = rows.ids.len;
    const cols = eh.hasher.cols();
    const k = eh.hi - eh.lo;
    const one = [_]Window{.{ .row = 0, .n = R, .seq = seq }};
    const windows = rows.windows orelse &one;
    const elayers = c.engram_layers.slice();
    if (elayers.len > 2 or eh.flat.len < 2 * max_rows * k) return error.EngramShape;
    const t0 = stamp(eh);
    for (windows) |w| {
        const start: usize = @intCast(rows.pos[w.row]);
        if (w.row + w.n > R or w.seq.len < start + w.n) return error.ShortSequence;
        const per = eh.hasher.layers * cols;
        eh.hasher.hashes(w.seq, start, w.n, eh.hashes[w.row * per .. (w.row + w.n) * per]);
    }
    const t1 = stamp(eh);
    const dst_rows = eh.pinned_rows orelse eh.rows;
    const m = R * k;
    // Flatten every layer first, then decode both layers in ONE pool wakeup (decodeMmapPair).
    var tbls: [2]engram_io.Table = undefined;
    var f0s: [2]usize = undefined;
    var w0s: [2]usize = undefined;
    for (elayers, 0..) |li, j| {
        const tbl = eh.tables.layers.get(li) orelse return error.MissingEngramTable;
        tbls[j] = tbl;
        const f0 = aheadRow(j) * k;
        f0s[j] = f0;
        w0s[j] = f0 * tbl.row_w;
        for (0..R) |r| {
            const hbase = (r * eh.hasher.layers + j) * cols + eh.lo;
            for (0..k) |q| eh.flat[f0 + r * k + q] = eh.hashes[hbase + q];
        }
    }
    if (elayers.len == 2) {
        try eh.pool.decodeMmapPair(tbls[0], eh.flat[f0s[0]..][0..m], dst_rows[w0s[0]..][0 .. m * tbls[0].row_w], tbls[1], eh.flat[f0s[1]..][0..m], dst_rows[w0s[1]..][0 .. m * tbls[1].row_w]);
    } else if (elayers.len == 1) {
        try eh.pool.decodeMmap(tbls[0], eh.flat[f0s[0]..][0..m], dst_rows[w0s[0]..][0 .. m * tbls[0].row_w]);
    }
    const t2 = stamp(eh);
    for (elayers, 0..) |_, j| {
        const tu = stamp(eh);
        try prompt.upload(e, rd.e_in[j], dst_rows[w0s[j]..].ptr, m * tbls[j].row_w * 2);
        if (eh.io != null) {
            if (j == 0) {
                eh.t_hash += t1 - t0;
                eh.t_decode += t2 - t1;
            }
            eh.t_upload += stamp(eh) - tu;
            eh.calls += 1;
        }
    }
}

/// The host clock (ns) when the Engram host keeps time (0 when it does not).
fn stamp(eh: *const prompt.EngramHost) u64 {
    const io = eh.io orelse return 0;
    return @intCast(std.Io.Timestamp.now(io, .awake).nanoseconds);
}

test "native-attn kk cap and HC W1 fuse=2 env parsing" {
    try std.testing.expectEqual(@as(usize, 512), parseNativeAttnMaxKkFor(null, true));
    try std.testing.expectEqual(@as(usize, 128), parseNativeAttnMaxKkFor(null, false));
    try std.testing.expectEqual(@as(usize, 512), parseNativeAttnMaxKk(null));
    try std.testing.expectEqual(@as(usize, 512), parseNativeAttnMaxKk("512"));
    try std.testing.expectEqual(@as(usize, 128), parseNativeAttnMaxKk("128"));
    try std.testing.expectEqual(@as(usize, 0), parseNativeAttnMaxKk("0"));
    try std.testing.expectEqual(@as(usize, 512), parseNativeAttnMaxKk("nope"));
    try std.testing.expectEqual(@as(usize, 128), parseNativeAttnMaxKkFor("nope", false));
    try std.testing.expectEqual(@as(usize, 512), parseNativeAttnMaxKk(""));
    try std.testing.expectEqual(@as(usize, 512), parseNativeAttnMaxKk("-1"));
    // TF_DS_NATIVE_ATTN_MAX_KK A/B without recompiling: the override wins on both head splits (defaults
    // above stay 512 / 128 until a live 2x GB300 run moves them)
    try std.testing.expectEqual(@as(usize, 256), parseNativeAttnMaxKkFor("256", true));
    try std.testing.expectEqual(@as(usize, 256), parseNativeAttnMaxKkFor("256", false));
    try std.testing.expectEqual(@as(usize, 512), parseNativeAttnMaxKkFor("512", false));
    try std.testing.expect(parseHcW1FuseCollapse("2"));
    try std.testing.expect(!parseHcW1FuseCollapse(null));
    try std.testing.expect(!parseHcW1FuseCollapse("1"));
    try std.testing.expect(!parseHcW1FuseCollapse("0"));
    try std.testing.expect(!parseHcW1FuseCollapse(""));
}

test "context buckets as graph.py makes them" {
    try std.testing.expectEqual(@as(usize, 1024), bucketFor(1, 1 << 20));
    try std.testing.expectEqual(@as(usize, 4096), bucketFor(2230, 1 << 20));
    try std.testing.expectEqual(@as(usize, 4096), bucketFor(4096, 1 << 20));
    try std.testing.expectEqual(@as(usize, 8192), bucketFor(4097, 1 << 20));
    try std.testing.expectEqual(@as(usize, 4096), bucketFor(5000, 4096));
}

/// error.NotPortedYet with its site on stderr (a request that reaches a path the port lacks names it in the log).
fn notPorted(src: std.builtin.SourceLocation) error{NotPortedYet} {
    std.debug.print("{{\"not_ported\": \"{s}:{d}\"}}\n", .{ src.file, src.line });
    return error.NotPortedYet;
}
