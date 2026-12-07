//! The torch operations of the served forward that only move or widen bytes, on TensorFold's own torch-op kernels
//! (zig/kernels/cuda/torch_ops: pointwise.cu, movement.cu; ours in dsv41_ops.cu) with their development launchers'
//! geometry: `.float()` of bf16 and fp16 (exact), `.to(bf16)` of fp32 (round to nearest even), `.contiguous()` and row
//! copies, row gathers and scatters by index (`t[idx]`, `t[idx] = rows`), and the integer selections of the indexer
//! (torch's top-k of int64 keys, kernels.topk_indices). Their bytes are the same as torch's by construction; the layer
//! gate checks them.
const std = @import("std");
const cuda = @import("cuda");

/// launch_shape.h's tf_launch_blocks: a block a `threads` elements, at most 65535.
fn blocks(count: usize, threads: usize) u32 {
    return @intCast(@min((count + threads - 1) / threads, 65535));
}

/// The paced prefetch's settings (TF_EXL3_L2_DELAY_NS, TF_EXL3_L2_RATE_GBPS at Model.open; 0 GB/s: every chunk at once).
pub var l2_delay_ns: c_longlong = 3000;
pub var l2_rate_gbps: f64 = 230;

/// TF_DS_HC_W1_FUSE (resolved at Ops.load; default on): at world == 1 a mix posts through tri_hc.hcPre2's posted
/// path (the served _hc_post_only + deferred finish here, _hc_mix_part + _hc_sinkhorn on the sink stream, as TP=2
/// runs it) instead of hcPostW1 + a plain hcPre2. TF_DS_HC_W1_FUSE=0 restores the V12 two-step path bit for bit.
pub var hc_w1_fuse: bool = true;
/// TF_DS_COMP2_FUSE (resolved at Ops.load; default on): the ratio-2 compressor's scatter/gather/compress chain as
/// scatterRows2 + gatherCompress2 (2 launches, no gathered intermediates) instead of 2 scatters + a memset + 2
/// gathers + exact.compress2. TF_DS_COMP2_FUSE=0 restores the V12 chain bit for bit.
pub var comp2_fuse: bool = true;
/// TF_DS_CONF_FUSE (resolved at Ops.load; default on): the DSpark confidence head as dsparkConf (one launch)
/// instead of N gathers + N+1 widenings + 2 copies + the cuBLAS xv. TF_DS_CONF_FUSE=0 restores that chain.
pub var conf_fuse: bool = true;
/// TF_DS_QKV_FUSE (resolved at Ops.load; default on): the FP8 path's q RMSNorm + kv norm-rope as qKvNormRope
/// (one PDL launch a layer) instead of the two launches. TF_DS_QKV_FUSE=0 restores them.
pub var qkv_fuse: bool = true;
/// TF_DS_ABSORB_FUSE (resolved at Ops.load; default on): DSpark absorb's per-stage kv norm-ropes as
/// kvNormRopeMulti (one PDL launch) instead of a launch a stage. TF_DS_ABSORB_FUSE=0 restores the loop.
pub var absorb_fuse: bool = true;
/// TF_DS_NATIVE_HC (resolved at Ops.load; opt-in =1, default off): the hc_dots main-stream pair (_hc_post_only, then the
/// deferred _hc_finish_s collapse) as hcPostCollapseNorm (one native PDL launch), and a standalone post as
/// hcPostNative, at world > 1. Default off because single-block-per-row loses SM occupancy vs 8-block _hc_post_only at low R.
pub var native_hc: bool = false;

/// A fuse switch's value: unset or anything but a leading "0" is on (the switches above read the same way).
fn fuseFlag(text: ?[]const u8) bool {
    const t = text orelse return true;
    return t.len == 0 or t[0] != '0';
}

fn fuseEnv() void {
    if (std.c.getenv("TF_DS_HC_W1_FUSE")) |v| hc_w1_fuse = v[0] != '0';
    if (std.c.getenv("TF_DS_COMP2_FUSE")) |v| comp2_fuse = v[0] != '0';
    if (std.c.getenv("TF_DS_CONF_FUSE")) |v| conf_fuse = fuseFlag(std.mem.span(v));
    if (std.c.getenv("TF_DS_QKV_FUSE")) |v| qkv_fuse = fuseFlag(std.mem.span(v));
    if (std.c.getenv("TF_DS_ABSORB_FUSE")) |v| absorb_fuse = fuseFlag(std.mem.span(v));
    if (std.c.getenv("TF_DS_NATIVE_HC")) |v| native_hc = fuseFlag(std.mem.span(v));
}

/// tf_ds_l2_prefetch_kernel's argument: up to 16 device ranges (their first byte and length).
pub const Prefetch = extern struct { ptr: [16]u64 = @splat(0), bytes: [16]u64 = @splat(0), n: c_int = 0 };

pub const Ops = struct {
    pointwise: cuda.Module,
    movement: cuda.Module,
    family: cuda.Module,
    to_f32: cuda.Function,
    f16_to_f32: cuda.Function,
    add2_bf16: cuda.Function,
    topk_i64: cuda.Function,
    topk_indices: cuda.Function,
    scatter: cuda.Function,
    cand_fast: cuda.Function,
    iota_vis: cuda.Function,
    l2_prefetch: cuda.Function,
    block_max: cuda.Function,
    pool_pick: cuda.Function,
    apply_pool: cuda.Function,
    to_bf16: cuda.Function,
    strided: cuda.Function,
    gather: cuda.Function,
    copy16: cuda.Function,
    argmax_rows: cuda.Function,
    argmax_val_idx: cuda.Function,
    argmax_reduce2: cuda.Function,
    gpu_clock: cuda.Function,
    rest_group: cuda.Function,
    remap_picks: cuda.Function,
    assemble_rest: cuda.Function,
    keys_rebase: cuda.Function,
    hc_post_w1: cuda.Function,
    scatter2: cuda.Function,
    gather_compress2: cuda.Function,
    hc_post_collapse_norm_w1: cuda.Function,
    f32_to_bf16_vec8: cuda.Function,
    bf16_to_f32_vec8: cuda.Function,
    dspark_conf: cuda.Function,
    q_kv_norm_rope: cuda.Function,
    kv_norm_rope_multi: cuda.Function,
    hc_post_native: cuda.Function,
    hc_post_collapse_norm: cuda.Function,

    /// The three images (cuda.kernels.torch_pointwise, torch_movement and dsv41_ops, or the fatbins' bytes).
    pub fn load(d: *const cuda.Driver, pointwise: []const u8, movement: []const u8, family: []const u8) !Ops {
        fuseEnv();
        var pw = try cuda.Module.load(d, pointwise);
        errdefer pw.unload();
        var mv = try cuda.Module.load(d, movement);
        errdefer mv.unload();
        var fm = try cuda.Module.load(d, family);
        errdefer fm.unload();
        return .{
            .pointwise = pw,
            .movement = mv,
            .family = fm,
            .to_f32 = try pw.function("tf_bf16_to_f32_kernel"),
            .f16_to_f32 = try fm.function("tf_ds_f16_to_f32_kernel"),
            .add2_bf16 = try fm.function("tf_ds_add2_bf16_kernel"),
            .topk_i64 = try fm.function("tf_ds_topk_i64_kernel"),
            .topk_indices = try fm.function("tf_ds_topk_indices_kernel"),
            .scatter = try fm.function("tf_ds_scatter_rows_kernel"),
            .cand_fast = try fm.function("tf_ds_cand_fast_kernel"),
            .iota_vis = try fm.function("tf_ds_iota_vis_kernel"),
            .l2_prefetch = try fm.function("tf_ds_l2_prefetch_kernel"),
            .block_max = try fm.function("tf_ds_block_max_kernel"),
            .pool_pick = try fm.function("tf_ds_pool_pick_kernel"),
            .apply_pool = try fm.function("tf_ds_apply_pool_kernel"),
            .to_bf16 = try pw.function("tf_f32_to_bf16_kernel"),
            .strided = try mv.function("tf_strided_copy_kernel"),
            .gather = try mv.function("tf_gather_rows_kernel"),
            .copy16 = try fm.function("tf_ds_copy_rows16_kernel"),
            .argmax_rows = try fm.function("tf_ds_argmax_rows_kernel"),
            .argmax_val_idx = try fm.function("tf_ds_argmax_val_idx_kernel"),
            .argmax_reduce2 = try fm.function("tf_ds_argmax_reduce2_kernel"),
            .gpu_clock = try fm.function("tf_ds_clock_kernel"),
            .rest_group = try fm.function("tf_ds_rest_group_kernel"),
            .remap_picks = try fm.function("tf_ds_remap_picks_kernel"),
            .assemble_rest = try fm.function("tf_ds_assemble_rest_kernel"),
            .keys_rebase = try fm.function("tf_ds_keys_rebase_kernel"),
            .hc_post_w1 = try fm.function("tf_dsv41_hc_post_w1"),
            .scatter2 = try fm.function("tf_dsv41_scatter_rows2"),
            .gather_compress2 = try fm.function("tf_dsv41_gather_compress2"),
            .hc_post_collapse_norm_w1 = try fm.function("tf_dsv41_hc_post_collapse_norm_w1"),
            .f32_to_bf16_vec8 = try fm.function("tf_ds_f32_to_bf16_vec8"),
            .bf16_to_f32_vec8 = try fm.function("tf_ds_bf16_to_f32_vec8"),
            .dspark_conf = try fm.function("tf_dsv41_dspark_conf"),
            .q_kv_norm_rope = try fm.function("tf_dsv41_q_kv_norm_rope"),
            .kv_norm_rope_multi = try fm.function("tf_dsv41_kv_norm_rope_multi"),
            .hc_post_native = try fm.function("tf_dsv41_hc_post"),
            .hc_post_collapse_norm = try fm.function("tf_dsv41_hc_post_collapse_norm"),
        };
    }

    pub fn unload(o: *Ops) void {
        o.pointwise.unload();
        o.movement.unload();
        o.family.unload();
        o.* = undefined;
    }

    fn go(f: cuda.Function, s: cuda.Stream, grid: usize, block: u32, args: *cuda.Args) !void {
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(grid) }, .block = .{ .x = block } }, s, args);
    }

    /// `.float()` of `count` bf16 values (exact).
    pub fn toF32(o: *const Ops, s: cuda.Stream, in: u64, out: u64, count: usize) !void {
        if (count == 0) return;
        var a: cuda.Args = .{};
        a.add(in);
        a.add(out);
        a.add(@as(u64, count));
        try go(o.to_f32, s, blocks(count, 256), 256, &a);
    }

    /// `.float()` of `count` fp16 values (exact).
    pub fn f16ToF32(o: *const Ops, s: cuda.Stream, in: u64, out: u64, count: usize) !void {
        if (count == 0) return;
        var a: cuda.Args = .{};
        a.add(in);
        a.add(out);
        a.add(@as(u64, count));
        try go(o.f16_to_f32, s, blocks(count, 256), 256, &a);
    }

    /// Comm.sum of two ranks' fp32 partials then `.to(bf16)`: out = bf16(g0 + g1), one fp32 add in rank order.
    pub fn add2Bf16(o: *const Ops, s: cuda.Stream, g0: u64, g1: u64, out: u64, count: usize) !void {
        if (count == 0) return;
        var a: cuda.Args = .{};
        a.add(g0);
        a.add(g1);
        a.add(out);
        a.add(@as(u64, count));
        try go(o.add2_bf16, s, blocks(count, 256), 256, &a);
    }

    /// keys.topk(k, sorted=False).values of unique int64 keys [rows, n] (row stride ks) into top [rows, k], the set in no
    /// particular order (_topk_finish sorts the indices).
    pub fn topkI64(o: *const Ops, s: cuda.Stream, keys: u64, ks: usize, rows: usize, n: usize, k: usize, top: u64) !void {
        if (rows == 0) return;
        if (k > n) return error.BadTopK;
        var a: cuda.Args = .{};
        a.add(keys);
        a.add(@as(c_longlong, @intCast(ks)));
        a.add(@as(c_int, @intCast(n)));
        a.add(@as(c_int, @intCast(k)));
        a.add(top);
        try cuda.launch.launch(o.topk_i64, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, s, &a);
    }

    /// kernels.topk_indices(score, k) with torch.where(top < vis, top, -1): each row's k highest fp32 scores' columns
    /// ascending (ties to the lower column), a column at or past vis[r] as -1. score [rows, n] (row stride ss), vis
    /// [rows] int64, out [rows, k] int64.
    pub fn topkIndices(o: *const Ops, s: cuda.Stream, score: u64, ss: usize, rows: usize, n: usize, k: usize, vis: u64, out: u64) !void {
        if (rows == 0) return;
        if (k > n or k > 2048) return error.BadTopK;
        var a: cuda.Args = .{};
        a.add(score);
        a.add(@as(c_longlong, @intCast(ss)));
        a.add(@as(c_int, @intCast(n)));
        a.add(@as(c_int, @intCast(k)));
        a.add(vis);
        a.add(out);
        try cuda.launch.launch(o.topk_indices, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, s, &a);
    }

    /// dst row idx[i] = src row i (`t[idx] = rows`, distinct int64 indices): `rows` rows of `bytes` bytes, src rows
    /// `src_ld` bytes apart, dst rows `dst_ld`.
    pub fn scatterRows(o: *const Ops, s: cuda.Stream, src: u64, src_ld: usize, idx: u64, dst: u64, dst_ld: usize, bytes: usize, rows: usize) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(src);
        a.add(@as(c_longlong, @intCast(src_ld)));
        a.add(idx);
        a.add(dst);
        a.add(@as(c_longlong, @intCast(dst_ld)));
        a.add(@as(c_longlong, @intCast(bytes)));
        a.add(@as(c_int, @intCast(rows)));
        try go(o.scatter, s, rows, 256, &a);
    }

    /// scatterRows of two row sets at the same indices in one launch: dst0 row idx[i] = src0 row i and dst1 row
    /// idx[i] = src1 row i (the ratio-2 compressor's kv and score stores). The same bytes as two scatterRows.
    pub fn scatterRows2(o: *const Ops, s: cuda.Stream, src0: u64, src1: u64, src_ld: usize, idx: u64, dst0: u64, dst1: u64, dst_ld: usize, bytes: usize, rows: usize) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(src0);
        a.add(src1);
        a.add(@as(c_longlong, @intCast(src_ld)));
        a.add(idx);
        a.add(dst0);
        a.add(dst1);
        a.add(@as(c_longlong, @intCast(dst_ld)));
        a.add(@as(c_longlong, @intCast(bytes)));
        a.add(@as(c_int, @intCast(rows)));
        try go(o.scatter2, s, rows, 256, &a);
    }

    /// rounds.py _candidates_fast's mask when the pool takes every block: out [rows, nb] u8 (row stride os) = the block
    /// of bsize scores (row stride ss) has a maximum above -inf, or is the row's newest, (vis - 1) // bsize.
    pub fn candFast(o: *const Ops, s: cuda.Stream, score: u64, ss: usize, nb: usize, bsize: usize, vis: u64, out: u64, os: usize, rows: usize) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(score);
        a.add(@as(c_longlong, @intCast(ss)));
        a.add(@as(c_int, @intCast(nb)));
        a.add(@as(c_int, @intCast(bsize)));
        a.add(vis);
        a.add(out);
        a.add(@as(c_longlong, @intCast(os)));
        try cuda.launch.launch(o.cand_fast, .{ .grid = .{ .x = blocks(nb, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// Every 128-byte line of `pf`'s ranges touched into L2 (one block of 128 threads); writes nothing.
    pub fn l2Prefetch(o: *const Ops, s: cuda.Stream, pf: Prefetch) !void {
        if (pf.n == 0) return;
        // the served decode settings (exl3/prefetch.py): 3 us before the first wave, waves of 128 chunks of 8 KiB
        // at 230 GB/s (TF_EXL3_L2_DELAY_NS, TF_EXL3_L2_RATE_GBPS), one block
        const delay_ns: c_longlong = l2_delay_ns;
        const wave_ns: c_longlong = if (l2_rate_gbps > 0) @intFromFloat(128.0 * 8192.0 / l2_rate_gbps) else 0;
        var a: cuda.Args = .{};
        a.add(pf);
        a.add(delay_ns);
        a.add(wave_ns);
        try cuda.launch.launch(o.l2_prefetch, .{ .grid = .{ .x = 1 }, .block = .{ .x = 128 } }, s, &a);
    }

    /// The indexer's selection of every scanned key (its top-k takes all nb): out [rows, nb] int64 = j where j <
    /// vis[r], else -1 (vis [rows] int64), on the device.
    pub fn iotaVis(o: *const Ops, s: cuda.Stream, vis: u64, out: u64, nb: usize, rows: usize) !void {
        if (rows == 0 or nb == 0) return;
        var a: cuda.Args = .{};
        a.add(vis);
        a.add(out);
        a.add(@as(c_int, @intCast(nb)));
        try cuda.launch.launch(o.iota_vis, .{ .grid = .{ .x = blocks(nb, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// The candidate pool's block maxima (model.py _candidates, rounds.py _candidate_blocks): out [rows, nb] fp32 (row
    /// stride os, nb = ceil(width / bsize)) = each block's maximum of the scores [rows, width] (row stride ss; the last
    /// block padded with -inf, a NaN wins), the row's newest block (vis - 1) // bsize pinned to +inf.
    pub fn blockMax(o: *const Ops, s: cuda.Stream, score: u64, ss: usize, width: usize, bsize: usize, vis: u64, out: u64, os: usize, rows: usize) !void {
        if (rows == 0) return;
        const nb = (width + bsize - 1) / bsize;
        var a: cuda.Args = .{};
        a.add(score);
        a.add(@as(c_longlong, @intCast(ss)));
        a.add(@as(c_int, @intCast(width)));
        a.add(@as(c_int, @intCast(bsize)));
        a.add(vis);
        a.add(out);
        a.add(@as(c_longlong, @intCast(os)));
        a.add(@as(c_int, @intCast(nb)));
        try cuda.launch.launch(o.block_max, .{ .grid = .{ .x = blocks(nb, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// The pool from each row's top blocks idx [rows, k] int64 of the block maxima bmax [rows, nb] (row stride bs):
    /// _candidates' mask u8 [rows, nb] (row stride ms; zeros but the picked blocks above -inf) and/or
    /// _candidate_blocks' list int32 [rows, k] (the block, or -1 when its maximum is not above -inf); 0 leaves one out.
    pub fn poolPick(o: *const Ops, s: cuda.Stream, bmax: u64, bs: usize, nb: usize, idx: u64, k: usize, mask: u64, ms: usize, cblk: u64, rows: usize) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(bmax);
        a.add(@as(c_longlong, @intCast(bs)));
        a.add(@as(c_int, @intCast(nb)));
        a.add(idx);
        a.add(@as(c_int, @intCast(k)));
        a.add(mask);
        a.add(@as(c_longlong, @intCast(ms)));
        a.add(cblk);
        try cuda.launch.launch(o.pool_pick, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, s, &a);
    }

    /// model.py apply_candidates, in place: -inf at every column of score [rows, width] (row stride ss) whose block of
    /// bsize the row's pool mask (u8, row stride ms) leaves out.
    pub fn applyPool(o: *const Ops, s: cuda.Stream, score: u64, ss: usize, width: usize, bsize: usize, mask: u64, ms: usize, rows: usize) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(score);
        a.add(@as(c_longlong, @intCast(ss)));
        a.add(@as(c_int, @intCast(width)));
        a.add(@as(c_int, @intCast(bsize)));
        a.add(mask);
        a.add(@as(c_longlong, @intCast(ms)));
        try cuda.launch.launch(o.apply_pool, .{ .grid = .{ .x = blocks(width, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// `.to(torch.bfloat16)` of `count` fp32 values (round to nearest even).
    pub fn toBf16(o: *const Ops, s: cuda.Stream, in: u64, out: u64, count: usize) !void {
        if (count == 0) return;
        var a: cuda.Args = .{};
        a.add(in);
        a.add(out);
        a.add(@as(u64, count));
        try go(o.to_bf16, s, blocks(count, 256), 256, &a);
    }

    /// `rows` rows of `bytes` bytes from src (rows `src_ld` bytes apart) to dst (rows `dst_ld` bytes apart).
    pub fn copyRows(o: *const Ops, s: cuda.Stream, src: u64, src_ld: usize, dst: u64, dst_ld: usize, bytes: usize, rows: usize) !void {
        if (rows == 0) return;
        if (src_ld < bytes or dst_ld < bytes) return error.Overlap;
        if ((src | dst | src_ld | dst_ld | bytes) % 16 == 0 and rows <= 65535) {
            // 16-byte words, a word a thread (the same bytes)
            var w: cuda.Args = .{};
            w.add(src);
            w.add(@as(u64, src_ld / 16));
            w.add(dst);
            w.add(@as(u64, dst_ld / 16));
            w.add(@as(u64, bytes / 16));
            return cuda.launch.launch(o.copy16, .{ .grid = .{ .x = blocks(bytes / 16, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &w);
        }
        var a: cuda.Args = .{};
        a.add(src);
        a.add(dst);
        // tf_strided_copy (outer, middle, inner, source_outer, source_middle, destination_outer, destination_middle):
        // a row a block
        for ([_]u64{ rows, 1, bytes, src_ld, bytes, dst_ld, bytes }) |v| a.add(v);
        try go(o.strided, s, rows, 256, &a);
    }

    /// Each row's greedy token (sampling.argmax's: the first largest, a NaN never larger, 0 when the first value is
    /// NaN): out [rows] u32 of logits [rows, n] fp32 (row stride ld floats).
    pub fn argmaxRows(o: *const Ops, s: cuda.Stream, logits: u64, ld: usize, n: usize, rows: usize, out: u64) !void {
        if (rows == 0 or n == 0) return;
        var a: cuda.Args = .{};
        a.add(logits);
        a.add(@as(u64, ld));
        a.add(@as(c_int, @intCast(n)));
        a.add(out);
        try go(o.argmax_rows, s, rows, 1024, &a);
    }

    /// Per-rank partial argmax of logits [rows, n] fp32 -> out [rows] uint4 {val_bits, idx, row0_nan, 0}.
    pub fn argmaxValIdx(o: *const Ops, s: cuda.Stream, logits: u64, ld: usize, n: usize, rows: usize, out: u64) !void {
        if (rows == 0 or n == 0) return;
        var a: cuda.Args = .{};
        a.add(logits);
        a.add(@as(u64, ld));
        a.add(@as(c_int, @intCast(n)));
        a.add(out);
        try go(o.argmax_val_idx, s, rows, 1024, &a);
    }

    /// Reduce 2 ranks' gathered partial argmax pairs [2, rows] uint4 -> out [rows] u32 (global vocab ids).
    pub fn argmaxReduce2(o: *const Ops, s: cuda.Stream, gathered: u64, rows: usize, hn: usize, out: u64) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(gathered);
        a.add(@as(c_int, @intCast(rows)));
        a.add(@as(u32, @intCast(hn)));
        a.add(out);
        try go(o.argmax_reduce2, s, blocks(rows, 256), 256, &a);
    }

    /// A parity split's rest grouping (experts2d _rest_group_kernel): the places of (uids, count, members [maxu, maxm])
    /// whose expert's rest this pair computes, in order, into (ruids, rcount, rmembers).
    pub fn restGroup(o: *const Ops, s: cuda.Stream, uids: u64, count: u64, members: u64, owner: u64, mine: u32, ruids: u64, rcount: u64, rmembers: u64, maxu: usize, maxm: usize) !void {
        if (maxu == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ uids, count, members, owner }) |v| a.add(v);
        a.add(@as(c_int, @intCast(mine)));
        for ([_]u64{ ruids, rcount, rmembers }) |v| a.add(v);
        a.add(@as(c_int, @intCast(maxu)));
        a.add(@as(c_int, @intCast(maxm)));
        try go(o.rest_group, s, @intCast(maxu), 32, &a);
    }

    /// rest_picks: out int32 [n] = remap[pick[i]].
    pub fn remapPicks(o: *const Ops, s: cuda.Stream, pick: u64, remap: u64, out: u64, n: usize) !void {
        if (n == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ pick, remap, out }) |v| a.add(v);
        a.add(@as(c_int, @intCast(n)));
        try go(o.remap_picks, s, blocks(n, 256), 256, &a);
    }

    /// assemble_rest: out fp16 [P, 2 ig + ir] from the pairs' packs (main rows [P, ig] then rest rows [P, ir] each),
    /// the rest of a slot from owner[pick].
    pub fn assembleRest(o: *const Ops, s: cuda.Stream, part0: u64, part1: u64, pick: u64, owner: u64, out: u64, p: usize, ig: usize, ir: usize) !void {
        if (p == 0) return;
        if (ig % 8 != 0 or ir % 8 != 0) return error.UnsupportedShape;
        var a: cuda.Args = .{};
        for ([_]u64{ part0, part1, pick, owner, out }) |v| a.add(v);
        for ([_]usize{ p, ig / 8, ir / 8 }) |v| a.add(@as(c_int, @intCast(v)));
        try go(o.assemble_rest, s, @intCast(p), 64, &a);
    }

    /// TF_DS_IDX_SPLIT (idx_split.zig), in place: a node's top keys [rows, k] int64 (row stride ld elements) of its
    /// columns [c0, c0 + n) as keys of the whole row: each key of a column of the node's less c0 (its inverted column
    /// the row's, its score word kept), a pad (a low word of no such column) as it was.
    pub fn keysRebase(o: *const Ops, s: cuda.Stream, keys: u64, ld: usize, k: usize, n: usize, c0: usize, rows: usize) !void {
        if (rows == 0 or k == 0) return;
        var a: cuda.Args = .{};
        a.add(keys);
        a.add(@as(c_longlong, @intCast(ld)));
        a.add(@as(c_int, @intCast(k)));
        a.add(@as(c_longlong, @intCast(n)));
        a.add(@as(c_longlong, @intCast(c0)));
        try cuda.launch.launch(o.keys_rebase, .{ .grid = .{ .x = blocks(k, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// The GPU clock (ns) into buf[i] when the stream reaches it (a profile).
    pub fn gpuClock(o: *const Ops, s: cuda.Stream, buf: u64, tag: u32, reset: bool, cap: u32) !void {
        var a: cuda.Args = .{};
        a.add(buf);
        a.add(tag);
        a.add(@as(u32, @intFromBool(reset)));
        a.add(cap);
        try go(o.gpu_clock, s, 1, 32, &a);
    }

    /// Single-rank (WORLD=1) mHC post: g [rows, d] fp32, h [rows, 4, d] bf16 -> out [rows, 4, d] bf16 (may alias h).
    pub fn hcPostW1(o: *const Ops, s: cuda.Stream, g: u64, h: u64, post: u64, comb: u64, out: u64, rows: usize, d: usize) !void {
        if (rows == 0 or d == 0) return;
        if (d % 4 != 0) return error.UnsupportedShape;
        var a: cuda.Args = .{};
        for ([_]u64{ g, h, post, comb, out }) |v| a.add(v);
        a.add(@as(c_int, @intCast(d)));
        try cuda.launch.launch(o.hc_post_w1, .{ .grid = .{ .x = blocks(d / 4, 128), .y = @intCast(rows) }, .block = .{ .x = 128 } }, s, &a);
    }

    /// hcPostW1 plus the next mix's collapse + RMSNorm in one pass: h_out [rows, 4, d] bf16 (hc_post_w1's bytes,
    /// may alias h) and out [rows, d] bf16 = RMSNorm(sum_s pre_in[s] * h_out[s], norm_w, eps). A/B probe for the
    /// finish's collapse bytes (tri_hc.hcPre2 still owns `part` and the Sinkhorn, and its finish recomputes out).
    pub fn hcPostCollapseNormW1(o: *const Ops, s: cuda.Stream, g: u64, h: u64, post: u64, comb: u64, pre_in: u64, norm_w: u64, h_out: u64, out: u64, eps: f32, rows: usize, d: usize) !void {
        if (rows == 0 or d == 0) return;
        if (d > 8192) return error.UnsupportedShape;
        var a: cuda.Args = .{};
        for ([_]u64{ g, h, post, comb, pre_in, norm_w, h_out, out }) |v| a.add(v);
        a.add(eps);
        a.add(@as(c_int, @intCast(d)));
        try cuda.launch.launch(o.hc_post_collapse_norm_w1, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// The native HC kernels' shapes (dsv41_ops.cu tf_dsv41_hc_post[_collapse_norm]): whole 4-wide packs a row
    /// (the collapse also stages its row in shared memory), 1 or 2 ranks of gathered partials. Anything else
    /// keeps the Triton launches.
    pub fn hcNativeOk(world: usize, d: usize) bool {
        return (world == 1 or world == 2) and d % 4 == 0 and d > 0 and d <= 8192;
    }

    /// mHC post for `world` ranks (TF_DS_NATIVE_HC): g [world, rows, d] fp32, h [rows, 4, d] bf16 -> out
    /// [rows, 4, d] bf16 (may alias h), hcPostW1's per-element math with the branch summed over ranks in rank
    /// order. One PDL launch; hcNativeOk gates the shapes and the vector loads' alignment, else UnsupportedShape.
    pub fn hcPostNative(o: *const Ops, s: cuda.Stream, g: u64, world: usize, h: u64, post: u64, comb: u64, out: u64, rows: usize, d: usize) !void {
        if (rows == 0 or d == 0) return;
        if (!hcNativeOk(world, d) or (g | h | out) % 16 != 0) return error.UnsupportedShape;
        var a: cuda.Args = .{};
        a.add(g);
        a.add(@as(c_longlong, @intCast(rows * d)));
        a.add(@as(c_int, @intCast(world)));
        for ([_]u64{ h, post, comb, out }) |v| a.add(v);
        a.add(@as(c_int, @intCast(d)));
        try cuda.launch.launch(o.hc_post_native, .{ .grid = .{ .x = blocks(d / 4, 128), .y = @intCast(rows) }, .block = .{ .x = 128 }, .pdl = true }, s, &a);
    }

    /// hcPostNative plus the next mix's collapse + RMSNorm in one PDL launch (TF_DS_NATIVE_HC): h_out
    /// [rows, 4, d] bf16 (the post's bytes, may alias h) and out [rows, d] bf16 =
    /// RMSNorm(sum_s pre_in[s] * h_out[s], norm_w, eps) -- the hc_dots pair _hc_post_only + the deferred
    /// _hc_finish_s as one pass over h (the finish's second read of h_out never reaches DRAM).
    pub fn hcPostCollapseNorm(o: *const Ops, s: cuda.Stream, g: u64, world: usize, h: u64, post: u64, comb: u64, pre_in: u64, norm_w: u64, h_out: u64, out: u64, eps: f32, rows: usize, d: usize) !void {
        if (rows == 0 or d == 0) return;
        if (!hcNativeOk(world, d) or (g | h | h_out | out) % 16 != 0 or norm_w % 8 != 0) return error.UnsupportedShape;
        var a: cuda.Args = .{};
        a.add(g);
        a.add(@as(c_longlong, @intCast(rows * d)));
        a.add(@as(c_int, @intCast(world)));
        for ([_]u64{ h, post, comb, pre_in, norm_w, h_out, out }) |v| a.add(v);
        a.add(eps);
        a.add(@as(c_int, @intCast(d)));
        try cuda.launch.launch(o.hc_post_collapse_norm, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 }, .pdl = true }, s, &a);
    }

    /// Vectorized 8-element f32 -> bf16 cast with Blackwell PDL overlap (count must be divisible by 8).
    pub fn f32ToBf16Vec8(o: *const Ops, s: cuda.Stream, in: u64, out: u64, count: usize) !void {
        if (count == 0) return;
        const count8 = count / 8;
        var a: cuda.Args = .{};
        a.add(in);
        a.add(out);
        a.add(@as(u64, count8));
        try cuda.launch.launch(o.f32_to_bf16_vec8, .{ .grid = .{ .x = blocks(count8, 256) }, .block = .{ .x = 256 }, .pdl = true }, s, &a);
    }

    /// Vectorized 8-element bf16 -> f32 lossless widen with Blackwell PDL overlap (count must be divisible by 8).
    pub fn bf16ToF32Vec8(o: *const Ops, s: cuda.Stream, in: u64, out: u64, count: usize) !void {
        if (count == 0) return;
        const count8 = count / 8;
        var a: cuda.Args = .{};
        a.add(in);
        a.add(out);
        a.add(@as(u64, count8));
        try cuda.launch.launch(o.bf16_to_f32_vec8, .{ .grid = .{ .x = blocks(count8, 256) }, .block = .{ .x = 256 }, .pdl = true }, s, &a);
    }

    /// dst row i = src row idx[i] (int64 indices, rows of `bytes` bytes); an index outside [0, src_rows) sets the
    /// caller's zeroed uint32 flag `invalid` and leaves that row as it was.
    pub fn gatherRows(o: *const Ops, s: cuda.Stream, src: u64, src_rows: usize, idx: u64, dst: u64, bytes: usize, rows: usize, invalid: u64) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(idx);
        a.add(@as(u64, rows));
        a.add(@as(u64, src_rows));
        a.add(@as(u64, bytes));
        a.add(invalid);
        try go(o.gather, s, rows, 256, &a);
    }

    /// The ratio-2 compressor's two gathers and exact.compress2 in one launch: out bf16 [g, c] from raw_kv and
    /// raw_score (fp32 [src_rows, c]) at the pair indices gi [2 * g] int64, at compress2's rounding points. An
    /// index outside [0, src_rows) sets the uint32 flag `invalid` (0: no flag) and reads that pair row from the
    /// fall-backs kv_fb / score_fb ([g, 2, c]) — what gatherRows (leaving the stale row) + compress2 compute.
    pub fn gatherCompress2(o: *const Ops, s: cuda.Stream, raw_kv: u64, raw_score: u64, src_rows: usize, gi: u64, kv_fb: u64, score_fb: u64, out: u64, invalid: u64, g: usize, c: usize) !void {
        if (g == 0 or c == 0) return;
        var a: cuda.Args = .{};
        a.add(raw_kv);
        a.add(raw_score);
        a.add(@as(c_longlong, @intCast(src_rows)));
        a.add(gi);
        a.add(kv_fb);
        a.add(score_fb);
        a.add(out);
        a.add(invalid);
        a.add(@as(c_int, @intCast(g)));
        a.add(@as(c_int, @intCast(c)));
        try cuda.launch.launch(o.gather_compress2, .{ .grid = .{ .x = @min(4096, blocks(g * c, 256)) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// The fused kv norm-rope body's shapes (dsv41_ops.cu tf_dsv41_kv_norm_rope_body): a 512-thread block a row,
    /// interleaved RoPE pairs inside warps. The served head_dim 512 / rope_dim 64 qualify; anything else keeps
    /// the unfused launches.
    pub fn kvFusedOk(dk: usize, rd: usize) bool {
        return dk > 0 and dk <= 512 and dk % 2 == 0 and rd > 0 and rd <= dk and rd % 2 == 0 and (dk - rd) % 32 == 0;
    }

    /// qKvNormRope's shapes: kvFusedOk for the KV half, any positive width for the strided q half.
    pub fn qKvFusedOk(dq: usize, dk: usize, rd: usize) bool {
        return dq > 0 and kvFusedOk(dk, rd);
    }

    /// The DSpark confidence head in one launch (TF_DS_CONF_FUSE): conf fp32 [streams * steps] =
    /// [xc rows, markov_embed rows of out_idx] widened from bf16, dotted with confw fp32 [d + rank], a row
    /// (stream * steps + s) taking xc row stream * block_rows + s and token out_idx[stream * ts + s] (int64
    /// [streams, ts]). embs bf16 [streams * steps, rank] and the uint32 `invalid` end with the unfused chain's
    /// bytes (the caller zeroes `invalid` first, as it does for gatherRows). Graph-safe: pointers and scalars
    /// by value, the token read on the device.
    pub fn dsparkConf(o: *const Ops, s: cuda.Stream, xc: u64, markov_embed: u64, out_idx: u64, confw: u64, conf: u64, embs: u64, invalid: u64, streams: usize, steps: usize, block_rows: usize, ts: usize, d: usize, rank: usize, vocab: usize) !void {
        const rows = streams * steps;
        if (rows == 0) return;
        if (steps == 0 or ts < steps or block_rows < steps or d == 0 or rank == 0 or vocab == 0) return error.UnsupportedShape;
        var a: cuda.Args = .{};
        for ([_]u64{ xc, markov_embed, out_idx, confw, conf, embs, invalid }) |v| a.add(v);
        for ([_]usize{ steps, block_rows, ts, d, rank }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(@as(c_longlong, @intCast(vocab)));
        try cuda.launch.launch(o.dspark_conf, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// One layer's q RMSNorm and window-KV norm-rope in one PDL launch (TF_DS_QKV_FUSE, the FP8 path):
    /// outq [rows, dq] bf16 (row strides xs / os in elements) = RMSNorm(xq, wq, eps) beside the KV rows
    /// normed, roped on their last rd dims, FP8 quant-dequanted when `quant`, into kout [rows, dk] and
    /// ring row slots[r] -- tri_basic.rmsnorm + fp8_linear.kvNormRope's pair (their ring_rows goes unused
    /// there too, so it is not taken). qKvFusedOk gates the shapes; anything else is UnsupportedShape.
    pub fn qKvNormRope(o: *const Ops, s: cuda.Stream, xq: u64, xs: usize, wq: u64, outq: u64, os: usize, y: u64, wk: u64, cos: u64, sin: u64, pos: u64, kout: u64, ring: u64, slots: u64, eps: f32, quant: bool, rows: usize, dq: usize, dk: usize, rd: usize) !void {
        if (rows == 0) return;
        if (!qKvFusedOk(dq, dk, rd)) return error.UnsupportedShape;
        var a: cuda.Args = .{};
        a.add(xq);
        a.add(@as(c_longlong, @intCast(xs)));
        a.add(wq);
        a.add(outq);
        a.add(@as(c_longlong, @intCast(os)));
        for ([_]u64{ y, wk, cos, sin, pos, kout, ring, slots }) |v| a.add(v);
        a.add(eps);
        for ([_]usize{ dq, dk, rd }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(@as(c_int, @intFromBool(quant)));
        try cuda.launch.launch(o.q_kv_norm_rope, .{ .grid = .{ .x = @intCast(rows), .y = 2 }, .block = .{ .x = 512 }, .pdl = true }, s, &a);
    }

    /// One DSpark stage's half of kvNormRopeMulti: its wkv rows, norm weight and ring plane.
    pub const KvStage = extern struct { y: u64 = 0, w: u64 = 0, ring: u64 = 0 };

    /// tf_dsv41_kv_norm_rope_multi's argument, by value (dsv41_ops.cu TfDsv41KvMulti; the static_assert there
    /// and the test below pin this layout): up to 4 stages over shared positions, slots and `out`, which only
    /// stage `out_stage` writes.
    pub const KvNormRopeMulti = extern struct {
        stages: [4]KvStage = @splat(.{}),
        cos: u64 = 0,
        sin: u64 = 0,
        pos: u64 = 0,
        slot_of: u64 = 0,
        out: u64 = 0,
        eps: f32 = 0,
        d: c_int = 0,
        rd: c_int = 0,
        quant: c_int = 0,
        out_stage: c_int = 0,
    };

    /// Every stage's kv norm-rope in one PDL launch (TF_DS_ABSORB_FUSE): grid (rows, stages), each stage's
    /// rows normed, roped and (when a.quant) FP8 quant-dequanted into its ring at a.slot_of, `a.out` written
    /// by a.out_stage alone. kvFusedOk gates the shapes; anything else is UnsupportedShape.
    pub fn kvNormRopeMulti(o: *const Ops, s: cuda.Stream, a: KvNormRopeMulti, rows: usize, stages: usize) !void {
        if (rows == 0 or stages == 0) return;
        if (stages > 4 or a.d <= 0 or a.rd <= 0 or a.out_stage < 0 or a.out_stage >= @as(c_int, @intCast(stages)) or !kvFusedOk(@intCast(a.d), @intCast(a.rd))) return error.UnsupportedShape;
        var args: cuda.Args = .{};
        args.add(a);
        try cuda.launch.launch(o.kv_norm_rope_multi, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(stages) }, .block = .{ .x = 512 }, .pdl = true }, s, &args);
    }
};

test "launch geometry of the development launchers" {
    try std.testing.expectEqual(@as(u32, 1), blocks(1, 256));
    try std.testing.expectEqual(@as(u32, 2), blocks(257, 256));
    try std.testing.expectEqual(@as(u32, 65535), blocks(1 << 40, 256));
}

test "fuse switches, fused norm shapes and the multi-stage argument layout" {
    try std.testing.expect(fuseFlag(null));
    try std.testing.expect(fuseFlag(""));
    try std.testing.expect(fuseFlag("1"));
    try std.testing.expect(!fuseFlag("0"));
    try std.testing.expect(!fuseFlag("00"));
    // the served head_dim / rope_dim and q_lora take the fused launches; off-shapes keep the unfused ones
    try std.testing.expect(Ops.kvFusedOk(512, 64));
    try std.testing.expect(Ops.qKvFusedOk(1280, 512, 64));
    try std.testing.expect(!Ops.kvFusedOk(1024, 64));
    try std.testing.expect(!Ops.kvFusedOk(512, 0));
    try std.testing.expect(!Ops.kvFusedOk(512, 80)); // (512 - 80) % 32 != 0: RoPE pairs would straddle warps
    try std.testing.expect(!Ops.kvFusedOk(511, 64));
    try std.testing.expect(!Ops.qKvFusedOk(0, 512, 64));
    // the native HC kernels take the served hidden width at TP=1/2; off-shapes keep the Triton launches
    try std.testing.expect(Ops.hcNativeOk(1, 5120));
    try std.testing.expect(Ops.hcNativeOk(2, 5120));
    try std.testing.expect(Ops.hcNativeOk(2, 8192));
    try std.testing.expect(!Ops.hcNativeOk(4, 5120));
    try std.testing.expect(!Ops.hcNativeOk(0, 5120));
    try std.testing.expect(!Ops.hcNativeOk(2, 5122)); // not a whole number of 4-wide packs
    try std.testing.expect(!Ops.hcNativeOk(2, 8196)); // past the collapse kernel's shared row
    try std.testing.expect(!Ops.hcNativeOk(2, 0));
    // dsv41_ops.cu TfDsv41KvMulti, pinned there by static_assert
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(Ops.KvStage));
    try std.testing.expectEqual(@as(usize, 160), @sizeOf(Ops.KvNormRopeMulti));
    try std.testing.expectEqual(@as(usize, 96), @offsetOf(Ops.KvNormRopeMulti, "cos"));
    try std.testing.expectEqual(@as(usize, 136), @offsetOf(Ops.KvNormRopeMulti, "eps"));
    try std.testing.expectEqual(@as(usize, 152), @offsetOf(Ops.KvNormRopeMulti, "out_stage"));
}
