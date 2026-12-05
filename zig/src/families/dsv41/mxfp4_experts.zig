//! Official DeepSeek-V4.1 MXFP4 routed experts + FP8 shared expert (dsv41_mxfp4_experts.cu).
//! Deterministic, CUDA-graph capturable, zero weight repacking.
const std = @import("std");
const cuda = @import("cuda");
const weights = @import("weights.zig");
const cublas = @import("cublas.zig");
const fp8_linear = @import("fp8_linear.zig");
const exl3_linear = @import("exl3_linear.zig");

pub const bn = 64; // output columns per CTA (4 warps x 16 cols -> zero register spills on gate+up and down)

pub const Kernels = struct {
    module: cuda.Module,
    group_decode: cuda.Function,
    group_count: cuda.Function,
    group_prefix: cuda.Function,
    group_place: cuda.Function,
    gu_r1: cuda.Function,
    gu_r2: cuda.Function,
    dn_r1: cuda.Function,
    dn_r2: cuda.Function,
    sh_gu_r1: cuda.Function,
    sh_gu_r2: cuda.Function,
    combine: cuda.Function,
    swiglu_bf16: cuda.Function,

    pub fn load(d: *const cuda.Driver, fatbin: []const u8) !Kernels {
        var mod = try cuda.Module.load(d, fatbin);
        errdefer mod.unload();
        return .{
            .module = mod,
            .group_decode = try mod.function("tf_dsv41_mxfp4_group_decode"),
            .group_count = try mod.function("tf_dsv41_mxfp4_group_count"),
            .group_prefix = try mod.function("tf_dsv41_mxfp4_group_prefix"),
            .group_place = try mod.function("tf_dsv41_mxfp4_group_place"),
            .gu_r1 = try mod.function("tf_dsv41_mxfp4_gu_r1"),
            .gu_r2 = try mod.function("tf_dsv41_mxfp4_gu_r2"),
            .dn_r1 = try mod.function("tf_dsv41_mxfp4_dn_r1"),
            .dn_r2 = try mod.function("tf_dsv41_mxfp4_dn_r2"),
            .sh_gu_r1 = try mod.function("tf_dsv41_shared_fp8_gu_r1"),
            .sh_gu_r2 = try mod.function("tf_dsv41_shared_fp8_gu_r2"),
            .combine = try mod.function("tf_dsv41_mxfp4_combine"),
            .swiglu_bf16 = try mod.function("tf_dsv41_swiglu_bf16"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.module.unload();
        k.* = undefined;
    }
};

pub const Scratch = struct {
    max_rows: usize = 0,
    max_e: usize = 0,
    active_ids: u64 = 0,
    active_count: u64 = 0,
    member_off: u64 = 0,
    member_cnt: u64 = 0,
    expert_off: u64 = 0,
    counts: u64 = 0,
    members: u64 = 0,
    xd: u64 = 0, // bf16 [max_rows * top_k, I]
    y_routed: u64 = 0, // fp32 [max_rows * top_k, D]
    z_gu: u64 = 0, // fp32 [4 * 2 * 64 * top_k * I] (decode split-K <= 4)
    cnt_gu: u64 = 0, // i32 [max_e * (I / 64)], zeroed
    xd_sh: u64 = 0, // bf16 [max_rows, I]
    g_sh: u64 = 0, // bf16 [max_rows, I] (prompt shared gate)
    u_sh: u64 = 0, // bf16 [max_rows, I] (prompt shared up)
    y_sh: u64 = 0, // fp32 [max_rows, D]
    z_sh: u64 = 0, // fp32 [8 * 2 * 64 * max(I, D)] (decode shared split-K <= 8)
    cnt_sh: u64 = 0, // i32 [max(I, D) / 64], zeroed

    pub fn sizes(max_rows: usize, top_k: usize, d: usize, i: usize, e: usize) [17]usize {
        const p: usize = max_rows * top_k;
        const r_dec: usize = @min(max_rows, 64);
        const p_dec: usize = r_dec * top_k;
        return .{
            4 * e, // active_ids
            4, // active_count
            4 * e, // member_off
            4 * e, // member_cnt
            4 * e, // expert_off
            4 * e, // counts
            4 * p, // members
            2 * p * i, // xd
            4 * p * d, // y_routed
            4 * 4 * 2 * p_dec * i, // z_gu
            4 * e * (i / bn), // cnt_gu
            2 * max_rows * i, // xd_sh
            2 * max_rows * i, // g_sh
            2 * max_rows * i, // u_sh
            4 * max_rows * d, // y_sh
            4 * 10 * 2 * r_dec * @max(i, d), // z_sh (shared SK <= 10)
            4 * (@max(i, d) / fp8_linear.bn), // cnt_sh (also used by fp8_linear sh_w2 at bn=32)
        };
    }
};

fn i32a(a: *cuda.Args, v: usize) void {
    a.add(@as(c_int, @intCast(v)));
}

/// Decode MoE (R <= 64): routed MXFP4 + shared FP8 + deterministic combine into `out [R, D]` fp32.
pub fn decode(k: *const Kernels, fp8k: *const fp8_linear.Kernels, s: cuda.Stream, ex: weights.Experts, sc: Scratch, x: u64, x_stride: usize, pick: u64, wts: u64, out: u64, r: usize, slots: usize, limit: f32) !void {
    const mx = ex.mxfp4 orelse return error.NotMxfp4;
    if (r == 0 or r > 64 or r > sc.max_rows) return error.NotADecodeWindow;
    const d: usize = ex.dims;
    const i: usize = ex.width;
    const e: usize = mx.e_routed;
    const top_k = slots - 1;
    const p = r * top_k;
    const maxu = @min(p, e);
    const sk_r: usize = 1;
    const sk_s: usize = 10;

    // 1. Parallel single-CTA deterministic grouping
    var a: cuda.Args = .{};
    a.add(pick);
    for ([_]usize{ r, slots, top_k, e }) |v| i32a(&a, v);
    for ([_]u64{ sc.active_ids, sc.active_count, sc.member_off, sc.member_cnt, sc.members }) |v| a.add(v);
    try cuda.launch.launch(k.group_decode, .{ .grid = .{ .x = 1 }, .block = .{ .x = 512 }, .pdl = true }, s, &a);

    // 2. Routed MXFP4 gate+up+SwiGLU (BN=64 zero-spill streaming loads; zero Split-K overhead for R>=3!)
    a = .{};
    a.add(x);
    i32a(&a, x_stride);
    i32a(&a, top_k);
    for ([_]u64{ mx.w1_codes, mx.w1_scales, mx.w3_codes, mx.w3_scales }) |v| a.add(v);
    for ([_]usize{ d, i, p, sk_r }) |v| i32a(&a, v);
    a.add(limit);
    for ([_]u64{ sc.active_ids, sc.active_count, sc.member_off, sc.member_cnt, sc.members, sc.z_gu, sc.cnt_gu, sc.xd }) |v| a.add(v);
    try cuda.launch.launch(k.gu_r1, .{ .grid = .{ .x = @intCast(maxu), .y = @intCast(i / bn), .z = @intCast(sk_r) }, .block = .{ .x = 128 }, .pdl = true }, s, &a);

    // 3. Shared FP8 gate+up+SwiGLU (18 tiles x SK=10 = 180 CTAs saturating all 152 SMs at ALL R=1..64!)
    a = .{};
    a.add(x);
    i32a(&a, x_stride);
    i32a(&a, r);
    for ([_]u64{ mx.sh_w1.words, mx.sh_w1.suh, mx.sh_w3.words, mx.sh_w3.suh }) |v| a.add(v);
    for ([_]usize{ d, i, sk_s }) |v| i32a(&a, v);
    a.add(limit);
    for ([_]u64{ sc.z_sh, sc.cnt_sh, sc.xd_sh }) |v| a.add(v);
    const sh_fn = if (r <= 16) k.sh_gu_r1 else k.sh_gu_r2;
    try cuda.launch.launch(sh_fn, .{ .grid = .{ .x = @intCast(i / bn), .y = @intCast(sk_s) }, .block = .{ .x = 128 }, .pdl = true }, s, &a);

    // 4. Routed MXFP4 down (r1 -> 82 regs, 80 CTAs/expert)
    a = .{};
    a.add(sc.xd);
    a.add(mx.w2_codes);
    a.add(mx.w2_scales);
    i32a(&a, i);
    i32a(&a, d);
    for ([_]u64{ sc.active_ids, sc.active_count, sc.member_off, sc.member_cnt, sc.members, sc.y_routed }) |v| a.add(v);
    try cuda.launch.launch(k.dn_r1, .{ .grid = .{ .x = @intCast(maxu), .y = @intCast(d / bn) }, .block = .{ .x = 128 }, .pdl = true }, s, &a);

    // 5. Shared FP8 down (xd_sh -> y_sh fp32)
    var sh_call = [_]exl3_linear.Call{.{
        .layer = mx.sh_w2,
        .x = sc.xd_sh,
        .ldx = @intCast(i),
        .x_dtype = .bf16,
        .xh = 0,
        .y = sc.y_sh,
        .ldy = @intCast(d),
        .y_dtype = .f32,
        .counters = sc.cnt_sh,
    }};
    try fp8_linear.glinear(fp8k, s, &sh_call, r, sc.z_sh, true);

    // 6. Deterministic slot-order weighted combine
    a = .{};
    for ([_]u64{ sc.y_routed, sc.y_sh, wts, out }) |v| a.add(v);
    for ([_]usize{ r, d, slots, top_k }) |v| i32a(&a, v);
    const cblocks = @min((r * (d / 4) + 255) / 256, 65535);
    try cuda.launch.launch(k.combine, .{ .grid = .{ .x = @intCast(cblocks) }, .block = .{ .x = 256 }, .pdl = true }, s, &a);
}

/// Prompt MoE (arbitrary R <= sc.max_rows): multi-CTA grouping + MXFP4 r2 + cuBLAS shared FP8 + combine.
pub fn prompt(k: *const Kernels, fp8k: *const fp8_linear.Kernels, blas: *const cublas.Blas, s: cuda.Stream, ws_w: u64, ex: weights.Experts, sc: Scratch, x: u64, x_stride: usize, pick: u64, wts: u64, out: u64, r: usize, slots: usize, limit: f32) !void {
    if (r <= 64) return decode(k, fp8k, s, ex, sc, x, x_stride, pick, wts, out, r, slots, limit);
    const mx = ex.mxfp4 orelse return error.NotMxfp4;
    if (r > sc.max_rows) return error.ChunkTooLong;
    const d: usize = ex.dims;
    const i: usize = ex.width;
    const e: usize = mx.e_routed;
    const top_k = slots - 1;
    const p = r * top_k;

    // 1. Multi-CTA deterministic grouping
    var a: cuda.Args = .{};
    a.add(pick);
    for ([_]usize{ r, slots, top_k }) |v| i32a(&a, v);
    a.add(sc.counts);
    try cuda.launch.launch(k.group_count, .{ .grid = .{ .x = @intCast(e) }, .block = .{ .x = 256 } }, s, &a);

    a = .{};
    a.add(sc.counts);
    i32a(&a, e);
    for ([_]u64{ sc.active_ids, sc.active_count, sc.member_off, sc.member_cnt, sc.expert_off }) |v| a.add(v);
    try cuda.launch.launch(k.group_prefix, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 } }, s, &a);

    a = .{};
    a.add(pick);
    for ([_]usize{ r, slots, top_k }) |v| i32a(&a, v);
    for ([_]u64{ sc.counts, sc.expert_off, sc.members }) |v| a.add(v);
    try cuda.launch.launch(k.group_place, .{ .grid = .{ .x = @intCast(e) }, .block = .{ .x = 256 } }, s, &a);

    // 2. Routed MXFP4 gate+up+SwiGLU (SK = 1, r2 -> 32 rows per loop iteration)
    a = .{};
    a.add(x);
    i32a(&a, x_stride);
    i32a(&a, top_k);
    for ([_]u64{ mx.w1_codes, mx.w1_scales, mx.w3_codes, mx.w3_scales }) |v| a.add(v);
    for ([_]usize{ d, i, p, 1 }) |v| i32a(&a, v);
    a.add(limit);
    for ([_]u64{ sc.active_ids, sc.active_count, sc.member_off, sc.member_cnt, sc.members, 0, 0, sc.xd }) |v| a.add(v);
    try cuda.launch.launch(k.gu_r2, .{ .grid = .{ .x = @intCast(e), .y = @intCast(i / bn), .z = 1 }, .block = .{ .x = 128 } }, s, &a);

    // 3. Routed MXFP4 down (r2)
    a = .{};
    a.add(sc.xd);
    a.add(mx.w2_codes);
    a.add(mx.w2_scales);
    i32a(&a, i);
    i32a(&a, d);
    for ([_]u64{ sc.active_ids, sc.active_count, sc.member_off, sc.member_cnt, sc.members, sc.y_routed }) |v| a.add(v);
    try cuda.launch.launch(k.dn_r2, .{ .grid = .{ .x = @intCast(e), .y = @intCast(d / bn) }, .block = .{ .x = 128 } }, s, &a);

    // 4. Shared FP8 expert via fast FP8->BF16 dequant + cuBLAS BF16 GEMM
    try fp8_linear.prefill(fp8k, blas, s, ws_w, mx.sh_w1, x, x_stride, sc.g_sh, false, i, r);
    try fp8_linear.prefill(fp8k, blas, s, ws_w, mx.sh_w3, x, x_stride, sc.u_sh, false, i, r);
    a = .{};
    for ([_]u64{ sc.g_sh, sc.u_sh, sc.xd_sh }) |v| a.add(v);
    a.add(@as(u64, r * i));
    a.add(limit);
    const sblocks = @min((r * i + 255) / 256, 65535);
    try cuda.launch.launch(k.swiglu_bf16, .{ .grid = .{ .x = @intCast(sblocks) }, .block = .{ .x = 256 } }, s, &a);
    try fp8_linear.prefill(fp8k, blas, s, ws_w, mx.sh_w2, sc.xd_sh, i, sc.y_sh, true, d, r);

    // 5. Combine
    a = .{};
    for ([_]u64{ sc.y_routed, sc.y_sh, wts, out }) |v| a.add(v);
    for ([_]usize{ r, d, slots, top_k }) |v| i32a(&a, v);
    const cblocks = @min((r * (d / 4) + 255) / 256, 65535);
    try cuda.launch.launch(k.combine, .{ .grid = .{ .x = @intCast(cblocks) }, .block = .{ .x = 256 } }, s, &a);
}

test "mxfp4 Scratch.sizes does not narrow-overflow z_sh" {
    const sz = Scratch.sizes(4096, 6, 5120, 1152, 384);
    try std.testing.expectEqual(@as(usize, 26_214_400), sz[15]);
    try std.testing.expectEqual(@as(usize, 640), sz[16]);
}
