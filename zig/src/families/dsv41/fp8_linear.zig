//! Official DeepSeek-V4.1 FP8 (E4M3 + 32x32 UE8M0) and BF16 dense linears (dsv41_fp8.cu).
//! Supports grouped decode (1..128 rows, up to 8 projections in one launch, optional fused RoPE on wq_b)
//! and prefill (>128 rows, fast FP8->BF16 dequant + cuBLAS BF16 GEMM).
const std = @import("std");
const cuda = @import("cuda");
const weights = @import("weights.zig");
const cublas = @import("cublas.zig");
const exl3_linear = @import("exl3_linear.zig");

pub const gmax = 8;
pub const bn = 32; // output columns per CTA (4 warps x 8 cols = 1 FP8 scale block, 128 threads/CTA)

/// Optimal Split-K for zero-SMEM BN=32 FP8 MMA targeting >= 960 CTAs (capped at 8) to saturate 8 TB/s HBM3e.
pub fn planSk(k: usize, n: usize) u32 {
    const nb = n / bn;
    if (nb == 0 or nb >= 960) return 1;
    const kg4 = k / 128;
    if (kg4 <= 1) return 1;
    const want = (960 + nb - 1) / nb;
    return @intCast(@min(@min(want, kg4), 8));
}

pub const Fp8GLayer = extern struct {
    x: u64 = 0,
    W: u64 = 0,
    S: u64 = 0,
    y: u64 = 0,
    Z: u64 = 0,
    counters: u64 = 0,
    ldx: i64 = 0,
    ldy: i64 = 0,
    y_dtype: i32 = 1,
    K: i32 = 0,
    N: i32 = 0,
    SK: i32 = 1,
    first: i32 = 0,
    pad0: i32 = 0,
    rcos: u64 = 0,
    rsin: u64 = 0,
    rpos: u64 = 0,
    rhd: i32 = 0,
    rrd: i32 = 0,
};

pub const Fp8GArgs = extern struct {
    l: [gmax]Fp8GLayer = @splat(.{}),
    n: i32 = 0,
    M: i32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(Fp8GLayer) == 120);
    std.debug.assert(@sizeOf(Fp8GArgs) == gmax * 120 + 8);
}

pub const Kernels = struct {
    module: cuda.Module,
    m8: cuda.Function,
    r1: cuda.Function,
    r2: cuda.Function,
    r4: cuda.Function,
    dequant: cuda.Function,
    kv_norm_rope: cuda.Function,
    rope_heads: cuda.Function,
    router_gate: cuda.Function,

    pub fn load(d: *const cuda.Driver, fatbin: []const u8) !Kernels {
        var mod = try cuda.Module.load(d, fatbin);
        errdefer mod.unload();
        return .{
            .module = mod,
            .m8 = try mod.function("tf_dsv41_fp8_glinear_m8"),
            .r1 = try mod.function("tf_dsv41_fp8_glinear_r1"),
            .r2 = try mod.function("tf_dsv41_fp8_glinear_r2"),
            .r4 = try mod.function("tf_dsv41_fp8_glinear_r4"),
            .dequant = try mod.function("tf_dsv41_fp8_dequant_bf16"),
            .kv_norm_rope = try mod.function("tf_dsv41_kv_norm_rope"),
            .rope_heads = try mod.function("tf_dsv41_rope_heads"),
            .router_gate = try mod.function("tf_dsv41_router_gate"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.module.unload();
        k.* = undefined;
    }
};

/// Floats of split-K scratch Z a group needs at m rows.
pub fn zFloats(layers: []const weights.Linear, m: usize) usize {
    var total: usize = 0;
    for (layers) |l| {
        const sk = planSk(l.k, l.n);
        if (sk > 1) total += @as(usize, sk) * m * l.n;
    }
    return total;
}

/// Launch up to 8 FP8/BF16 projections in one GPU kernel (1..128 rows).
pub fn glinear(k: *const Kernels, stream: cuda.Stream, calls: []const exl3_linear.Call, m: usize, z: u64, pdl: bool) !void {
    if (calls.len == 0 or calls.len > gmax or m == 0 or m > 128) return error.InvalidArgs;
    var a: Fp8GArgs = .{ .n = @intCast(calls.len), .M = @intCast(m) };
    var blocks: usize = 0;
    var zoff: u64 = 0;
    for (calls, 0..) |c, i| {
        const sk = planSk(c.layer.k, c.layer.n);
        a.l[i] = .{
            .x = c.x,
            .W = c.layer.words,
            .S = c.layer.suh,
            .y = c.y,
            .Z = if (sk > 1) z + zoff * 4 else 0,
            .counters = c.counters,
            .ldx = c.ldx,
            .ldy = c.ldy,
            .y_dtype = @intFromEnum(c.y_dtype),
            .K = @intCast(c.layer.k),
            .N = @intCast(c.layer.n),
            .SK = @intCast(sk),
            .first = @intCast(blocks),
        };
        if (c.rope) |rp| {
            a.l[i].rcos = rp.cos;
            a.l[i].rsin = rp.sin;
            a.l[i].rpos = rp.pos;
            a.l[i].rhd = @intCast(rp.hd);
            a.l[i].rrd = @intCast(rp.rd);
        }
        if (sk > 1) zoff += @as(u64, sk) * m * c.layer.n;
        blocks += (c.layer.n / bn) * sk;
    }
    // Zero-SMEM BN=32 MMA (128 threads/CTA), weight scaled once per K-block:
    // m8 (M<=8, HALF_M), r1 (M<=16), r2 (M<=32), r4 (M<=64 single weight pass!)
    const f = if (m <= 8) k.m8 else if (m <= 16) k.r1 else if (m <= 32) k.r2 else k.r4;
    var args: cuda.Args = .{};
    args.add(a);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(blocks) }, .block = .{ .x = 128 }, .pdl = pdl }, stream, &args);
}

/// Fast FP8 -> BF16 dequant into `out_bf16 [N, K]`.
pub fn dequantBf16(k: *const Kernels, stream: cuda.Stream, l: weights.Linear, out_bf16: u64) !void {
    const vecs = (@as(usize, l.n) * l.k) / 8;
    const grid = @min((vecs + 255) / 256, 65535);
    var args: cuda.Args = .{};
    args.add(l.words);
    args.add(l.suh);
    args.add(out_bf16);
    args.add(@as(c_int, @intCast(l.n)));
    args.add(@as(c_int, @intCast(l.k)));
    try cuda.launch.launch(k.dequant, .{ .grid = .{ .x = @intCast(grid) }, .block = .{ .x = 256 } }, stream, &args);
}

/// Prefill linear (M > 128, or wide BF16 head at M >= 24): optional FP8->BF16 dequant into `ws_w` + cuBLAS BF16 GEMM.
pub fn prefill(k: *const Kernels, blas: *const cublas.Blas, stream: cuda.Stream, ws_w: u64, l: weights.Linear, x: u64, ldx: usize, out: u64, out_f32: bool, os: usize, m: usize) !void {
    const w_ptr = if (l.suh != 0) blk: {
        try dequantBf16(k, stream, l, ws_w);
        break :blk ws_w;
    } else l.words;
    try blas.linearBf16Strided(x, ldx, w_ptr, out, os, out_f32, m, l.k, l.n);
}

/// Alignment-agnostic window KV RMSNorm + RoPE + FP8 quant-dequant + ring write (works for any odd/even R).
pub fn kvNormRope(k: *const Kernels, stream: cuda.Stream, y: u64, w: u64, cos: u64, sin: u64, pos: u64, ring: u64, ring_rows: usize, slots: u64, eps: f32, quant: bool, rd: usize, out: u64, rows: usize, d: usize) !void {
    var args: cuda.Args = .{};
    for ([_]u64{ y, w, cos, sin, pos, out, ring, slots }) |v| args.add(v);
    args.add(@as(c_int, @intCast(ring_rows)));
    args.add(eps);
    args.add(@as(c_int, @intCast(d)));
    args.add(@as(c_int, @intCast(rd)));
    args.add(@as(c_int, @intFromBool(quant)));
    try cuda.launch.launch(k.kv_norm_rope, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = @intCast(d) }, .pdl = true }, stream, &args);
}

/// Alignment-agnostic in-place RoPE (or inverse RoPE) on last `rd` dims of `x [rows, h, hd]` bf16.
pub fn ropeHeads(k: *const Kernels, stream: cuda.Stream, x: u64, cos: u64, sin: u64, pos: u64, rd: usize, inverse: bool, rows: usize, h: usize, hd: usize) !void {
    const half = rd / 2;
    const heads_per_cta = 256 / half;
    const blocks = (rows * h + heads_per_cta - 1) / heads_per_cta;
    var args: cuda.Args = .{};
    for ([_]u64{ x, cos, sin, pos }) |v| args.add(v);
    for ([_]usize{ rows, h, hd, rd }) |v| args.add(@as(c_int, @intCast(v)));
    args.add(@as(c_int, @intFromBool(inverse)));
    try cuda.launch.launch(k.rope_heads, .{ .grid = .{ .x = @intCast(blocks) }, .block = .{ .x = 256 }, .pdl = true }, stream, &args);
}

/// Native CUDA router gate for arbitrary R (unlocks ROUND_ROWS=48/64 past Triton _rowmm_parts AOT cap).
pub fn routerGate(k: *const Kernels, stream: cuda.Stream, x: u64, ldx: usize, w: u64, out: u64, rows: usize, kk: usize, n: usize) !void {
    const gx = (n + 15) / 16;
    var args: cuda.Args = .{};
    args.add(x);
    args.add(@as(c_int, @intCast(ldx)));
    args.add(w);
    args.add(out);
    for ([_]usize{ rows, kk, n }) |v| args.add(@as(c_int, @intCast(v)));
    try cuda.launch.launch(k.router_gate, .{ .grid = .{ .x = @intCast(gx), .y = @intCast(rows) }, .block = .{ .x = 128 }, .pdl = true }, stream, &args);
}

test "fp8 planSk targets GB300 152-SM saturation" {
    try std.testing.expectEqual(@as(u32, 8), planSk(5120, 1280)); // wq_a: 40*8 = 320 CTAs (capped at 8)
    try std.testing.expectEqual(@as(u32, 8), planSk(5120, 512)); // wkv: 16*8 = 128 CTAs (capped at 8)
    try std.testing.expectEqual(@as(u32, 2), planSk(1280, 16384)); // wq_b: 512*2 = 1024 CTAs (3.16 TB/s!)
    try std.testing.expectEqual(@as(u32, 6), planSk(4096, 5120)); // wo_b: 160*6 = 960 CTAs (2.65+ TB/s!)
    try std.testing.expectEqual(@as(u32, 1), planSk(5120, 64640)); // head: 2020 CTAs
}
