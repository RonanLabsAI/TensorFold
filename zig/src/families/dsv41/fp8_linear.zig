//! Official DeepSeek-V4.1 FP8 (E4M3 + 32x32 UE8M0) and BF16 dense linears (dsv41_fp8.cu).
//! Supports grouped decode (1..128 rows, up to 8 projections in one launch, optional fused RoPE on wq_b)
//! and prefill (>128 rows, fast FP8->BF16 dequant + cuBLAS BF16 GEMM).
const std = @import("std");
const cuda = @import("cuda");
const Config = @import("config.zig").Config;
const weights = @import("weights.zig");
const cublas = @import("cublas.zig");
const exl3_linear = @import("exl3_linear.zig");
const tri_attn = @import("tri_attn.zig");
const tri_index = @import("tri_index.zig");

pub const gmax = 8;
pub const bn = 32; // output columns per CTA (4 warps x 8 cols = 1 FP8 scale block, 128 threads/CTA)

/// Minimum batch rows M to dispatch cached BF16 dense/shared projections to cuBLAS tcgen05 Tensor Cores.
/// Overridable via TF_DS_BF16_MIN_M. Cached BF16 has a separate row-invariant kernel for M <= 8.
pub var bf16_min_m: usize = 12;

/// Device pointer to BF16 [N, K] weight if native BF16 (suh == 0) or load-time dequantized (bf16 != 0), else 0.
pub fn bf16Ptr(l: weights.Linear) u64 {
    return if (l.suh == 0) l.words else l.bf16;
}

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
    m8_stream: cuda.Function,
    m8_fixed: cuda.Function,
    bf16_m8: [3]cuda.Function,
    dense_bf16_small: bool,
    dense_mxfp8: bool,
    gb300: bool,
    r1: cuda.Function,
    r2: cuda.Function,
    r4: cuda.Function,
    dequant: cuda.Function,
    prepare_mxfp8_group: cuda.Function,
    f16_to_bf16: cuda.Function,
    kv_norm_rope: cuda.Function,
    rope_heads: cuda.Function,
    router_gate: cuda.Function,
    route_rows: cuda.Function,
    gate_route: ?cuda.Function = null,
    split_bf16_rows: cuda.Function,
    split_row_pair: cuda.Function,
    sparse_merge_rope: cuda.Function,
    sparse_decode_rope: [2]cuda.Function,
    sparse_decode_rope_hd512_split: cuda.Function,
    sparse_decode_rope_hd512_cluster: ?cuda.Function = null,
    index_score_rows: ?cuda.Function = null,
    index_score_decode: ?[2]cuda.Function = null,

    pub fn load(d: *const cuda.Driver, fatbin: []const u8) !Kernels {
        var mod = try cuda.Module.load(d, fatbin);
        errdefer mod.unload();
        const route_rows = try mod.function("tf_dsv41_route");
        const gb300 = try route_rows.attribute(.binary_version) == 103;
        const attn_cluster = if (std.c.getenv("TF_DS_ATTN_CLUSTER")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
        const gate_fuse = if (std.c.getenv("TF_DS_GATE_ROUTE_FUSE")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        const index_decode = gb300 and if (std.c.getenv("TF_DS_NATIVE_DEC_IDX")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
        const index_prompt = gb300 and nativeIndexEnabled();
        const index_rows = if (index_prompt or index_decode) try mod.function("tf_dsv41_index_score_rows") else null;
        return .{
            .module = mod,
            .m8 = try mod.function("tf_dsv41_fp8_glinear_m8"),
            .m8_stream = try mod.function("tf_dsv41_fp8_glinear_m8_stream"),
            .m8_fixed = try mod.function("tf_dsv41_fp8_glinear_m8_fixed"),
            .bf16_m8 = .{
                try mod.function("tf_dsv41_dense_bf16_m8"),
                try mod.function("tf_dsv41_dense_bf16_m8_sk8"),
                try mod.function("tf_dsv41_dense_bf16_m8_sk16"),
            },
            .dense_bf16_small = if (std.c.getenv("TF_DS_DENSE_BF16_SMALL")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false,
            .dense_mxfp8 = if (std.c.getenv("TF_DS_DENSE_MXFP8")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false,
            .gb300 = gb300,
            .r1 = try mod.function("tf_dsv41_fp8_glinear_r1"),
            .r2 = try mod.function("tf_dsv41_fp8_glinear_r2"),
            .r4 = try mod.function("tf_dsv41_fp8_glinear_r4"),
            .dequant = try mod.function("tf_dsv41_fp8_dequant_bf16"),
            .prepare_mxfp8_group = try mod.function("tf_dsv41_prepare_mxfp8_group"),
            .f16_to_bf16 = try mod.function("tf_dsv41_f16_to_bf16"),
            .kv_norm_rope = try mod.function("tf_dsv41_kv_norm_rope"),
            .rope_heads = try mod.function("tf_dsv41_rope_heads"),
            .router_gate = try mod.function("tf_dsv41_router_gate"),
            .route_rows = route_rows,
            .gate_route = if (gb300 and gate_fuse) try mod.function("tf_dsv41_gate_route") else null,
            .split_bf16_rows = try mod.function("tf_dsv41_split_bf16_rows"),
            .split_row_pair = try mod.function("tf_dsv41_split_row_pair"),
            .sparse_merge_rope = try mod.function("tf_dsv41_sparse_attn_merge_rope"),
            .sparse_decode_rope = .{
                try mod.function("tf_dsv41_sparse_attn_decode_rope"),
                try mod.function("tf_dsv41_sparse_attn_decode_rope_hd512"),
            },
            .sparse_decode_rope_hd512_split = try mod.function("tf_dsv41_sparse_attn_decode_rope_hd512_split"),
            .sparse_decode_rope_hd512_cluster = if (gb300 and attn_cluster) try mod.function("tf_dsv41_sparse_attn_decode_rope_hd512_cluster") else null,
            .index_score_rows = if (index_prompt) index_rows else null,
            .index_score_decode = if (index_decode) .{
                index_rows.?,
                try mod.function("tf_dsv41_index_score_decode"),
            } else null,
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

/// Launch up to 8 grouped FP8/BF16 projections (1..128 rows).
pub fn glinear(k: *const Kernels, stream: cuda.Stream, calls: []const exl3_linear.Call, m: usize, z: u64, pdl: bool) !void {
    if (calls.len == 0 or calls.len > gmax or m == 0 or m > 128) return error.InvalidArgs;
    if (m > 8 or !k.dense_bf16_small) return glinearNative(k, stream, calls, m, z, pdl);

    var dense: [3]Fp8GArgs = @splat(.{ .M = @intCast(m) });
    var blocks: [3]usize = @splat(0);
    var uncached: [gmax]exl3_linear.Call = undefined;
    var n_uncached: usize = 0;
    for (calls) |c| {
        const l = c.layer;
        if (l.bf16 == 0 or c.x_dtype != .bf16 or c.x % 32 != 0 or @mod(c.ldx, 16) != 0 or
            l.bf16 % 32 != 0 or l.k % 128 != 0 or l.n % bn != 0 or
            c.rope != null or (l.k >= 4096 and l.n >= 5120))
        {
            uncached[n_uncached] = c;
            n_uncached += 1;
            continue;
        }
        const narrow = l.k >= 5120 and l.n < 2048;
        const variant: usize = if (narrow and l.k > 5120) 2 else if (narrow or (l.k >= 4096 and l.n <= 1024)) 1 else 0;
        const sk: i32 = if (variant == 2) 16 else if (variant == 1) 8 else if (l.n >= 8192) 2 else 4;
        const args = &dense[variant];
        const i: usize = @intCast(args.n);
        args.n += 1;
        args.l[i] = .{
            .x = c.x,
            .W = l.bf16,
            .y = c.y,
            .ldx = c.ldx,
            .ldy = c.ldy,
            .y_dtype = @backingInt(c.y_dtype),
            .K = @intCast(l.k),
            .N = @intCast(l.n),
            .SK = sk,
            .first = @intCast(blocks[variant]),
        };
        setRope(&args.l[i], c.rope);
        blocks[variant] += if (variant == 0) l.n / bn * @as(usize, @intCast(sk)) else l.n / 8;
    }
    for (&dense, blocks, k.bf16_m8, [_]u32{ 128, 256, 512 }) |*group, grid, f, threads| {
        if (grid == 0) continue;
        var args: cuda.Args = .{};
        args.add(group.*);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(grid) }, .block = .{ .x = threads }, .pdl = pdl }, stream, &args);
    }
    if (n_uncached > 0) try glinearNative(k, stream, uncached[0..n_uncached], m, z, pdl);
}

fn setRope(l: *Fp8GLayer, rope: ?exl3_linear.RopeOut) void {
    if (rope) |rp| {
        l.rcos = rp.cos;
        l.rsin = rp.sin;
        l.rpos = rp.pos;
        l.rhd = @intCast(rp.hd);
        l.rrd = @intCast(rp.rd);
    }
}

fn glinearNative(k: *const Kernels, stream: cuda.Stream, calls: []const exl3_linear.Call, m: usize, z: u64, pdl: bool) !void {
    var a: Fp8GArgs = .{ .n = @intCast(calls.len), .M = @intCast(m) };
    var blocks: usize = 0;
    var zoff: u64 = 0;
    const first_k = calls[0].layer.k;
    const first_sk = planSk(first_k, calls[0].layer.n);
    var fixed_fp8 = (first_k == 5120 and first_sk == 8) or (first_k == 1280 and first_sk == 2) or
        (first_k == 4096 and (first_sk == 8 or first_sk == 6));
    var wide_aligned = true;
    var wide_fp8 = false;
    for (calls, 0..) |c, i| {
        const sk = if (i == 0) first_sk else planSk(c.layer.k, c.layer.n);
        fixed_fp8 = fixed_fp8 and c.layer.suh != 0 and c.layer.k == first_k and sk == first_sk;
        wide_aligned = wide_aligned and c.x % 32 == 0 and @mod(c.ldx, 16) == 0 and
            (c.layer.suh != 0 or c.layer.words % 32 == 0);
        wide_fp8 = wide_fp8 or (c.layer.suh != 0 and c.layer.n >= 1024);
        a.l[i] = .{
            .x = c.x,
            .W = c.layer.words,
            .S = c.layer.suh,
            .y = c.y,
            .Z = if (sk > 1) z + zoff * 4 else 0,
            .counters = c.counters,
            .ldx = c.ldx,
            .ldy = c.ldy,
            .y_dtype = @backingInt(c.y_dtype),
            .K = @intCast(c.layer.k),
            .N = @intCast(c.layer.n),
            .SK = @intCast(sk),
            .first = @intCast(blocks),
        };
        setRope(&a.l[i], c.rope);
        if (sk > 1) zoff += @as(u64, sk) * m * c.layer.n;
        blocks += (c.layer.n / bn) * sk;
    }
    // The M <= 8 variants keep the MMA operands and ordered K reduction. The wide loads need 32-byte alignment.
    // The r1, r2 and r4 kernels reuse each weight tile across up to 16, 32 and 64 rows per pass.
    const wide_head = calls.len == 1 and calls[0].layer.suh == 0 and a.l[0].SK == 1;
    const f = if (m <= 8) blk: {
        if (wide_aligned and fixed_fp8) break :blk k.m8_fixed;
        if (wide_aligned and (wide_head or (wide_fp8 and m >= 4))) break :blk k.m8_stream;
        break :blk k.m8;
    } else if (m <= 16) k.r1 else if (m <= 32) k.r2 else k.r4;
    var args: cuda.Args = .{};
    args.add(a);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(blocks) }, .block = .{ .x = 128 }, .pdl = pdl }, stream, &args);
}

const Mxfp8Prepare = extern struct {
    x: u64,
    scales: u64,
    q: u64,
    xs: u64,
    ws: u64,
    m: c_int,
    n: c_int,
    k: c_int,
    ldx: c_int,
    first: c_int,
    x_blocks: c_int,
    w: u64,
    y: u64,
    ldo: c_int,
};

const Mxfp8PrepareGroup = extern struct {
    calls: [gmax]Mxfp8Prepare = undefined,
    count: c_int,
    meta: u64 = 0,
};

comptime {
    std.debug.assert(@sizeOf(Mxfp8Prepare) == 88);
    std.debug.assert(@sizeOf(Mxfp8PrepareGroup) == 720);
}

/// Pack each source activation once per group into the caller's temporary scratch.
pub fn mxfp8Group(k: *const Kernels, blas: *const cublas.Blas, stream: cuda.Stream, rows: usize, calls: []const exl3_linear.Call, scratch: u64, bytes: usize, batched: bool) !bool {
    if (rows == 0 or calls.len == 0 or calls.len > gmax or scratch == 0 or scratch % 16 != 0) return false;
    var prep: Mxfp8PrepareGroup = .{ .count = @intCast(calls.len) };
    var plans: [gmax]cublas.Blas.Mxfp8 = undefined;
    const group_plan = if (batched) blas.planMxfp8Group(scratch, calls.len) else null;
    if (batched and group_plan == null and rows < 64) return false;
    if (group_plan != null) prep.meta = scratch;
    var offset: usize = if (group_plan != null) @sizeOf(cublas.Mxfp8GroupMeta) else 0;
    var blocks: usize = 0;
    const padded = std.mem.alignForward(usize, rows, 128);

    for (calls, prep.calls[0..calls.len], plans[0..calls.len], 0..) |c, *p, *plan, i| {
        const l = c.layer;
        if (!l.is_fp8 or l.suh == 0 or l.bf16 != 0 or l.k == 0 or l.k % 128 != 0 or l.n % 32 != 0) return false;
        if (c.x_dtype != .bf16 or c.ldx < l.k or @mod(c.ldx, 8) != 0 or c.ldy < l.n or @mod(c.ldy, 8) != 0) return false;
        if (c.x % 16 != 0 or l.words % 16 != 0 or l.suh % 4 != 0 or c.y % 16 != 0) return false;
        if (c.rope != null and (c.y_dtype != .bf16 or c.ldy != l.n)) return false;

        const kg = l.k / 32;
        const x_blocks: usize = (rows * kg + 63) / 64;
        p.* = .{
            .x = c.x,
            .scales = l.suh,
            .q = 0,
            .xs = 0,
            .ws = 0,
            .m = @intCast(rows),
            .n = @intCast(l.n),
            .k = @intCast(l.k),
            .ldx = @intCast(c.ldx),
            .first = @intCast(blocks),
            .x_blocks = 0,
            .w = l.words,
            .y = c.y,
            .ldo = @intCast(c.ldy),
        };
        for (calls[0..i], prep.calls[0..i]) |previous, source| {
            if (previous.x == c.x and previous.ldx == c.ldx and previous.layer.k == l.k) {
                p.q = source.q;
                p.xs = source.xs;
                break;
            }
        }
        if (p.q == 0) {
            p.q = scratch + offset;
            p.xs = p.q + padded * l.k;
            offset += padded * (@as(usize, l.k) + kg);
            p.x_blocks = @intCast(x_blocks);
            if (calls.len == 1) {
                if (blas.mxfp8_input) |cached| {
                    if (cached.x == c.x and cached.q == p.q and cached.xs == p.xs and
                        cached.ldx == c.ldx and cached.k == l.k and cached.rows == rows)
                    {
                        p.x_blocks = 0;
                    }
                }
            }
        }

        const weight_bytes = std.mem.alignForward(usize, l.n, 128) * kg;
        p.ws = scratch + offset;
        offset += weight_bytes;
        if (offset > bytes) return false;
        const padding_words = if (p.x_blocks > 0) (padded - rows) * kg / 4 else 0;
        const scale_words = @max(weight_bytes / 16, padding_words);
        blocks += @as(usize, @intCast(p.x_blocks)) + (scale_words + 255) / 256;
        if (group_plan == null) plan.* = blas.planMxfp8(p.ws, p.xs, @intCast(c.ldy), c.y_dtype == .f32, rows, l.k, l.n) orelse return false;
    }

    var args: cuda.Args = .{};
    args.add(prep);
    try cuda.launch.launch(k.prepare_mxfp8_group, .{ .grid = .{ .x = @intCast(blocks) }, .block = .{ .x = 256 }, .pdl = true }, stream, &args);
    if (group_plan) |plan| {
        try plan.run(blas, prep.meta + @offsetOf(cublas.Mxfp8GroupMeta, "w"), prep.meta + @offsetOf(cublas.Mxfp8GroupMeta, "x"), prep.meta + @offsetOf(cublas.Mxfp8GroupMeta, "out"));
        return true;
    }
    for (calls, prep.calls[0..calls.len], plans[0..calls.len]) |c, p, *plan| {
        try plan.run(blas, c.layer.words, p.q, c.y);
        if (c.rope) |rp| {
            const hd: usize = @intCast(rp.hd);
            try ropeHeads(k, stream, c.y, rp.cos, rp.sin, rp.pos, @intCast(rp.rd), false, rows, c.layer.n / hd, hd);
        }
    }
    if (calls.len == 1) {
        if (blas.mxfp8_input) |cached| {
            const p = prep.calls[0];
            cached.* = .{ .x = p.x, .q = p.q, .xs = p.xs, .ldx = p.ldx, .k = @intCast(p.k), .rows = rows };
        }
    }
    return true;
}

pub fn mxfp8PrefillEligible(l: weights.Linear, rows: usize) bool {
    if (rows <= 128 or l.suh == 0 or l.bf16 != 0) return false;
    if (rows > 1664) {
        return rows <= 8192 and ((l.n == 32768 and l.k == 1280) or (l.n == 5120 and l.k == 8192));
    }
    // The 512-column KV projection wins when it shares the packed input.
    // A standalone 1024-column wo_a projection wins from 512 rows.
    return l.n >= 1280 or (l.n == 1024 and rows >= 512);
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

/// Fast FP16 -> BF16 conversion on device.
pub fn f16ToBf16(k: *const Kernels, stream: cuda.Stream, in: u64, out: u64, count: usize) !void {
    if (count == 0) return;
    const grid = @min((count + 255) / 256, 65535);
    var args: cuda.Args = .{};
    args.add(in);
    args.add(out);
    args.add(@as(u64, count));
    try cuda.launch.launch(k.f16_to_bf16, .{ .grid = .{ .x = @intCast(grid) }, .block = .{ .x = 256 } }, stream, &args);
}

/// Prefill linear. Use cached BF16 or MXFP8 in the existing workspace when
/// available, with FP8-to-BF16 dequant plus BF16 GEMM as the general fallback.
pub fn prefill(k: *const Kernels, blas: *const cublas.Blas, stream: cuda.Stream, ws_w: u64, l: weights.Linear, x: u64, ldx: usize, out: u64, out_f32: bool, os: usize, m: usize) !void {
    if (k.dense_mxfp8 and mxfp8PrefillEligible(l, m)) {
        // The existing workspace can hold the dequantized weight, which bounds
        // the scratch available at call sites that do not know its full size.
        const call: exl3_linear.Call = .{
            .layer = l,
            .x = x,
            .ldx = @intCast(ldx),
            .x_dtype = .bf16,
            .xh = 0,
            .y = out,
            .ldy = @intCast(os),
            .y_dtype = if (out_f32) .f32 else .bf16,
            .counters = 0,
        };
        if (try mxfp8Group(k, blas, stream, m, &.{call}, ws_w, @as(usize, l.k) * l.n * 2, false)) return;
    }
    if (blas.mxfp8_input) |cached_input| cached_input.* = .{};
    const cached = bf16Ptr(l);
    const w_ptr = if (cached != 0) cached else blk: {
        try dequantBf16(k, stream, l, ws_w);
        break :blk ws_w;
    };
    try blas.linearBf16Strided(x, ldx, w_ptr, out, os, out_f32, m, l.k, l.n);
}

fn routerWeightElems(lay: weights.Layer) usize {
    // The shared expert has no router score.
    return @as(usize, lay.experts.count - 1) * lay.experts.dims;
}

/// Cache the main model's FP16 router weights when the rest of the dense linears use MXFP8.
pub fn buildRouterBf16(kern: *const Kernels, d: *const cuda.Driver, st: cuda.Stream, w: *weights.Weights) !cuda.DeviceBuffer {
    var total: usize = 0;
    for (w.layers) |lay| {
        if (lay.gate_w != 0 and lay.gate_w_bf16 == 0) total += routerWeightElems(lay) * 2;
    }
    var buf = try cuda.DeviceBuffer.alloc(d, total);
    errdefer buf.free();
    if (total == 0) return buf;

    var off: usize = 0;
    for (w.layers) |lay| {
        if (lay.gate_w == 0 or lay.gate_w_bf16 != 0) continue;
        const count = routerWeightElems(lay);
        try f16ToBf16(kern, st, lay.gate_w, buf.ptr + off, count);
        off += count * 2;
    }
    off = 0;
    for (w.layers) |*lay| {
        if (lay.gate_w == 0 or lay.gate_w_bf16 != 0) continue;
        lay.gate_w_bf16 = buf.ptr + off;
        off += routerWeightElems(lay.*) * 2;
    }
    // The caller owns the returned allocation and must keep it alive with the weights.
    return buf;
}

const Bf16CacheUpdate = struct {
    ptr: *u64,
    dst: u64,
    buffer: ?usize = null,

    fn nativeSource(w: *const weights.Weights, l: weights.Linear) ?usize {
        if (!l.is_fp8 or l.suh != 0 or l.words == 0) return null;
        const bytes = @as(usize, l.n) * l.k * 2;
        for (w.buffers.items, 0..) |buf, i| {
            if (buf.ptr == l.words and buf.len == bytes and !buf.borrowed and !buf.host_mapped) return i;
        }
        return null;
    }
};

/// Load-time FP8 -> BF16 dense/shared/Engram/DSpark + router gate weight cache in one contiguous device buffer.
/// Eliminates on-the-fly dequant and enables 5-7 us cuBLAS tcgen05 BF16 Tensor Core GEMMs for M >= bf16_min_m.
/// Packs each layer's wo_a[0..groups] contiguously so cublasGemmStridedBatchedEx runs all groups in one launch.
pub fn buildDenseBf16(k: *const Kernels, d: *const cuda.Driver, stream: cuda.Stream, w: *weights.Weights, c: Config) !usize {
    const align256 = struct {
        fn f(x: usize) usize {
            return std.mem.alignForward(usize, x, 256);
        }
    }.f;
    const linBytes = struct {
        fn f(l: weights.Linear) usize {
            return if (l.is_fp8 and l.suh != 0) @as(usize, l.n) * l.k * 2 else 0;
        }
    }.f;
    const blockBytes = struct {
        fn f(wts: *const weights.Weights, lay: weights.Layer, gate_elems: usize) usize {
            var tot = linBytes(lay.wq_a) + linBytes(lay.wkv);
            for ([_]?weights.Linear{ lay.comp_wkv, lay.comp_wgate }) |maybe| {
                const l = maybe orelse continue;
                tot += if (Bf16CacheUpdate.nativeSource(wts, l)) |i| wts.buffers.items[i].len else linBytes(l);
            }
            tot = align256(tot);
            for ([_]weights.Linear{ lay.wq_b, lay.wo_b }) |l| tot = align256(tot + linBytes(l));
            // Pack wo_a[0..groups] contiguously with no inter-group padding for strided batched GEMM.
            var woa: usize = 0;
            for (lay.wo_a[0..lay.groups]) |l| woa += linBytes(l);
            tot = align256(tot + woa);
            if (lay.idx_wq_b) |l| tot = align256(tot + linBytes(l));
            if (lay.engram_wkv) |l| tot = align256(tot + linBytes(l));
            if (lay.experts.mxfp4) |mx| {
                for ([_]weights.Linear{ mx.sh_w1, mx.sh_w3, mx.sh_w2 }) |l| tot = align256(tot + linBytes(l));
            }
            if (gate_elems > 0 and lay.gate_w != 0) tot = align256(tot + gate_elems * 2);
            return tot;
        }
    }.f;

    var total: usize = 0;
    const gate_elems = c.experts * c.hidden;
    for (w.layers) |lay| total += blockBytes(w, lay, gate_elems);
    if (w.dspark) |ds| {
        total = align256(total + linBytes(ds.main_proj));
        for (ds.blocks) |lay| total += blockBytes(w, lay, 0);
    }
    if (total == 0) return 0;

    try w.buffers.ensureUnusedCapacity(w.gpa, 1);
    var buf = try cuda.DeviceBuffer.alloc(d, total);
    errdefer buf.free();
    var off: usize = 0;
    var updates: std.ArrayList(Bf16CacheUpdate) = .empty;
    defer updates.deinit(w.gpa);

    const fillLin = struct {
        fn f(kern: *const Kernels, st: cuda.Stream, base: u64, cursor: *usize, l: *weights.Linear, pad_after: bool, pending: *std.ArrayList(Bf16CacheUpdate), gpa: std.mem.Allocator) !void {
            if (!l.is_fp8 or l.suh == 0) return;
            const sz = @as(usize, l.n) * l.k * 2;
            const dst = base + cursor.*;
            try pending.append(gpa, .{ .ptr = &l.bf16, .dst = dst });
            try dequantBf16(kern, st, l.*, dst);
            cursor.* = if (pad_after) std.mem.alignForward(usize, cursor.* + sz, 256) else cursor.* + sz;
        }
    }.f;

    const fillBlock = struct {
        fn f(kern: *const Kernels, drv: *const cuda.Driver, st: cuda.Stream, base: u64, cursor: *usize, wts: *weights.Weights, lay: *weights.Layer, g_elems: usize, pending: *std.ArrayList(Bf16CacheUpdate)) !void {
            try fillLin(kern, st, base, cursor, &lay.wq_a, false, pending, wts.gpa);
            try fillLin(kern, st, base, cursor, &lay.wkv, false, pending, wts.gpa);
            // The compressor's native BF16 weights move into the same run.
            for ([_]*?weights.Linear{ &lay.comp_wkv, &lay.comp_wgate }) |maybe| {
                if (maybe.*) |*l| {
                    if (Bf16CacheUpdate.nativeSource(wts, l.*)) |i| {
                        const dst = base + cursor.*;
                        const bytes = wts.buffers.items[i].len;
                        try pending.append(wts.gpa, .{ .ptr = &l.words, .dst = dst, .buffer = i });
                        try drv.check(drv.api.cuMemcpyDtoDAsync_v2(dst, l.words, bytes, st.handle), "cuMemcpyDtoDAsync");
                        cursor.* += bytes;
                    } else {
                        try fillLin(kern, st, base, cursor, l, false, pending, wts.gpa);
                    }
                }
            }
            cursor.* = align256(cursor.*);
            try fillLin(kern, st, base, cursor, &lay.wq_b, true, pending, wts.gpa);
            try fillLin(kern, st, base, cursor, &lay.wo_b, true, pending, wts.gpa);
            for (lay.wo_a[0..lay.groups]) |*wo| try fillLin(kern, st, base, cursor, wo, false, pending, wts.gpa);
            cursor.* = std.mem.alignForward(usize, cursor.*, 256);
            if (lay.idx_wq_b) |*l| try fillLin(kern, st, base, cursor, l, true, pending, wts.gpa);
            if (lay.engram_wkv) |*l| try fillLin(kern, st, base, cursor, l, true, pending, wts.gpa);
            if (lay.experts.mxfp4) |*mx| {
                try fillLin(kern, st, base, cursor, &mx.sh_w1, true, pending, wts.gpa);
                try fillLin(kern, st, base, cursor, &mx.sh_w3, true, pending, wts.gpa);
                try fillLin(kern, st, base, cursor, &mx.sh_w2, true, pending, wts.gpa);
            }
            if (g_elems > 0 and lay.gate_w != 0) {
                const dst = base + cursor.*;
                try f16ToBf16(kern, st, lay.gate_w, dst, g_elems);
                try pending.append(wts.gpa, .{ .ptr = &lay.gate_w_bf16, .dst = dst });
                cursor.* = std.mem.alignForward(usize, cursor.* + g_elems * 2, 256);
            }
        }
    }.f;

    for (w.layers) |*lay| try fillBlock(k, d, stream, buf.ptr, &off, w, lay, gate_elems, &updates);
    if (w.dspark) |*ds| {
        try fillLin(k, stream, buf.ptr, &off, &ds.main_proj, true, &updates, w.gpa);
        for (ds.blocks) |*lay| try fillBlock(k, d, stream, buf.ptr, &off, w, lay, 0, &updates);
    }
    std.debug.assert(off == total);

    for (updates.items) |update| {
        if (update.buffer != null) {
            try stream.synchronize();
            break;
        }
    }
    var added = total;
    for (updates.items) |update| {
        if (update.buffer) |i| {
            const old = &w.buffers.items[i];
            const bytes = old.len;
            for (w.named.items) |*entry| {
                if (entry.ptr == old.ptr) entry.ptr = update.dst;
            }
            old.free();
            old.* = .{ .d = d, .ptr = update.dst, .len = bytes, .borrowed = true };
            added -= bytes;
        }
        update.ptr.* = update.dst;
    }
    w.buffers.appendAssumeCapacity(buf);
    w.bytes += added;
    return added;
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

pub const Bf16RowSlice = extern struct {
    out: u64 = 0,
    width: c_int = 0,
    stride: c_int = 0,
};

pub fn splitBf16Rows(k: *const Kernels, stream: cuda.Stream, src: u64, rows: usize, width: usize, slices: [4]Bf16RowSlice, count: usize) !void {
    var args: cuda.Args = .{};
    args.add(src);
    args.add(slices);
    args.add(@as(c_int, @intCast(width)));
    try cuda.launch.launch(k.split_bf16_rows, .{
        .grid = .{ .x = @intCast(rows), .y = @intCast(count) },
        .block = .{ .x = 128 },
        .pdl = true,
    }, stream, &args);
}

/// Split two same-dtype projections with 16-byte aligned rows.
pub fn splitRowPair(k: *const Kernels, stream: cuda.Stream, src: u64, rows: usize, slices: [2]Bf16RowSlice, out_f32: bool) !void {
    var args: cuda.Args = .{};
    args.add(src);
    args.add(slices);
    args.add(@as(c_int, @intFromBool(out_f32)));
    try cuda.launch.launch(k.split_row_pair, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 128 }, .pdl = true }, stream, &args);
}

const SparseMerge = extern struct {
    pm: u64,
    pl: u64,
    po: u64,
    sink: u64,
    cos: u64,
    sin: u64,
    pos: u64,
    out: u64,
    rows: c_int,
    heads: c_int,
    hd: c_int,
    splits: c_int,
    split_heads: c_int,
    online: c_int,

    fn init(a: tri_attn.Attn, cos: u64, sin: u64, splits: usize, split_heads: bool, online: bool) SparseMerge {
        return .{
            .pm = a.parts.pm,
            .pl = a.parts.pl,
            .po = a.parts.po,
            .sink = a.sink,
            .cos = cos,
            .sin = sin,
            .pos = a.pos,
            .out = a.out,
            .rows = @intCast(a.rows),
            .heads = @intCast(a.h),
            .hd = @intCast(a.hd),
            .splits = @intCast(splits),
            .split_heads = @intFromBool(split_heads),
            .online = @intFromBool(online),
        };
    }

    fn launch(m: SparseMerge, k: *const Kernels, stream: cuda.Stream) !void {
        if (m.pm == 0 or m.pl == 0 or m.po == 0) return error.MissingAttentionParts;
        var args: cuda.Args = .{};
        args.add(m);
        const pairs: usize = @as(usize, @intCast(m.heads)) * @as(usize, @intCast(m.hd)) / 2;
        try cuda.launch.launch(k.sparse_merge_rope, .{
            .grid = .{ .x = @intCast(m.rows), .y = @intCast((pairs + 127) / 128) },
            .block = .{ .x = 128 },
            .pdl = true,
        }, stream, &args);
    }
};

const SparseDecode = extern struct {
    q: u64,
    wsrc: u64,
    comp: u64,
    csc: u64,
    idx: u64,
    wbase: u64,
    cbase: u64,
    merge: SparseMerge,
    n_idx: c_int,
    ring_rows: c_int,
    window: c_int,
    scale: f32,
    direct: c_int,
    rope_pos: u64,
};

comptime {
    std.debug.assert(@sizeOf(SparseMerge) == 88);
    std.debug.assert(@sizeOf(SparseDecode) == 176);
}

/// Merge Triton partials in [R, head_group, splits, 16] order (with HD appended to PO).
/// The inverse RoPE rotates the last 64 dimensions. split_heads writes two [R, H/2, HD] slabs.
pub fn sparseAttnMergeRope(k: *const Kernels, stream: cuda.Stream, a: tri_attn.Attn, cos: u64, sin: u64, splits: usize, split_heads: bool) !void {
    if (a.rows == 0 or a.h == 0 or (split_heads and a.h % 2 != 0) or (a.hd != 128 and a.hd != 512) or
        splits == 0 or splits > tri_attn.attn_splits) return error.InvalidArgs;
    try SparseMerge.init(a, cos, sin, splits, split_heads, false).launch(k, stream);
}

/// Decode ring KV and optional BF16 or E2M1/E4M3 compressed keys, with inverse RoPE on the last 64 dimensions.
/// split_heads uses two [R, H/2, HD] slabs for both Q and OUT. For split launches, parts must
/// hold up to R * H * attn_splits FP32 states (times HD for PO), as for Triton.
pub fn sparseAttnDecodeRope(k: *const Kernels, stream: cuda.Stream, a: tri_attn.Attn, cos: u64, sin: u64, split_heads: bool) !void {
    return sparseDecodeRope(k, stream, a, cos, sin, a.pos, split_heads);
}

/// DSpark's window ends at the last absorbed token. The output rotates at the query position.
pub fn sparseAttnDecodeRopeBf16(k: *const Kernels, stream: cuda.Stream, a: tri_attn.Attn, cos: u64, sin: u64, rope_pos: u64, split_heads: bool) !void {
    if (a.comp != .bf16) return error.InvalidArgs;
    return sparseDecodeRope(k, stream, a, cos, sin, rope_pos, split_heads);
}

fn sparseDecodeRope(k: *const Kernels, stream: cuda.Stream, a: tri_attn.Attn, cos: u64, sin: u64, rope_pos: u64, split_heads: bool) !void {
    if (rope_pos == 0 or a.rows == 0 or a.h == 0 or a.h % 16 != 0 or (split_heads and a.h % 32 != 0) or
        (a.hd != 128 and a.hd != 512) or !a.ring or a.window == 0 or a.window % 32 != 0) return error.InvalidArgs;
    const ring_rows = if (a.ring_rows != 0) a.ring_rows else a.wsrc_rows;
    if (ring_rows < a.window) return error.InvalidArgs;
    const n_idx = if (a.comp == .none) 0 else a.n_idx;
    if (n_idx != 0 and a.idx == 0) return error.InvalidArgs;
    const comp = if (n_idx == 0) 0 else switch (a.comp) {
        .none => unreachable,
        .bf16 => |ptr| ptr,
        .fp4 => |packed_k| packed_k.codes,
    };
    const scales = if (n_idx != 0 and a.comp == .fp4) a.comp.fp4.scales else 0;
    if (n_idx != 0 and (comp == 0 or (a.comp == .fp4 and scales == 0))) return error.InvalidArgs;
    const blocks = a.window / 32 + (n_idx + 31) / 32;
    const groups = a.h / 16;
    const splits = @min(blocks, tri_attn.attn_splits);
    // Keep the same logical splits in both launch paths so the BF16 probability
    // rounding and the merge's accumulation order are independent of R.
    const split_hd512 = a.hd == 512 and n_idx >= 256;
    const have_parts = a.parts.pm != 0 and a.parts.pl != 0 and a.parts.po != 0;
    const direct_min = if (split_hd512 and have_parts) @as(usize, 256) else 128;
    const direct = splits == 1 or (a.rows * groups >= direct_min and blocks <= 16);
    // The cluster avoids the merge launch and scratch. Keep it opt-in while the
    // two-launch path has lower latency on the GB300 short-context measurements.
    const cluster = if (a.hd == 512 and a.h == 32 and a.rows <= 8 and n_idx == 512 and splits == 8)
        k.sparse_decode_rope_hd512_cluster
    else
        null;
    var merge = SparseMerge.init(a, cos, sin, splits, split_heads, true);
    if (!direct and cluster == null and !have_parts) return error.MissingAttentionParts;
    var args: cuda.Args = .{};
    args.add(SparseDecode{
        .q = a.q,
        .wsrc = a.wsrc,
        .comp = comp,
        .csc = scales,
        .idx = a.idx,
        .wbase = a.wbase orelse 0,
        .cbase = a.cbase orelse 0,
        .merge = merge,
        .n_idx = @intCast(n_idx),
        .ring_rows = @intCast(ring_rows),
        .window = @intCast(a.window),
        .scale = a.scale,
        .direct = @intFromBool(direct),
        .rope_pos = rope_pos,
    });
    const f = cluster orelse if (split_hd512 and !direct) k.sparse_decode_rope_hd512_split else k.sparse_decode_rope[@intFromBool(a.hd == 512)];
    try cuda.launch.launch(f, .{
        .grid = .{ .x = @intCast(a.rows), .y = @intCast(groups), .z = if (direct) 1 else @intCast(splits) },
        .block = .{ .x = 128 },
        .cluster = if (cluster != null) .{ .x = 1, .y = 1, .z = 8 } else null,
        .pdl = true,
    }, stream, &args);
    if (!direct and cluster == null) {
        merge.pos = rope_pos;
        try merge.launch(k, stream);
    }
}

const IndexScoreRows = extern struct {
    q: u64,
    k: u64,
    scales: u64,
    weights: u64,
    vis: u64,
    out: u64,
    tmax: u64,
    n: c_int,
    keys: c_int,
    base: u64,
};

pub fn nativeIndexEnabled() bool {
    const v = std.c.getenv("TF_DS_NATIVE_IDX") orelse return true;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}

pub fn indexScoreKernel(module: cuda.Module) !?cuda.Function {
    const f = try module.function("tf_dsv41_index_score_rows");
    return if (try f.attribute(.binary_version) == 103) f else null;
}

/// Score contiguous BF16 queries [rows,32,128] against BF16 or packed FP4 keys [n,128].
/// Output is FP32 [rows,n] or ordered int64 keys, with optional int64 maxima per 64-column tile.
pub fn indexScoreRows(f: cuda.Function, stream: cuda.Stream, q: u64, k: tri_index.IndexK, w: u64, vis: u64, n: usize, out: u64, keys: bool, tmax: ?u64, rows: usize) !void {
    return indexScoreLaunch(f, stream, q, k, w, vis, n, out, null, keys, tmax, rows, tri_index.tile);
}

/// Decode scores or ordered keys for 32x128 queries. Bases index into the key
/// pool per row; output columns and top-k keys remain relative to each row.
pub fn indexScoreDecode(kernels: *const Kernels, stream: cuda.Stream, q: u64, k: tri_index.IndexK, w: u64, vis: u64, n: usize, out: u64, base: ?u64, keys: bool, tmax: ?u64, rows: usize) !bool {
    const f = kernels.index_score_decode orelse return false;
    if (rows > 128) return false;
    // Around 1,024 wide CTAs, the narrow tile's smaller blocks keep more work resident.
    // Key maxima always cover the 64-column tiles consumed by Triton's selector.
    const narrow = tmax == null and rows >= 64 and n <= 1024 and rows * n >= 65536;
    try indexScoreLaunch(f[@intFromBool(narrow)], stream, q, k, w, vis, n, out, base, keys, tmax, rows, if (narrow) 32 else tri_index.tile);
    return true;
}

fn indexScoreLaunch(f: cuda.Function, stream: cuda.Stream, q: u64, k: tri_index.IndexK, w: u64, vis: u64, n: usize, out: u64, base: ?u64, keys: bool, tmax: ?u64, rows: usize, tile: usize) !void {
    comptime std.debug.assert(@sizeOf(IndexScoreRows) == 72);
    if (rows == 0 or n == 0) return;
    if (rows > 65535 or n > std.math.maxInt(c_int) or (!keys and tmax != null)) return error.InvalidArgs;
    var args: cuda.Args = .{};
    args.add(IndexScoreRows{
        .q = q,
        .k = switch (k) {
            .bf16 => |ptr| ptr,
            .fp4 => |fp4| fp4.codes,
        },
        .scales = if (k == .fp4) k.fp4.scales else 0,
        .weights = w,
        .vis = vis,
        .out = out,
        .tmax = tmax orelse 0,
        .n = @intCast(n),
        .keys = @intFromBool(keys),
        .base = base orelse 0,
    });
    try cuda.launch.launch(f, .{
        .grid = .{ .x = @intCast((n + tile - 1) / tile), .y = @intCast(rows) },
        .block = .{ .x = @intCast(tile * 4) },
        .pdl = true,
    }, stream, &args);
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

/// Project BF16 [rows, K] against the cached BF16 gate and route six of 384 experts.
/// The shared expert is the seventh slot. False leaves the caller to run its usual gate and route.
pub fn gateRoute(k: *const Kernels, stream: cuda.Stream, x: u64, ldx: usize, w_bf16: u64, bias: u64, topk: usize, scale: f32, shared_id: usize, pick: u64, wts: u64, rows: usize, kk: usize, ne: usize, slots: usize) !bool {
    const f = k.gate_route orelse return false;
    if (rows == 0 or rows > 128 or (kk != 2560 and kk != 5120) or ldx < kk or ldx > std.math.maxInt(c_int) or
        ldx % 16 != 0 or x % 32 != 0 or w_bf16 == 0 or w_bf16 % 32 != 0 or
        ne != 384 or topk != 6 or slots != 7 or shared_id > std.math.maxInt(c_int)) return false;
    var args: cuda.Args = .{};
    args.add(x);
    args.add(@as(c_int, @intCast(ldx)));
    args.add(w_bf16);
    args.add(@as(c_int, @intCast(rows)));
    args.add(@as(c_int, @intCast(kk)));
    args.add(bias);
    args.add(scale);
    args.add(@as(c_int, @intCast(shared_id)));
    args.add(pick);
    args.add(wts);
    try cuda.launch.launch(f, .{
        .grid = .{ .x = @intCast((rows + 15) / 16), .z = 8 },
        .block = .{ .x = 768 },
        .cluster = .{ .x = 1, .y = 1, .z = 8 },
        .pdl = true,
    }, stream, &args);
    return true;
}

/// Route from FP32 logits [R, NE] or ordered 256-column chunk sums [R, KC, NE].
/// Returns false for layouts that require the Triton fallback.
pub fn route(k: *const Kernels, stream: cuda.Stream, logits: u64, kc: usize, bias: u64, topk: usize, scale: f32, shared_id: usize, pick: u64, wts: u64, rows: usize, ne: usize, slots: usize) !bool {
    if (rows == 0 or (kc != 0 and kc != 20) or
        !((ne == 384 and topk == 6) or (ne == 128 and topk == 3)) or slots != topk + 1) return false;
    var args: cuda.Args = .{};
    args.add(logits);
    args.add(bias);
    args.add(scale);
    args.add(@as(c_int, @intCast(shared_id)));
    args.add(pick);
    args.add(wts);
    args.add(@as(c_int, @intCast(ne)));
    args.add(@as(c_int, @intCast(kc)));
    try cuda.launch.launch(k.route_rows, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 128 }, .pdl = true }, stream, &args);
    return true;
}

test "fp8 planSk targets GB300 152-SM saturation" {
    try std.testing.expectEqual(@as(u32, 8), planSk(5120, 1280)); // wq_a: 40*8 = 320 CTAs (capped at 8)
    try std.testing.expectEqual(@as(u32, 8), planSk(5120, 512)); // wkv: 16*8 = 128 CTAs (capped at 8)
    try std.testing.expectEqual(@as(u32, 2), planSk(1280, 16384)); // wq_b: 512*2 = 1024 CTAs (3.16 TB/s!)
    try std.testing.expectEqual(@as(u32, 6), planSk(4096, 5120)); // wo_b: 160*6 = 960 CTAs (2.65+ TB/s!)
    try std.testing.expectEqual(@as(u32, 1), planSk(5120, 64640)); // head: 2020 CTAs
}
