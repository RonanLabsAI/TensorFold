//! Official DeepSeek-V4.1 FP8 (E4M3 + 32x32 UE8M0) and BF16 dense linears (dsv41_fp8.cu).
//! Supports grouped decode (1..128 rows, up to 8 projections in one launch, optional fused RoPE on wq_b)
//! and prefill (>128 rows, fast FP8->BF16 dequant + cuBLAS BF16 GEMM).
const std = @import("std");
const cuda = @import("cuda");
const Config = @import("config.zig").Config;
const weights = @import("weights.zig");
const cublas = @import("cublas.zig");
const exl3_linear = @import("exl3_linear.zig");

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
    r1: cuda.Function,
    r2: cuda.Function,
    r4: cuda.Function,
    dequant: cuda.Function,
    prepare_mxfp8_group: cuda.Function,
    f16_to_bf16: cuda.Function,
    kv_norm_rope: cuda.Function,
    rope_heads: cuda.Function,
    router_gate: cuda.Function,

    pub fn load(d: *const cuda.Driver, fatbin: []const u8) !Kernels {
        var mod = try cuda.Module.load(d, fatbin);
        errdefer mod.unload();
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
            .r1 = try mod.function("tf_dsv41_fp8_glinear_r1"),
            .r2 = try mod.function("tf_dsv41_fp8_glinear_r2"),
            .r4 = try mod.function("tf_dsv41_fp8_glinear_r4"),
            .dequant = try mod.function("tf_dsv41_fp8_dequant_bf16"),
            .prepare_mxfp8_group = try mod.function("tf_dsv41_prepare_mxfp8_group"),
            .f16_to_bf16 = try mod.function("tf_dsv41_f16_to_bf16"),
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
        const variant: usize = if (l.k >= 5120 and l.n < 2048) 2 else if (l.k >= 4096 and l.n <= 1024) 1 else 0;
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
    if (rows < 12 or calls.len == 0 or calls.len > gmax or scratch == 0 or scratch % 16 != 0) return false;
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
        fn f(lay: weights.Layer, gate_elems: usize) usize {
            var tot: usize = 0;
            for ([_]weights.Linear{ lay.wq_a, lay.wkv, lay.wq_b, lay.wo_b }) |l| tot = align256(tot + linBytes(l));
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
    for (w.layers) |lay| total += blockBytes(lay, gate_elems);
    if (w.dspark) |ds| {
        total = align256(total + linBytes(ds.main_proj));
        for (ds.blocks) |lay| total += blockBytes(lay, 0);
    }
    if (total == 0) return 0;

    var buf = try cuda.DeviceBuffer.alloc(d, total);
    errdefer buf.free();
    var off: usize = 0;

    const fillLin = struct {
        fn f(kern: *const Kernels, st: cuda.Stream, base: u64, cursor: *usize, l: *weights.Linear, pad_after: bool) !void {
            if (!l.is_fp8 or l.suh == 0) return;
            const sz = @as(usize, l.n) * l.k * 2;
            const dst = base + cursor.*;
            try dequantBf16(kern, st, l.*, dst);
            l.bf16 = dst;
            cursor.* = if (pad_after) std.mem.alignForward(usize, cursor.* + sz, 256) else cursor.* + sz;
        }
    }.f;

    const fillBlock = struct {
        fn f(kern: *const Kernels, st: cuda.Stream, base: u64, cursor: *usize, lay: *weights.Layer, g_elems: usize) !void {
            try fillLin(kern, st, base, cursor, &lay.wq_a, true);
            try fillLin(kern, st, base, cursor, &lay.wkv, true);
            try fillLin(kern, st, base, cursor, &lay.wq_b, true);
            try fillLin(kern, st, base, cursor, &lay.wo_b, true);
            for (lay.wo_a[0..lay.groups]) |*wo| try fillLin(kern, st, base, cursor, wo, false);
            cursor.* = std.mem.alignForward(usize, cursor.*, 256);
            if (lay.idx_wq_b) |*l| try fillLin(kern, st, base, cursor, l, true);
            if (lay.engram_wkv) |*l| try fillLin(kern, st, base, cursor, l, true);
            if (lay.experts.mxfp4) |*mx| {
                try fillLin(kern, st, base, cursor, &mx.sh_w1, true);
                try fillLin(kern, st, base, cursor, &mx.sh_w3, true);
                try fillLin(kern, st, base, cursor, &mx.sh_w2, true);
            }
            if (g_elems > 0 and lay.gate_w != 0) {
                const dst = base + cursor.*;
                try f16ToBf16(kern, st, lay.gate_w, dst, g_elems);
                lay.gate_w_bf16 = dst;
                cursor.* = std.mem.alignForward(usize, cursor.* + g_elems * 2, 256);
            }
        }
    }.f;

    for (w.layers) |*lay| try fillBlock(k, stream, buf.ptr, &off, lay, gate_elems);
    if (w.dspark) |*ds| {
        try fillLin(k, stream, buf.ptr, &off, &ds.main_proj, true);
        for (ds.blocks) |*lay| try fillBlock(k, stream, buf.ptr, &off, lay, 0);
    }
    std.debug.assert(off == total);

    try w.buffers.append(w.gpa, buf);
    w.bytes += total;
    return total;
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
