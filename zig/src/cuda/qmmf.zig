//! The lane matmul (qmmf.cu) for FP4, FP8, FP8G and BF16 weights, with its kernel, tile and slices.
const std = @import("std");
const driver = @import("driver.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");

const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

pub const group = 64; // inputs a kernel stage reads
pub const fused_rows = 256; // rows from which a projection's K slices meet in one block (linear.py FUSED_ROWS)
const bn = 64;
const threads = 128; // WM 1 x WN 4 warps

/// The packed formats (qmmf.cu Mode): FP4 with e4m3 scales a 16, e4m3 with one scale or fp32 a 64, and bf16.
pub const Mode = enum(u3) { fp4 = 0, fp8 = 1, fp8g = 3, bf16 = 4 };

const modes = [_]Mode{ .fp4, .fp8, .fp8g, .bf16 };

fn modeIndex(mode: Mode) usize {
    return std.mem.indexOfScalar(Mode, &modes, mode).?;
}

/// The dynamic shared bytes of a BM-row tile (qmmf.cu Tile<MODE, BM, 64, 1, 4, 4>::SMEM).
pub fn sharedBytes(mode: Mode, bm: u32) u32 {
    const w: u32 = switch (mode) {
        .fp4 => bn * group / 2,
        .fp8, .fp8g => bn * group,
        .bf16 => bn * group * 2,
    };
    const s: u32 = if (mode == .fp4 or mode == .fp8g) bn * 4 else 0;
    const stage = (bm * group * 2 + w + s + 127) / 128 * 128;
    const partials = (bm / 16) * 2 * 4 * threads * 4;
    return @max(4 * stage, partials);
}

/// The sm_103 forms' stages (qmmf.cu qmmf_fast): 8 at the 16-row tile, 4 at 32 and 64 rows.
pub fn fastStages(bm: u32) u32 {
    return if (bm == 16) 8 else 4;
}

/// qmmf_fast's dynamic shared bytes (Tile<MODE, BM, 64, 1, 4, fastStages(BM)>::SMEM).
pub fn fastSharedBytes(mode: Mode, bm: u32) u32 {
    const w: u32 = switch (mode) {
        .fp4 => bn * group / 2,
        .fp8, .fp8g => bn * group,
        .bf16 => bn * group * 2,
    };
    const s: u32 = if (mode == .fp4 or mode == .fp8g) bn * 4 else 0;
    const stage = (bm * group * 2 + w + s + 127) / 128 * 128;
    const partials = (bm / 16) * 2 * 4 * threads * 4;
    return @max(fastStages(bm) * stage, partials);
}

/// qmmf_fast_g at the 16-row tile: 3 stages of 4 groups (one barrier a 4 groups, the same sums in the same order).
pub const g_groups = 4;
pub const g_stages = 3;

/// qmmf_fast_g's dynamic shared bytes at the 16-row tile (g_stages stages of g_groups groups, or the partials).
pub fn gSharedBytes(mode: Mode) u32 {
    const w: u32 = switch (mode) {
        .fp4 => bn * group / 2,
        .fp8, .fp8g => bn * group,
        .bf16 => bn * group * 2,
    };
    const s: u32 = if (mode == .fp4 or mode == .fp8g) bn * 4 else 0;
    const stage = (16 * group * 2 + w + s + 127) / 128 * 128;
    const partials = 2 * 4 * threads * 4;
    return @max(g_stages * g_groups * stage, partials);
}

/// Whether a call runs qmmf_fast_g: the 16-row unfused tile, and each K slice's groups a multiple of g_groups.
pub fn takesG(p: Plan, k: usize) bool {
    return p.bm == 16 and !p.fused and (k / group / p.sk) % g_groups == 0;
}

/// K slices for an (n, k) weight, from the shape alone so a row's bits never depend on the row count (qmm.split_k).
pub fn splitK(n: usize, k: usize) u32 {
    const tiles = (n + bn - 1) / bn;
    const groups = k / group;
    var sk: usize = 1;
    while (sk < 8 and tiles * sk < 192 and groups % (sk * 2) == 0 and groups / (sk * 2) >= 8) sk *= 2;
    return @intCast(sk);
}

/// The row tile: 16 or 32 rows, else 64-row tiles side by side (qmm.bucket).
pub fn bucket(m: usize) u32 {
    return if (m <= 16) 16 else if (m <= 32) 32 else 64;
}

/// A packed projection on the device: codes or words, scale tiles, the tensor scale, its shape, its input scale (act).
pub const Weight = struct { mode: Mode, codes: u64, scales: u64, scale: f32 = 1.0, n: u32, k: u32, npad: u32, act: f32 = 0 };

/// What one call launches, from the shapes alone: tile, slices, cluster or reduce (qmmf_cuda's choice).
pub const Plan = struct { bm: u32, sk: u32, fused: bool, cluster: bool, reduce: bool };

pub fn plan(m: usize, n: usize, k: usize, clusters: bool) Plan {
    const sk = splitK(n, k);
    const fused = sk > 1 and m >= fused_rows;
    const cluster = !fused and sk > 1 and sk <= 8 and clusters;
    return .{ .bm = if (fused) 64 else bucket(m), .sk = sk, .fused = fused, .cluster = cluster, .reduce = !fused and sk > 1 and !cluster };
}

/// qmmf.cu's instance names, per mode: row tiles 16, 32, 64 (each plain, then with a cluster), then the fused kernel.
fn symbol(
    comptime mode: Mode,
    comptime bm: u32,
    comptime cluster: bool,
    comptime fused: bool,
    comptime wide: bool,
) [:0]const u8 {
    const name = "_ZN7tf_qmmf11qmmf_kernelILi{d}ELi{d}ELi64ELi1ELi4ELi4ELb{d}ELb{d}ELb{d}" ++
        "EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii";
    const flags = .{ @intFromBool(wide), @intFromBool(cluster), @intFromBool(fused) };
    return std.fmt.comptimePrint(name, .{ @backingInt(mode), bm, flags[0], flags[1], flags[2] });
}

/// qmmf_fast_g's instance names at the 16-row tile: plain or with a cluster, bf16 or (FP4) fp32 out.
fn gSymbol(comptime mode: Mode, comptime cluster: bool, comptime wide: bool) [:0]const u8 {
    const name = "_ZN7tf_qmmf11qmmf_fast_gILi{d}ELi16ELi{d}ELi{d}ELb{d}ELb{d}EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii";
    return std.fmt.comptimePrint(name, .{ @backingInt(mode), g_stages, g_groups, @intFromBool(wide), @intFromBool(cluster) });
}

fn loadG(mod: Module, comptime mode: Mode, comptime wide: bool) ![2]Function {
    var set: [2]Function = undefined;
    inline for (.{ false, true }, 0..) |cl, ci| {
        const f = try mod.function(gSymbol(mode, cl, wide));
        const sass = try f.attribute(.binary_version);
        if (sass < 100 or sass > 109) return error.NotDatacenterBlackwell;
        try f.allowDynamicShared(gSharedBytes(mode));
        set[ci] = f;
    }
    return set;
}

/// qmmf_fast's instance names: the same tiles, slices and outputs as symbol(), its stages from the tile.
fn fastSymbol(comptime mode: Mode, comptime bm: u32, comptime cluster: bool, comptime fused: bool, comptime wide: bool) [:0]const u8 {
    const name = "_ZN7tf_qmmf9qmmf_fastILi{d}ELi{d}ELi{d}ELb{d}ELb{d}ELb{d}EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii";
    const flags = .{ @intFromBool(wide), @intFromBool(cluster), @intFromBool(fused) };
    return std.fmt.comptimePrint(name, .{ @backingInt(mode), bm, comptime fastStages(bm), flags[0], flags[1], flags[2] });
}

pub const reduce_symbols = [2][:0]const u8{
    "_ZN7tf_qmmf13reduce_kernelILb0EEEvPKfPvxif",
    "_ZN7tf_qmmf13reduce_kernelILb1EEEvPKfPvxif",
};
const row_tiles = [_]u32{ 16, 32, 64 };

/// What a call writes: bf16 rows, or the fp32 sums unrounded (FP4 only, a tensor-parallel rank's partial rows).
pub const Out = enum { bf16, f32 };

fn loadTiles(mod: Module, comptime mode: Mode, comptime wide: bool) ![7]Function {
    var set: [7]Function = undefined;
    inline for (row_tiles, 0..) |bm, ti| inline for (.{ false, true }, 0..) |cl, ci| {
        const f = try mod.function(symbol(mode, bm, cl, false, wide));
        try f.allowDynamicShared(sharedBytes(mode, bm));
        set[ti * 2 + ci] = f;
    };
    set[6] = try mod.function(symbol(mode, 64, false, true, wide));
    try set[6].allowDynamicShared(sharedBytes(mode, 64));
    return set;
}

fn loadFast(mod: Module, comptime mode: Mode, comptime wide: bool) ![7]Function {
    var set: [7]Function = undefined;
    inline for (row_tiles, 0..) |bm, ti| inline for (.{ false, true }, 0..) |cl, ci| {
        const f = try mod.function(fastSymbol(mode, bm, cl, false, wide));
        const sass = try f.attribute(.binary_version);
        if (sass < 100 or sass > 109) return error.NotDatacenterBlackwell;
        try f.allowDynamicShared(fastSharedBytes(mode, bm));
        set[ti * 2 + ci] = f;
    };
    set[6] = try mod.function(fastSymbol(mode, 64, false, true, wide));
    try set[6].allowDynamicShared(fastSharedBytes(mode, 64));
    return set;
}

/// The sm_103 forms of every tile (qmmf_fast): the e2m1 / e4m3 cvt and f32x2 fma of arch-specific images, deeper
/// stages at 16 rows; a call's tile, slices and sums are the plain kernels', so its bits are too.
pub const Fast = struct {
    fns: [modes.len][7]Function,
    fp4_f32: [7]Function,
    g: ?G = null, // qmmf_fast_g at the 16-row tile when the image has it (TF_QMMF_G)

    /// qmmf_fast_g per mode (plain, with a cluster) and FP4's fp32 form.
    pub const G = struct { fns: [modes.len][2]Function, fp4_f32: [2]Function };

    fn resolve(mod: Module) !Fast {
        var f: Fast = .{ .fns = undefined, .fp4_f32 = try loadFast(mod, .fp4, true) };
        inline for (modes, 0..) |mode, mi| f.fns[mi] = try loadFast(mod, mode, false);
        if (gEnabled()) f.g = resolveG(mod) catch null;
        return f;
    }

    fn resolveG(mod: Module) !G {
        var g: G = .{ .fns = undefined, .fp4_f32 = try loadG(mod, .fp4, true) };
        inline for (modes, 0..) |mode, mi| g.fns[mi] = try loadG(mod, mode, false);
        return g;
    }
};

/// TF_QMMF_G=0 keeps the 16-row tile at one group a stage; unset or anything else lets it stage 4 (the same bits).
pub fn gEnabled() bool {
    const v = std.c.getenv("TF_QMMF_G") orelse return true;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}

/// TF_SM103_QMMF=0 keeps the plain lane and prompt kernels on every GPU; unset or anything else lets sm_103 use the
/// fast forms (qmmf_fast here, prompt_fast in nvfp4.zig).
pub fn sm103Enabled() bool {
    const v = std.c.getenv("TF_SM103_QMMF") orelse return true;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}

pub const Lane = struct {
    mod: Module,
    fns: [modes.len][7]Function, // per mode: lane16, lane16c, lane32, lane32c, lane64, lane64c, fused
    fp4_f32: [7]Function, // FP4's tiles writing fp32
    reduce: [2]Function, // by Out
    clusters: bool, // sm_90 on: slices meet in a cluster's shared memory
    fast: ?Fast = null, // the sm_103 forms, when the image has them for this GPU (TF_SM103_QMMF)

    pub fn load(d: *const Driver, capability_major: u32) !Lane {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.qmmf);
        errdefer mod.unload();
        var l: Lane = .{
            .mod = mod,
            .fns = undefined,
            .fp4_f32 = try loadTiles(mod, .fp4, true),
            .reduce = undefined,
            .clusters = capability_major >= 9,
        };
        inline for (modes, 0..) |mode, mi| l.fns[mi] = try loadTiles(mod, mode, false);
        for (&l.reduce, reduce_symbols) |*f, name| f.* = try mod.function(name);
        if (sm103Enabled()) l.fast = Fast.resolve(mod) catch null;
        return l;
    }

    pub fn unload(l: *Lane) void {
        l.mod.unload();
    }

    /// Slice partials a call needs (fp32 [sk][m][n]) when it reduces them, else 0.
    pub fn partBytes(l: Lane, m: usize, w: Weight) usize {
        const p = plan(m, w.n, w.k, l.clusters);
        return if (p.reduce) @as(usize, p.sk) * m * w.n * 4 else 0;
    }

    /// y [m, n] bf16 = x [m, k] bf16 (rows `ldx` apart) times the weight, fp32 sums; `part` holds partBytes.
    pub fn matmul(l: Lane, s: Stream, x: u64, ldx: usize, m: usize, w: Weight, y: u64, part: u64) !void {
        return l.matmulOut(s, x, ldx, m, w, y, .bf16, part);
    }

    /// matmul() writing y as `out` says: bf16, or fp32 (FP4 only).
    pub fn matmulOut(l: Lane, s: Stream, x: u64, ldx: usize, m: usize, w: Weight, y: u64, out: Out, part: u64) !void {
        if (out == .f32 and w.mode != .fp4) return error.EpilogueNotBuilt;
        const p = plan(m, w.n, w.k, l.clusters);
        const set = if (l.fast) |f| (if (out == .f32) f.fp4_f32 else f.fns[modeIndex(w.mode)]) else if (out == .f32) l.fp4_f32 else l.fns[modeIndex(w.mode)];
        const ti: usize = if (p.bm == 16) 0 else if (p.bm == 32) 1 else 2;
        // qmmf_fast_g where it applies: the same tile, slices and sums, 4 groups a stage
        const g: ?Fast.G = if (l.fast) |fast| (if (takesG(p, w.k)) fast.g else null) else null;
        const f = if (g) |gs| (if (out == .f32) gs.fp4_f32 else gs.fns[modeIndex(w.mode)])[@intFromBool(p.cluster)] else if (p.fused) set[6] else set[ti * 2 + @intFromBool(p.cluster)];
        const rows_t = (m + p.bm - 1) / p.bm;
        const band = @max(1, @min(rows_t, (12 << 20) / (@as(usize, p.bm) * w.k * 2)));
        var args: launch_.Args = .{};
        args.add(x);
        args.add(w.codes);
        args.add(w.scales);
        args.add(w.scale);
        args.add(y);
        args.add(if (p.reduce) part else @as(u64, 0));
        args.add(@as(i32, @intCast(m)));
        args.add(@as(i32, @intCast(w.n)));
        args.add(@as(i32, @intCast(w.k)));
        args.add(@as(i32, @intCast(p.sk)));
        args.add(@as(i32, @intCast(w.npad)));
        args.add(@as(i32, @intCast(if (m == 1) w.k else ldx)));
        args.add(@as(i32, @intCast(band)));
        try launch_.launch(f, .{
            .grid = .{ .x = @intCast(rows_t * ((w.n + bn - 1) / bn)), .y = 1, .z = if (p.fused) 1 else p.sk },
            .block = .{ .x = threads, .y = 1, .z = 1 },
            .shared = if (g != null) gSharedBytes(w.mode) else if (l.fast != null) fastSharedBytes(w.mode, p.bm) else sharedBytes(w.mode, p.bm),
            .cluster = if (p.cluster) .{ .x = 1, .y = 1, .z = p.sk } else null,
        }, s, &args);
        if (p.reduce) {
            const total: usize = m * w.n;
            var r: launch_.Args = .{};
            r.add(part);
            r.add(y);
            r.add(@as(i64, @intCast(total)));
            r.add(@as(i32, @intCast(p.sk)));
            r.add(w.scale);
            try launch_.launch(l.reduce[@backingInt(out)], .{
                .grid = .{ .x = @intCast((total + 255) / 256), .y = 1, .z = 1 },
                .block = .{ .x = 256, .y = 1, .z = 1 },
            }, s, &r);
        }
    }
};

/// bf16 [n, k] in the BF16 mode's order [npad/64][k/64][8][4][32][4]: n8 tile, k16 step, lane, b0 then b1 halves.
pub fn packBf16(out: []u16, w: []const u16, n: usize, k: usize) void {
    const npad = (n + 127) / 128 * 128;
    std.debug.assert(out.len == npad * k and w.len == n * k and k % group == 0);
    for (out, 0..) |*o, i| {
        const e = i % 4;
        const lane = (i / 4) % 32;
        const kt = (i / 128) % 4;
        const jj = (i / 512) % 8;
        const tg = i / 4096;
        const row = (tg / (k / group)) * 64 + jj * 8 + lane / 4;
        const col = (tg % (k / group)) * group + kt * 16 + 2 * (lane % 4) + (e & 1) + 8 * (e >> 1);
        o.* = if (row < n) w[row * k + col] else 0;
    }
}

test "bf16 packing puts each lane's b0 and b1 pairs where the m16n8k16 B fragment reads them" {
    const gpa = std.testing.allocator;
    const n = 70;
    const k = 128;
    const w = try gpa.alloc(u16, n * k);
    defer gpa.free(w);
    for (w, 0..) |*x, i| x.* = @truncate(i * 7 + 3);
    const out = try gpa.alloc(u16, 128 * k);
    defer gpa.free(out);
    packBf16(out, w, n, k);
    // tile 0, group 1, n8 tile 5, k16 step 2, lane 13: row 40 + 3 = 43, k0 = 64 + 32 + 2 * 1 = 98
    const at = (((1 * 8 + 5) * 4 + 2) * 32 + 13) * 4;
    try std.testing.expectEqualSlices(u16, &.{ w[43 * k + 98], w[43 * k + 99], w[43 * k + 106], w[43 * k + 107] }, out[at..][0..4]);
    try std.testing.expectEqual(w[63 * k + 6], out[(((0 * 8 + 7) * 4 + 0) * 32 + 31) * 4]); // row 56 + 7 = 63
    try std.testing.expectEqual(@as(u16, 0), out[(((2 * 8 + 1) * 4 + 0) * 32 + 31) * 4]); // row 64 + 8 + 7: padding
}

test "tile shared bytes, slices and row tiles as the Python host picks them" {
    try std.testing.expectEqual(@as(u32, 25600), sharedBytes(.fp8g, 16));
    try std.testing.expectEqual(@as(u32, 33792), sharedBytes(.fp8g, 32));
    try std.testing.expectEqual(@as(u32, 50176), sharedBytes(.fp8g, 64));
    try std.testing.expectEqual(@as(u32, 17408), sharedBytes(.fp4, 16));
    try std.testing.expectEqual(@as(u32, 25600), sharedBytes(.fp4, 32));
    try std.testing.expectEqual(@as(u32, 41984), sharedBytes(.fp4, 64));
    try std.testing.expectEqual(@as(u32, 24576), sharedBytes(.fp8, 16)); // no scale tile: 4 x (2048 + 4096)
    try std.testing.expectEqual(@as(u32, 40960), sharedBytes(.bf16, 16)); // 4 x (2048 + 8192)
    try std.testing.expectEqual(@as(u32, 65536), sharedBytes(.bf16, 64));
    try std.testing.expectEqual(@as(u32, 2), splitK(7168, 2560)); // values from qmm.split_k itself
    try std.testing.expectEqual(@as(u32, 8), splitK(2560, 6144));
    try std.testing.expectEqual(@as(u32, 4), splitK(512, 2560));
    try std.testing.expectEqual(@as(u32, 1), splitK(2560, 512));
    try std.testing.expectEqual(@as(u32, 1), splitK(32768, 2560));
    try std.testing.expectEqual(@as(u32, 16), bucket(1));
    try std.testing.expectEqual(@as(u32, 32), bucket(17));
    try std.testing.expectEqual(@as(u32, 64), bucket(300));
    const p = plan(300, 2560, 6144, true);
    try std.testing.expect(p.fused and p.bm == 64 and !p.cluster and !p.reduce);
    const q = plan(3, 2560, 6144, true);
    try std.testing.expect(!q.fused and q.cluster and q.bm == 16 and q.sk == 8);
    const r = plan(3, 2560, 6144, false);
    try std.testing.expect(r.reduce and !r.cluster);
}

test "the sm_103 forms' stages, shared bytes and names" {
    try std.testing.expectEqual(@as(u32, 8 * 6144), fastSharedBytes(.fp8, 16)); // 8 x (2048 + 4096)
    try std.testing.expectEqual(@as(u32, 4 * 10496), fastSharedBytes(.fp4, 64)); // 4 x (8192 + 2048 + 256)
    try std.testing.expectEqual(sharedBytes(.fp8g, 32), fastSharedBytes(.fp8g, 32)); // 4 stages either way
    try std.testing.expectEqualStrings(
        "_ZN7tf_qmmf9qmmf_fastILi1ELi16ELi8ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
        fastSymbol(.fp8, 16, true, false, false),
    );
    try std.testing.expectEqualStrings(
        "_ZN7tf_qmmf9qmmf_fastILi0ELi64ELi4ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
        fastSymbol(.fp4, 64, false, true, true),
    );
}

test "qmmf_fast_g's names, shared bytes and the calls it takes" {
    try std.testing.expectEqualStrings(
        "_ZN7tf_qmmf11qmmf_fast_gILi0ELi16ELi3ELi4ELb1ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
        gSymbol(.fp4, true, true),
    );
    try std.testing.expectEqualStrings(
        "_ZN7tf_qmmf11qmmf_fast_gILi1ELi16ELi3ELi4ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
        gSymbol(.fp8, false, false),
    );
    try std.testing.expectEqual(@as(u32, 12 * 4352), gSharedBytes(.fp4)); // 3 x 4 x (2048 + 2048 + 256)
    try std.testing.expectEqual(@as(u32, 12 * 6144), gSharedBytes(.fp8));
    try std.testing.expectEqual(@as(u32, 12 * 10240), gSharedBytes(.bf16));
    // Nemotron's out_proj at one row: 4 slices of 32 groups; GLM's q_a (8 slices of 8 groups) and lm_head too
    try std.testing.expect(takesG(plan(1, 4096, 8192, true), 8192));
    try std.testing.expect(takesG(plan(1, 1536, 4096, true), 4096));
    try std.testing.expect(takesG(plan(16, 131072, 4096, true), 4096));
    try std.testing.expect(!takesG(plan(17, 4096, 8192, true), 8192)); // a 32-row tile
    try std.testing.expect(!takesG(plan(300, 2560, 6144, true), 6144)); // fused
    try std.testing.expect(!takesG(plan(1, 512, 2560, true), 2560)); // 4 slices of 10 groups
}

test "instance names are qmmf.cu's" {
    try std.testing.expectEqualStrings(
        "_ZN7tf_qmmf11qmmf_kernelILi3ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
        symbol(.fp8g, 16, true, false, false),
    );
    try std.testing.expectEqualStrings(
        "_ZN7tf_qmmf11qmmf_kernelILi0ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
        symbol(.fp4, 64, false, true, false),
    );
    try std.testing.expectEqualStrings(
        "_ZN7tf_qmmf11qmmf_kernelILi0ELi32ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
        symbol(.fp4, 32, true, false, true),
    );
}
