//! Official DeepSeek-V4.1 MXFP4 routed experts + FP8 shared expert (dsv41_mxfp4_experts.cu).
//! Deterministic, CUDA-graph capturable, zero weight repacking.
const std = @import("std");
const cuda = @import("cuda");
const weights = @import("weights.zig");
const cublas = @import("cublas.zig");
const fp8_linear = @import("fp8_linear.zig");
const exl3_linear = @import("exl3_linear.zig");

pub const bn = 64; // output columns per CTA for prefill MMA & shared_fp8_gu (4 warps x 16 cols)
pub const bn_dec = 32; // output columns per CTA for decode BN=32 HALF_M FP32 MMA (4 warps x 8 cols: 42/72 regs!)

pub const Kernels = struct {
    module: cuda.Module,
    group_decode: cuda.Function,
    group_decode_split: cuda.Function,
    group_count: cuda.Function,
    group_prefix: cuda.Function,
    group_prefix_split: cuda.Function,
    group_place: cuda.Function,
    gu_m8: cuda.Function,
    dn_m8: cuda.Function,
    dn_m8_n4: cuda.Function,
    gu_m16: cuda.Function,
    dn_m16: cuda.Function,
    gu_m8_split: cuda.Function,
    dn_m8_split: cuda.Function,
    gu_m16_split: cuda.Function,
    dn_m16_split: cuda.Function,
    gu_r2_split: cuda.Function,
    dn_r2_split: cuda.Function,
    gu_r1: cuda.Function,
    gu_r2: cuda.Function,
    dn_r1: cuda.Function,
    dn_r2: cuda.Function,
    sh_gu_m8: cuda.Function,
    sh_gu_r1: cuda.Function,
    sh_gu_r2: cuda.Function,
    sh_gu_r4: cuda.Function,
    combine: cuda.Function,
    swiglu_bf16: cuda.Function,
    // swap-AB decode kernels (bit-identical outputs; TF_DS_MXFP4_SC=0 keeps gu/dn_m8/m16 and their split forms)
    gu_sc1: cuda.Function,
    gu_sc2: cuda.Function,
    dn_sc1: cuda.Function,
    dn_sc2: cuda.Function,
    gu_sc1_split: cuda.Function,
    gu_sc2_split: cuda.Function,
    dn_sc1_split: cuda.Function,
    dn_sc2_split: cuda.Function,
    // V12 token-tile swap-AB kernels (bit-identical outputs; TF_DS_MXFP4_V12=0 keeps the V11 swap-AB dispatch)
    gu_tk: cuda.Function,
    dn_tk: cuda.Function,
    gu_tk_split: cuda.Function,
    dn_tk_split: cuda.Function,
    // V13 low-R (R <= 8) kernels (bit-identical outputs; TF_DS_MXFP4_V13=0 keeps the V12 dispatch)
    gu_lo4: cuda.Function,
    gu_lo3: cuda.Function,
    dn_lo: cuda.Function,
    gu_lo_split: cuda.Function,
    dn_lo_split: cuda.Function,
    // V14 Grace-split gate/up at R > 64 (bit-identical outputs; TF_DS_MXFP4_V14=0 keeps gu_tk_split)
    gu_tl_split: cuda.Function,
    // V15 split token-tile / low-R kernels with the Grace/HBM CTA interleave (bit-identical outputs;
    // TF_DS_MXFP4_V15=0 keeps the V14 grid mapping and gu_tl_split)
    gu_tk_split15: cuda.Function,
    dn_tk_split15: cuda.Function,
    gu_lo_split15: cuda.Function,
    dn_lo_split15: cuda.Function,
    // V16 kernels with sm_103a's scaled E2M1 -> BF16 conversion and multi-tile down CTAs (bit-identical outputs;
    // TF_DS_MXFP4_V16=0 keeps the V15 dispatch)
    gu_tk16: cuda.Function,
    gu_tk16s4: cuda.Function,
    dn_tk16: cuda.Function,
    gu_tk_split16: cuda.Function,
    dn_tk_split16: cuda.Function,
    gu_lo4_16: cuda.Function,
    gu_lo3_16: cuda.Function,
    dn_lo16: cuda.Function,
    gu_lo_split16: cuda.Function,
    dn_lo_split16: cuda.Function,
    count: cuda.Function,
    // TF_DS_HOT_SWAP variants of the split grouping and the combine (weights.HotSwap)
    group_decode_split_hot: cuda.Function,
    group_prefix_split_hot: cuda.Function,
    combine_hot: cuda.Function,
    // TF_DS_MXFP4_TC=1: tcgen05 block-scaled MXFP4 x E4M3 decode kernels by rows (<= 8, 16, 32, 64, 128)
    tc_quant: cuda.Function,
    tc_gu: [5]cuda.Function,
    tc_dn: [5]cuda.Function,
    sc: bool,
    v12: bool,
    v13: bool,
    v14: bool,
    v15: bool,
    v16: bool,
    mxfp8_sh: bool,
    tc: bool,

    pub fn load(d: *const cuda.Driver, fatbin: []const u8) !Kernels {
        var mod = try cuda.Module.load(d, fatbin);
        errdefer mod.unload();
        var k: Kernels = .{
            .module = mod,
            .group_decode = try mod.function("tf_dsv41_mxfp4_group_decode"),
            .group_decode_split = try mod.function("tf_dsv41_mxfp4_group_decode_split"),
            .group_count = try mod.function("tf_dsv41_mxfp4_group_count"),
            .group_prefix = try mod.function("tf_dsv41_mxfp4_group_prefix"),
            .group_prefix_split = try mod.function("tf_dsv41_mxfp4_group_prefix_split"),
            .group_place = try mod.function("tf_dsv41_mxfp4_group_place"),
            .gu_m8 = try mod.function("tf_dsv41_mxfp4_gu_m8"),
            .dn_m8 = try mod.function("tf_dsv41_mxfp4_dn_m8"),
            .dn_m8_n4 = try mod.function("tf_dsv41_mxfp4_dn_m8_n4"),
            .gu_m16 = try mod.function("tf_dsv41_mxfp4_gu_m16"),
            .dn_m16 = try mod.function("tf_dsv41_mxfp4_dn_m16"),
            .gu_m8_split = try mod.function("tf_dsv41_mxfp4_gu_m8_split"),
            .dn_m8_split = try mod.function("tf_dsv41_mxfp4_dn_m8_split"),
            .gu_m16_split = try mod.function("tf_dsv41_mxfp4_gu_m16_split"),
            .dn_m16_split = try mod.function("tf_dsv41_mxfp4_dn_m16_split"),
            .gu_r2_split = try mod.function("tf_dsv41_mxfp4_gu_r2_split"),
            .dn_r2_split = try mod.function("tf_dsv41_mxfp4_dn_r2_split"),
            .gu_r1 = try mod.function("tf_dsv41_mxfp4_gu_r1"),
            .gu_r2 = try mod.function("tf_dsv41_mxfp4_gu_r2"),
            .dn_r1 = try mod.function("tf_dsv41_mxfp4_dn_r1"),
            .dn_r2 = try mod.function("tf_dsv41_mxfp4_dn_r2"),
            .sh_gu_m8 = try mod.function("tf_dsv41_shared_fp8_gu_m8"),
            .sh_gu_r1 = try mod.function("tf_dsv41_shared_fp8_gu_r1"),
            .sh_gu_r2 = try mod.function("tf_dsv41_shared_fp8_gu_r2"),
            .sh_gu_r4 = try mod.function("tf_dsv41_shared_fp8_gu_r4"),
            .combine = try mod.function("tf_dsv41_mxfp4_combine"),
            .swiglu_bf16 = try mod.function("tf_dsv41_swiglu_bf16"),
            .gu_sc1 = try mod.function("tf_dsv41_mxfp4_gu_sc1"),
            .gu_sc2 = try mod.function("tf_dsv41_mxfp4_gu_sc2"),
            .dn_sc1 = try mod.function("tf_dsv41_mxfp4_dn_sc1"),
            .dn_sc2 = try mod.function("tf_dsv41_mxfp4_dn_sc2"),
            .gu_sc1_split = try mod.function("tf_dsv41_mxfp4_gu_sc1_split"),
            .gu_sc2_split = try mod.function("tf_dsv41_mxfp4_gu_sc2_split"),
            .dn_sc1_split = try mod.function("tf_dsv41_mxfp4_dn_sc1_split"),
            .dn_sc2_split = try mod.function("tf_dsv41_mxfp4_dn_sc2_split"),
            .gu_tk = try mod.function("tf_dsv41_mxfp4_gu_tk"),
            .dn_tk = try mod.function("tf_dsv41_mxfp4_dn_tk"),
            .gu_tk_split = try mod.function("tf_dsv41_mxfp4_gu_tk_split"),
            .dn_tk_split = try mod.function("tf_dsv41_mxfp4_dn_tk_split"),
            .gu_lo4 = try mod.function("tf_dsv41_mxfp4_gu_lo4"),
            .gu_lo3 = try mod.function("tf_dsv41_mxfp4_gu_lo3"),
            .dn_lo = try mod.function("tf_dsv41_mxfp4_dn_lo"),
            .gu_lo_split = try mod.function("tf_dsv41_mxfp4_gu_lo_split"),
            .dn_lo_split = try mod.function("tf_dsv41_mxfp4_dn_lo_split"),
            .gu_tl_split = try mod.function("tf_dsv41_mxfp4_gu_tl_split"),
            .gu_tk_split15 = try mod.function("tf_dsv41_mxfp4_gu_tk_split15"),
            .dn_tk_split15 = try mod.function("tf_dsv41_mxfp4_dn_tk_split15"),
            .gu_lo_split15 = try mod.function("tf_dsv41_mxfp4_gu_lo_split15"),
            .dn_lo_split15 = try mod.function("tf_dsv41_mxfp4_dn_lo_split15"),
            .gu_tk16 = try mod.function("tf_dsv41_mxfp4_gu_tk16"),
            .gu_tk16s4 = try mod.function("tf_dsv41_mxfp4_gu_tk16s4"),
            .dn_tk16 = try mod.function("tf_dsv41_mxfp4_dn_tk16"),
            .gu_tk_split16 = try mod.function("tf_dsv41_mxfp4_gu_tk_split16"),
            .dn_tk_split16 = try mod.function("tf_dsv41_mxfp4_dn_tk_split16"),
            .gu_lo4_16 = try mod.function("tf_dsv41_mxfp4_gu_lo4_16"),
            .gu_lo3_16 = try mod.function("tf_dsv41_mxfp4_gu_lo3_16"),
            .dn_lo16 = try mod.function("tf_dsv41_mxfp4_dn_lo16"),
            .gu_lo_split16 = try mod.function("tf_dsv41_mxfp4_gu_lo_split16"),
            .dn_lo_split16 = try mod.function("tf_dsv41_mxfp4_dn_lo_split16"),
            .count = try mod.function("tf_dsv41_mxfp4_count"),
            .group_decode_split_hot = try mod.function("tf_dsv41_mxfp4_group_decode_split_hot"),
            .group_prefix_split_hot = try mod.function("tf_dsv41_mxfp4_group_prefix_split_hot"),
            .combine_hot = try mod.function("tf_dsv41_mxfp4_combine_hot"),
            .tc_quant = try mod.function("tf_dsv41_mxfp4_tc_quant"),
            .tc_gu = .{ try mod.function("tf_dsv41_mxfp4_tc_gu8"), try mod.function("tf_dsv41_mxfp4_tc_gu16"), try mod.function("tf_dsv41_mxfp4_tc_gu32"), try mod.function("tf_dsv41_mxfp4_tc_gu64"), try mod.function("tf_dsv41_mxfp4_tc_gu128") },
            .tc_dn = .{ try mod.function("tf_dsv41_mxfp4_tc_dn8"), try mod.function("tf_dsv41_mxfp4_tc_dn16"), try mod.function("tf_dsv41_mxfp4_tc_dn32"), try mod.function("tf_dsv41_mxfp4_tc_dn64"), try mod.function("tf_dsv41_mxfp4_tc_dn128") },
            .sc = scEnabled(),
            .v12 = v12Enabled(),
            .v13 = false,
            .v14 = false,
            .v15 = false,
            .v16 = false,
            .mxfp8_sh = mxfp8ShEnabled(),
            .tc = false,
        };
        k.enableLo();
        k.enableTl();
        k.enableV15();
        k.enableV16(d);
        k.enableTc(d);
        return k;
    }

    /// TF_DS_MXFP4_V13 (default on): opts the low-R gate/up kernels into their dynamic SMEM and turns them on.
    fn enableLo(k: *Kernels) void {
        if (!v13Enabled()) return;
        k.gu_lo4.allowDynamicShared(loSmem(4)) catch return;
        k.gu_lo3.allowDynamicShared(loSmem(3)) catch return;
        k.gu_lo_split.allowDynamicShared(loSmem(lo_gu_split_st)) catch return;
        k.v13 = true;
    }

    /// TF_DS_MXFP4_V14 (default on): opts the V14 split gate/up kernel into its dynamic SMEM and turns it on.
    fn enableTl(k: *Kernels) void {
        if (!v14Enabled()) return;
        k.gu_tl_split.allowDynamicShared(loSmem(lo_gu_split_st)) catch return;
        k.v14 = true;
    }

    /// TF_DS_MXFP4_V15 (default on): opts the V15 low-R split gate/up kernel into its dynamic SMEM and turns V15 on.
    fn enableV15(k: *Kernels) void {
        if (!v15Enabled()) return;
        k.gu_lo_split15.allowDynamicShared(loSmem(lo_gu_split_st)) catch return;
        k.v15 = true;
    }

    /// TF_DS_MXFP4_V16 (default on) on an image with the scaled E2M1 conversion (sm_103a): opts the V16 low-R gate/up
    /// kernels into their dynamic SMEM and turns V16 on.
    fn enableV16(k: *Kernels, d: *const cuda.Driver) void {
        if (!v16Enabled()) return;
        const g = k.module.global("tf_dsv41_mxfp4_v16_ok") catch return;
        var ok: c_int = 0;
        d.check(d.api.cuMemcpyDtoH_v2(@ptrCast(&ok), g.ptr, @sizeOf(c_int)), "cuMemcpyDtoH") catch return;
        if (ok != 1) return;
        k.gu_lo4_16.allowDynamicShared(loSmem(4)) catch return;
        k.gu_lo3_16.allowDynamicShared(loSmem(3)) catch return;
        k.gu_lo_split16.allowDynamicShared(loSmem(lo_gu_split_st)) catch return;
        k.v16 = true;
    }

    /// TF_DS_MXFP4_TC=1 on a tcgen05 image (sm_100a / sm_103a): opts the TC kernels into their SMEM and turns them on.
    pub fn enableTc(k: *Kernels, d: *const cuda.Driver) void {
        if (!tcRequested()) return;
        const g = k.module.global("tf_dsv41_mxfp4_tc_ok") catch return;
        var ok: c_int = 0;
        d.check(d.api.cuMemcpyDtoH_v2(@ptrCast(&ok), g.ptr, @sizeOf(c_int)), "cuMemcpyDtoH") catch return;
        if (ok != 1) {
            std.log.warn("dsv41: TF_DS_MXFP4_TC=1 needs an sm_100a / sm_103a kernel image: keeping the swap-AB kernels", .{});
            return;
        }
        for (k.tc_gu) |f| f.allowDynamicShared(tcSmem(128)) catch return;
        for (k.tc_dn) |f| f.allowDynamicShared(tcSmem(128)) catch return;
        k.tc = true;
        std.log.info("dsv41: MXFP4 routed decode on tcgen05 block-scaled tensor cores (E4M3 activations)", .{});
    }

    pub fn unload(k: *Kernels) void {
        k.module.unload();
        k.* = undefined;
    }
};

/// One warning when TF_DS_MXFP8_SH=1's MXFP8 shared expert falls back to the FP8 kernels.
var mxfp8_sh_warned: bool = false;

/// Set while prompt() runs a prefill chunk through decode(): TF_DS_DUMP_EXPERT_COUNTS counts decode launches only.
var in_prompt: bool = false;

/// TF_DS_MXFP4_TC=1 asks for the tcgen05 decode kernels (default off: slower than swap-AB on GB300, and E4M3
/// activations change the numerics).
fn tcRequested() bool {
    const v = std.c.getenv("TF_DS_MXFP4_TC") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

/// dsv41_tc::smem_bytes(nmax): header, 3 A tiles with scale atoms, the token ring (8 / 6 / 4 deep) with atoms.
fn tcSmem(nmax: u32) u32 {
    const nbr: u32 = if (nmax <= 32) 8 else if (nmax <= 64) 6 else 4;
    return 1024 + 3 * (16384 + 512) + nbr * (nmax * 128 + 512);
}

/// The TC kernels' tiling: K stages of 128, 64-column gate/up and 128-column down tiles, 256-element quant blocks.
fn tcFits(k: *const Kernels, d: usize, i: usize) bool {
    return k.tc and d % 256 == 0 and i % 128 == 0 and d % 128 == 0;
}

/// TF_DS_MXFP4_SC=0 turns the swap-AB decode kernels off (default on).
fn scEnabled() bool {
    const v = std.c.getenv("TF_DS_MXFP4_SC") orelse return true;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}

/// The swap-AB kernels' tiling: 16-column warps in 64-column CTAs (R > 8) and K in 128-element chunks.
fn scFits(k: *const Kernels, d: usize, i: usize) bool {
    return k.sc and d % 64 == 0 and i % 64 == 0 and d % 128 == 0 and i % 128 == 0;
}

/// TF_DS_MXFP4_V12=0 turns the V12 token-tile swap-AB kernels off (default on; needs the swap-AB kernels).
fn v12Enabled() bool {
    const v = std.c.getenv("TF_DS_MXFP4_V12") orelse return true;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}

/// The V12 kernels add 4-chunk gate/up scale blocks (D / 32 a multiple of 16 bytes) and a per-warp down scale
/// block of at most 72 bytes a row (I <= 2304) to the swap-AB tiling.
fn tkFits(k: *const Kernels, d: usize, i: usize) bool {
    return k.v12 and scFits(k, d, i) and d % 512 == 0 and i / 32 <= tk_dn_kg;
}

/// TF_DS_MXFP8_SH=1 runs the shared expert on cuBLASLt MXFP8 under TF_DS_DENSE_MXFP8=1 at R >= bf16_min_m when the
/// layer has no BF16 cache (default off: the shared expert overlaps the routed experts on the side stream, live TP=1
/// C4-C16 tok/s is unchanged within noise, and its numerics would then differ between R < 12 and R >= 12 rounds).
fn mxfp8ShEnabled() bool {
    const v = std.c.getenv("TF_DS_MXFP8_SH") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

/// TF_DS_MXFP4_V13=0 turns the V13 low-R kernels off (default on; needs the swap-AB kernels).
fn v13Enabled() bool {
    const v = std.c.getenv("TF_DS_MXFP4_V13") orelse return true;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}

/// The V13 low-R kernels: R <= 8 (one 8-token tile an expert), 32-column CTAs, and a 16-row scale block of at most
/// LO_KG uint4 (D, I <= 5120), on top of the swap-AB tiling.
fn loFits(k: *const Kernels, r: usize, d: usize, i: usize) bool {
    return k.v13 and r <= 8 and scFits(k, d, i) and d <= 32 * lo_kg and i <= 32 * lo_kg;
}

/// TF_DS_MXFP4_V14=0 turns the V14 split gate/up kernel off (default on; needs the V12 token-tile kernels).
fn v14Enabled() bool {
    const v = std.c.getenv("TF_DS_MXFP4_V14") orelse return true;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}

/// V14: on Grace-split TP=1, R > 64 HBM work tiles run gu_lo_split's 32-column CTA (V12 tiles and lo's scale block).
/// V15 keeps gu_tk_split's 64-column HBM tiles: with the Grace/HBM interleave they beat gu_tl_split at every R.
fn tlFits(k: *const Kernels, r: usize, d: usize, i: usize) bool {
    return k.v14 and !k.v15 and r > 64 and tkFits(k, d, i) and d <= 32 * lo_kg;
}

/// TF_DS_MXFP4_V15=0 keeps the V14 Grace-split CTA mapping (default on): the split token-tile and low-R kernels map
/// their CTAs by linear launch index with the Grace C2C units interleaved among the HBM units (bit-identical outputs).
fn v15Enabled() bool {
    const v = std.c.getenv("TF_DS_MXFP4_V15") orelse return true;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}

/// TF_DS_MXFP4_V16=0 keeps the V15 kernels (default on): the token-tile and low-R kernels decode E2M1 with sm_103a's
/// scaled conversion (one instruction for the shift, conversion and scale multiply of each pair) and the HBM-only down
/// CTAs stream several 64-column tiles (bit-identical outputs).
fn v16Enabled() bool {
    const v = std.c.getenv("TF_DS_MXFP4_V16") orelse return true;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}

/// V16 HBM-only down: 64-column tiles a CTA (dn_tk16 grid y = D / (64 * nct)). GB300 (D = 5120): 2 at R <= 16, else 5.
/// Its scale ring needs I / 128 >= 2 chunks a tile when nct > 1.
fn dnNct(r: usize, d: usize, i: usize) usize {
    if (i < 256) return 1;
    for ([_]usize{ if (r <= 16) 2 else 5, 4, 2 }) |n| {
        if (d % (64 * n) == 0) return n;
    }
    return 1;
}

const lo_kg: usize = 160; // dsv41_mxfp4::LO_KG
const lo_gu_split_st: u32 = 4; // dsv41_mxfp4::LO_GU_SPLIT_ST

/// Dynamic SMEM of the low-R gate/up kernels: four warps' sizeof(dsv41_mxfp4::LoSmem<st>) (codes ring
/// st x 2 x 32 uint4, X ring st x 4 x 32 uint4, LO_KG scale uint4). The split kernel's C2C tile needs less (21504).
fn loSmem(st: u32) u32 {
    return 4 * (st * 2 * 32 * 16 + st * 4 * 32 * 16 + @as(u32, lo_kg) * 16);
}

const tk_dn_kg: usize = 72; // dsv41_mxfp4::TK_DN_KG
const tk_tokens: usize = 8; // dsv41_mxfp4::TK_T

/// V12 work tiles: one per (expert, 8 tokens), at most P (a tile has a member) and maxu + ceil(P / 8).
fn tkTiles(p: usize, maxu: usize) usize {
    return @min(p, maxu + (p + tk_tokens - 1) / tk_tokens);
}

/// V12 token-tile swap-AB threshold: on HBM-only TP=2 (split=false), R <= 8 cannot exceed one 8-token tile and
/// stays on the 1-warp (16-col) sc1 kernels for full SM utilization; on Grace-split TP=1 (split=true), R >= 2 uses V12.
fn tkUse(r: usize, split: bool) bool {
    return r >= if (split) @as(usize, 2) else 9;
}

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
        const r_dec: usize = @min(max_rows, 128);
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

/// TF_DS_HOT_SWAP: the combine's extra blocks that exchange a planned pair of experts.
const hot_copy_blocks: usize = 64;

/// The TC path's activation scratch carved from z_gu (unused by the decode kernels): E4M3 rows and UE8M0 scales of
/// the decode input (xq, xs) and of the down input (xdq, xds); null when z_gu is too small.
const TcScratch = struct { xq: u64, xs: u64, xdq: u64, xds: u64 };
fn tcScratch(sc: Scratch, top_k: usize, d: usize, i: usize) ?TcScratch {
    if (sc.z_gu == 0) return null;
    const r_dec: usize = @min(sc.max_rows, 128);
    const p_dec: usize = r_dec * top_k;
    const al = struct {
        fn f(v: usize) usize {
            return std.mem.alignForward(usize, v, 256);
        }
    }.f;
    const o_xs = al(r_dec * d);
    const o_xdq = o_xs + al(r_dec * d / 32);
    const o_xds = o_xdq + al(p_dec * i);
    const end = o_xds + al(p_dec * i / 32);
    if (end > 4 * 4 * 2 * p_dec * i) return null;
    return .{ .xq = sc.z_gu, .xs = sc.z_gu + o_xs, .xdq = sc.z_gu + o_xdq, .xds = sc.z_gu + o_xds };
}

fn i32a(a: *cuda.Args, v: usize) void {
    a.add(@as(c_int, @intCast(v)));
}

fn runSharedBf16(k: *const Kernels, blas: *const cublas.Blas, st: cuda.Stream, mx: weights.Mxfp4Experts, sc: Scratch, x: u64, x_stride: usize, r: usize, d: usize, i: usize, limit: f32) !void {
    try blas.linearBf16Strided(x, x_stride, mx.sh_w1.bf16, sc.g_sh, i, false, r, d, i);
    try blas.linearBf16Strided(x, x_stride, mx.sh_w3.bf16, sc.u_sh, i, false, r, d, i);
    var a: cuda.Args = .{};
    for ([_]u64{ sc.g_sh, sc.u_sh, sc.xd_sh }) |v| a.add(v);
    a.add(@as(u64, r * i));
    a.add(limit);
    const sblocks = @min((r * i + 255) / 256, 65535);
    try cuda.launch.launch(k.swiglu_bf16, .{ .grid = .{ .x = @intCast(sblocks) }, .block = .{ .x = 256 }, .pdl = true }, st, &a);
    try blas.linearBf16Strided(sc.xd_sh, i, mx.sh_w2.bf16, sc.y_sh, d, true, r, i, d);
}

/// Shared expert on cuBLASLt MXFP8 tensor cores (TF_DS_DENSE_MXFP8=1 without a BF16 cache, R >= bf16_min_m): x is
/// quantized once for gate and up (one prepare launch), the SwiGLU rows once for down. The E4M3 rows, their UE8M0
/// scales and the weights' scale atoms live in z_sh: the FP8 path's split-K scratch, unused on this path and private to
/// the shared expert's stream (the routed kernels on the main stream never touch it). The plans are the deterministic
/// cuBLASLt ones (fixed split-K reduction or none). False, with nothing launched, when gate/up is not eligible; an
/// ineligible down falls back to the FP8 kernel on the same rows.
fn runSharedMxfp8(k: *const Kernels, fp8k: *const fp8_linear.Kernels, blas: *const cublas.Blas, st: cuda.Stream, mx: weights.Mxfp4Experts, sc: Scratch, x: u64, x_stride: usize, r: usize, d: usize, i: usize, limit: f32) !bool {
    var b = blas.*;
    b.mxfp8_input = null; // no input reuse across calls: xd_sh is rewritten at the same address every layer
    // Scratch.sizes' z_sh, from its first 256-byte boundary (the prepare kernel and cuBLASLt want aligned rows)
    const z0: u64 = std.mem.alignForward(u64, sc.z_sh, 256);
    const z_full: usize = 4 * 10 * 2 * @min(sc.max_rows, 128) * @max(i, d);
    if (sc.z_sh == 0 or z0 - sc.z_sh >= z_full) return false;
    const z_bytes: usize = z_full - @as(usize, @intCast(z0 - sc.z_sh));
    const gu = [_]exl3_linear.Call{
        .{ .layer = mx.sh_w1, .x = x, .ldx = @intCast(x_stride), .x_dtype = .bf16, .xh = 0, .y = sc.g_sh, .ldy = @intCast(i), .y_dtype = .bf16, .counters = 0 },
        .{ .layer = mx.sh_w3, .x = x, .ldx = @intCast(x_stride), .x_dtype = .bf16, .xh = 0, .y = sc.u_sh, .ldy = @intCast(i), .y_dtype = .bf16, .counters = 0 },
    };
    if (!try fp8_linear.mxfp8Group(fp8k, &b, st, r, &gu, z0, z_bytes, false)) {
        if (!mxfp8_sh_warned) {
            mxfp8_sh_warned = true;
            std.log.warn("dsv41: TF_DS_MXFP8_SH=1: the MXFP8 shared expert is not eligible (R={d}, K={d}, N={d}); keeping the FP8 kernels", .{ r, mx.sh_w1.k, mx.sh_w1.n });
        }
        return false;
    }
    var a: cuda.Args = .{};
    for ([_]u64{ sc.g_sh, sc.u_sh, sc.xd_sh }) |v| a.add(v);
    a.add(@as(u64, r * i));
    a.add(limit);
    const sblocks = @min((r * i + 255) / 256, 65535);
    try cuda.launch.launch(k.swiglu_bf16, .{ .grid = .{ .x = @intCast(sblocks) }, .block = .{ .x = 256 }, .pdl = true }, st, &a);
    const dn = [_]exl3_linear.Call{
        .{ .layer = mx.sh_w2, .x = sc.xd_sh, .ldx = @intCast(i), .x_dtype = .bf16, .xh = 0, .y = sc.y_sh, .ldy = @intCast(d), .y_dtype = .f32, .counters = 0 },
    };
    if (!try fp8_linear.mxfp8Group(fp8k, &b, st, r, &dn, z0, z_bytes, false)) try runSharedFp8Down(fp8k, st, mx, sc, r, d, i);
    return true;
}

/// Shared expert down on the FP8 kernels: sc.xd_sh [R, I] bf16 -> sc.y_sh [R, D] fp32 (split-K in z_sh).
fn runSharedFp8Down(fp8k: *const fp8_linear.Kernels, st: cuda.Stream, mx: weights.Mxfp4Experts, sc: Scratch, r: usize, d: usize, i: usize) !void {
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
    try fp8_linear.glinear(fp8k, st, &sh_call, r, sc.z_sh, false);
}

/// Shared expert gate + up + SwiGLU + down on stream `st`: cuBLAS BF16 (cached BF16 weights), else cuBLASLt MXFP8
/// (TF_DS_DENSE_MXFP8=1), else the FP8 kernels.
fn runShared(k: *const Kernels, fp8k: *const fp8_linear.Kernels, sh_blas: ?*const cublas.Blas, use_bf16_sh: bool, st: cuda.Stream, mx: weights.Mxfp4Experts, sc: Scratch, x: u64, x_stride: usize, r: usize, d: usize, i: usize, limit: f32) !void {
    if (use_bf16_sh) return runSharedBf16(k, sh_blas.?, st, mx, sc, x, x_stride, r, d, i, limit);
    if (sh_blas) |b| {
        if (k.mxfp8_sh and fp8k.dense_mxfp8 and r >= fp8_linear.bf16_min_m) {
            if (try runSharedMxfp8(k, fp8k, b, st, mx, sc, x, x_stride, r, d, i, limit)) return;
        }
    }
    const sk_s: usize = 10;
    var a: cuda.Args = .{};
    a.add(x);
    i32a(&a, x_stride);
    i32a(&a, r);
    for ([_]u64{ mx.sh_w1.words, mx.sh_w1.suh, mx.sh_w3.words, mx.sh_w3.suh }) |v| a.add(v);
    for ([_]usize{ d, i, sk_s }) |v| i32a(&a, v);
    a.add(limit);
    for ([_]u64{ sc.z_sh, sc.cnt_sh, sc.xd_sh }) |v| a.add(v);
    const sh_fn = if (r <= 8) k.sh_gu_m8 else if (r <= 16) k.sh_gu_r1 else if (r <= 32) k.sh_gu_r2 else k.sh_gu_r4;
    try cuda.launch.launch(sh_fn, .{ .grid = .{ .x = @intCast(i / bn_dec), .y = @intCast(sk_s) }, .block = .{ .x = 128 }, .pdl = true }, st, &a);
    try runSharedFp8Down(fp8k, st, mx, sc, r, d, i);
}

/// Decode MoE (P = R * top_k <= 768, R <= 128): routed MXFP4 + shared FP8/BF16 (overlapped on optional `par_s` stream) + deterministic combine into `out [R, D]` fp32.
pub fn decode(k: *const Kernels, fp8k: *const fp8_linear.Kernels, blas: ?*const cublas.Blas, par_blas: ?*const cublas.Blas, s: cuda.Stream, par_s: ?cuda.Stream, par_fork: ?cuda.Event, par_join: ?cuda.Event, ex: weights.Experts, sc: Scratch, x: u64, x_stride: usize, pick: u64, wts: u64, out: u64, r: usize, slots: usize, limit: f32) !void {
    const mx = ex.mxfp4 orelse return error.NotMxfp4;
    const d: usize = ex.dims;
    const i: usize = ex.width;
    const e: usize = mx.e_routed;
    const top_k = slots - 1;
    const p = r * top_k;
    if (r == 0 or r > sc.max_rows or r > 128 or p > 768) return error.NotADecodeWindow;
    const maxu = @min(p, e);

    const sh_blas = if (par_s != null) par_blas else blas;
    const use_bf16_sh = r >= fp8_linear.bf16_min_m and sh_blas != null and mx.sh_w1.bf16 != 0 and mx.sh_w3.bf16 != 0 and mx.sh_w2.bf16 != 0;

    // Fork shared expert onto parallel stream (overlaps completely with group_decode + routed MXFP4!)
    const sh_stream = if (par_s) |ps| blk: {
        try par_fork.?.record(s);
        try ps.wait(par_fork.?);
        break :blk ps;
    } else s;

    // Shared gate+up+SwiGLU + Shared down (launched early so it overlaps with routed experts!)
    var a: cuda.Args = .{};
    if (par_s != null) {
        try runShared(k, fp8k, sh_blas, use_bf16_sh, sh_stream, mx, sc, x, x_stride, r, d, i, limit);
        try par_join.?.record(sh_stream);
    }

    if (mx.host_e > 0) {
        // 1. Split decode grouping (P <= 1024): Grace NVLink-C2C host experts FIRST, HBM3e experts AFTER (100% overlap!)
        a = .{};
        a.add(pick);
        for ([_]usize{ r, slots, top_k, e }) |v| i32a(&a, v);
        a.add(mx.expert_slot);
        i32a(&a, mx.hbm_e);
        for ([_]u64{ sc.active_ids, sc.active_count, sc.member_off, sc.member_cnt, sc.members }) |v| a.add(v);
        if (mx.hot != 0) {
            // TF_DS_HOT_SWAP: flip a finished exchange, keep the use EMA, plan (decode rounds only)
            a.add(mx.hot);
            a.add(mx.hot_stats);
            for ([_]usize{ mx.hot_layer, mx.hot_period, if (in_prompt) 0 else mx.hot_mode }) |v| i32a(&a, v);
        }
        try cuda.launch.launch(if (mx.hot != 0) k.group_decode_split_hot else k.group_decode_split, .{ .grid = .{ .x = 1 }, .block = .{ .x = 512 }, .pdl = true }, s, &a);
    } else {
        // 1. Parallel single-CTA deterministic grouping (supports P <= 512)
        a = .{};
        a.add(pick);
        for ([_]usize{ r, slots, top_k, e }) |v| i32a(&a, v);
        for ([_]u64{ sc.active_ids, sc.active_count, sc.member_off, sc.member_cnt, sc.members }) |v| a.add(v);
        try cuda.launch.launch(k.group_decode, .{ .grid = .{ .x = 1 }, .block = .{ .x = 512 }, .pdl = true }, s, &a);
    }

    // TF_DS_MXFP4_TC: tcgen05 kernels (not with hot swaps: their HBM and Grace numerics differ). Scratch in z_gu.
    const tc_lay = tcScratch(sc, top_k, d, i);
    if (tcFits(k, d, i) and mx.hot == 0 and tc_lay != null) {
        const t = tc_lay.?;
        const split = mx.host_e > 0;
        const hbm_e: usize = if (split) mx.hbm_e else e;
        const idx: usize = if (r <= 8) 0 else if (r <= 16) 1 else if (r <= 32) 2 else if (r <= 64) 3 else 4;
        const nmax = [5]u32{ 16, 16, 32, 64, 128 };
        a = .{};
        a.add(x);
        for ([_]usize{ x_stride, d }) |v| i32a(&a, v);
        for ([_]u64{ t.xq, t.xs }) |v| a.add(v);
        try cuda.launch.launch(k.tc_quant, .{ .grid = .{ .x = @intCast(r), .y = @intCast(d / 256) }, .block = .{ .x = 256 }, .pdl = true }, s, &a);
        a = .{};
        a.add(x);
        i32a(&a, x_stride);
        for ([_]u64{ t.xq, t.xs }) |v| a.add(v);
        i32a(&a, top_k);
        for ([_]u64{ mx.w1_codes, mx.w1_scales, mx.w3_codes, mx.w3_scales, mx.host_w1_codes, mx.host_w1_scales, mx.host_w3_codes, mx.host_w3_scales }) |v| a.add(v);
        for ([_]usize{ hbm_e, d, i }) |v| i32a(&a, v);
        a.add(limit);
        for ([_]u64{ sc.active_ids, sc.active_count, sc.member_off, sc.member_cnt, sc.members, sc.xd, t.xdq, t.xds }) |v| a.add(v);
        i32a(&a, @intFromBool(split));
        try cuda.launch.launch(k.tc_gu[idx], .{ .grid = .{ .x = @intCast(maxu), .y = @intCast(if (split) i / 32 else i / 64) }, .block = .{ .x = 160 }, .shared = tcSmem(nmax[idx]), .pdl = true }, s, &a);
        a = .{};
        for ([_]u64{ sc.xd, t.xdq, t.xds, mx.w2_codes, mx.w2_scales, mx.host_w2_codes, mx.host_w2_scales }) |v| a.add(v);
        for ([_]usize{ hbm_e, i, d }) |v| i32a(&a, v);
        for ([_]u64{ sc.active_ids, sc.active_count, sc.member_off, sc.member_cnt, sc.members, sc.y_routed }) |v| a.add(v);
        i32a(&a, @intFromBool(split));
        try cuda.launch.launch(k.tc_dn[idx], .{ .grid = .{ .x = @intCast(maxu), .y = @intCast(if (split) d / 32 else d / 128) }, .block = .{ .x = 160 }, .shared = tcSmem(nmax[idx]), .pdl = true }, s, &a);
    } else if (mx.host_e > 0) {
        // 2. Unified split HBM3e + Grace NVLink-C2C 512B-coalesced SMEM gate+up+SwiGLU
        a = .{};
        a.add(x);
        i32a(&a, x_stride);
        i32a(&a, top_k);
        for ([_]u64{ mx.w1_codes, mx.w1_scales, mx.w3_codes, mx.w3_scales, mx.host_w1_codes, mx.host_w1_scales, mx.host_w3_codes, mx.host_w3_scales }) |v| a.add(v);
        for ([_]usize{ mx.hbm_e, d, i }) |v| i32a(&a, v);
        a.add(limit);
        for ([_]u64{ sc.active_ids, sc.active_count, sc.member_off, sc.member_cnt, sc.members, sc.xd }) |v| a.add(v);
        // V13 (loFits): R <= 8 low-R kernels, same grids and arguments as the sc1 split kernels
        const use_lo = loFits(k, r, d, i);
        const use_sc = scFits(k, d, i);
        const use_tk = !use_lo and tkFits(k, d, i) and tkUse(r, true);
        // V14 (tlFits): R > 64 gate/up on gu_tl_split, same grid and arguments as gu_tk_split
        const use_tl = use_tk and tlFits(k, r, d, i);
        // V15: the same grids and arguments, CTAs mapped with the Grace/HBM interleave
        // (the low-R V15 kernels read active_ids[0..64): P <= 64 active experts, E >= 64)
        const lo15 = k.v15 and p <= 64 and e >= 64;
        // V16 (on top of V15): the same grids, arguments and CTA mapping with the scaled E2M1 decode
        const v16 = k.v16 and k.v15;
        const gu_lo_fn = if (lo15) (if (v16) k.gu_lo_split16 else k.gu_lo_split15) else k.gu_lo_split;
        const gu_tk_fn = if (v16) k.gu_tk_split16 else if (k.v15) k.gu_tk_split15 else k.gu_tk_split;
        const gu_fn = if (use_lo) gu_lo_fn else if (use_tl) k.gu_tl_split else if (use_tk) gu_tk_fn else if (use_sc) (if (r <= 8) k.gu_sc1_split else k.gu_sc2_split) else if (r <= 8) k.gu_m8_split else k.gu_m16_split;
        const gu_x: usize = if (use_tk) tkTiles(p, maxu) else maxu;
        try cuda.launch.launch(gu_fn, .{ .grid = .{ .x = @intCast(gu_x), .y = @intCast(i / bn_dec) }, .block = .{ .x = 128 }, .shared = if (use_lo or use_tl) loSmem(lo_gu_split_st) else 0, .pdl = true }, s, &a);

        // 3. Unified split HBM3e + Grace NVLink-C2C 512B-coalesced SMEM down
        a = .{};
        a.add(sc.xd);
        for ([_]u64{ mx.w2_codes, mx.w2_scales, mx.host_w2_codes, mx.host_w2_scales }) |v| a.add(v);
        for ([_]usize{ mx.hbm_e, i, d }) |v| i32a(&a, v);
        for ([_]u64{ sc.active_ids, sc.active_count, sc.member_off, sc.member_cnt, sc.members, sc.y_routed }) |v| a.add(v);
        const dn_lo_fn = if (lo15) (if (v16) k.dn_lo_split16 else k.dn_lo_split15) else k.dn_lo_split;
        const dn_tk_fn = if (v16) k.dn_tk_split16 else if (k.v15) k.dn_tk_split15 else k.dn_tk_split;
        const dn_fn = if (use_lo) dn_lo_fn else if (use_tk) dn_tk_fn else if (use_sc) (if (r <= 8) k.dn_sc1_split else k.dn_sc2_split) else if (r <= 8) k.dn_m8_split else k.dn_m16_split;
        const dn_x: usize = if (use_tk) tkTiles(p, maxu) else maxu;
        try cuda.launch.launch(dn_fn, .{ .grid = .{ .x = @intCast(dn_x), .y = @intCast(d / bn_dec) }, .block = .{ .x = 128 }, .pdl = true }, s, &a);
    } else {
        // 2. Routed MXFP4 gate+up+SwiGLU: BN=32 FP32 MMA (72-reg gu_m8 for R<=8, single-pass gu_m16 for R>8 Zipfian hot experts)
        a = .{};
        a.add(x);
        i32a(&a, x_stride);
        i32a(&a, top_k);
        for ([_]u64{ mx.w1_codes, mx.w1_scales, mx.w3_codes, mx.w3_scales }) |v| a.add(v);
        for ([_]usize{ d, i }) |v| i32a(&a, v);
        a.add(limit);
        for ([_]u64{ sc.active_ids, sc.active_count, sc.member_off, sc.member_cnt, sc.members, sc.xd }) |v| a.add(v);
        // swap-AB: R <= 8 one 16-column warp a CTA, else four (64 columns); same arguments, bit-identical outputs
        // V12 (tkFits + R > 8): one 64-column CTA per (expert, 8-token tile), grid x over the tiles; bit-identical outputs
        // V13 (loFits): R <= 8 low-R kernels (32 gate/up columns on 128 threads, 4-deep ring at R <= 2, else 3-deep;
        // 32 down columns on 64 threads); same arguments, bit-identical outputs
        const use_lo = loFits(k, r, d, i);
        const use_sc = scFits(k, d, i);
        const use_tk = tkFits(k, d, i) and tkUse(r, false);
        const lo_st: u32 = if (r <= 2) 4 else 3;
        // V16: same grids and arguments (down: nct 64-column tiles a CTA); 4-deep gate/up ring at R <= 48
        const lo_fn = if (k.v16) (if (r <= 2) k.gu_lo4_16 else k.gu_lo3_16) else if (r <= 2) k.gu_lo4 else k.gu_lo3;
        const tk_fn = if (k.v16) (if (r <= 48) k.gu_tk16s4 else k.gu_tk16) else k.gu_tk;
        const gu_fn = if (use_lo) lo_fn else if (use_tk) tk_fn else if (use_sc) (if (r <= 8) k.gu_sc1 else k.gu_sc2) else if (r <= 8) k.gu_m8 else k.gu_m16;
        const gu_cols: usize = if (use_lo) 32 else if (use_tk) 64 else if (use_sc) (if (r <= 8) 16 else 64) else bn_dec;
        const gu_x: usize = if (use_tk) tkTiles(p, maxu) else maxu;
        try cuda.launch.launch(gu_fn, .{ .grid = .{ .x = @intCast(gu_x), .y = @intCast(i / gu_cols) }, .block = .{ .x = @intCast(if (use_lo or use_tk) 128 else if (use_sc) 2 * gu_cols else 128) }, .shared = if (use_lo) loSmem(lo_st) else 0, .pdl = true }, s, &a);

        // 3. Routed MXFP4 down: BN=32 FP32 MMA (42-reg dn_m8 for R<=8, single-pass dn_m16 for R>8 Zipfian hot experts)
        a = .{};
        a.add(sc.xd);
        a.add(mx.w2_codes);
        a.add(mx.w2_scales);
        for ([_]usize{ i, d }) |v| i32a(&a, v);
        for ([_]u64{ sc.active_ids, sc.active_count, sc.member_off, sc.member_cnt, sc.members, sc.y_routed }) |v| a.add(v);
        const dn_fn = if (use_lo) (if (k.v16) k.dn_lo16 else k.dn_lo) else if (use_tk) (if (k.v16) k.dn_tk16 else k.dn_tk) else if (use_sc) (if (r <= 8) k.dn_sc1 else k.dn_sc2) else if (r <= 8) k.dn_m8 else k.dn_m16;
        const dn_cols: usize = if (use_lo) 32 else if (use_tk) (if (k.v16) 64 * dnNct(r, d, i) else 64) else if (use_sc) (if (r <= 8) 16 else 64) else bn_dec;
        const dn_x: usize = if (use_tk) tkTiles(p, maxu) else maxu;
        try cuda.launch.launch(dn_fn, .{ .grid = .{ .x = @intCast(dn_x), .y = @intCast(d / dn_cols) }, .block = .{ .x = @intCast(if (use_lo) 64 else if (use_tk) 128 else if (use_sc) 2 * dn_cols else 128) }, .pdl = true }, s, &a);
    }

    // 4. Shared sequential fallback when no parallel stream is attached (e.g., DSpark draft pass or small prompt chunks)
    if (par_s == null) {
        try runShared(k, fp8k, sh_blas, use_bf16_sh, s, mx, sc, x, x_stride, r, d, i, limit);
    } else {
        try s.wait(par_join.?);
    }

    // 5. Deterministic slot-order weighted combine (TF_DS_HOT_SWAP: plus the blocks of a planned exchange)
    a = .{};
    for ([_]u64{ sc.y_routed, sc.y_sh, wts, out }) |v| a.add(v);
    for ([_]usize{ r, d, slots, top_k }) |v| i32a(&a, v);
    const cblocks = @min((r * (d / 4) + 255) / 256, 65535);
    if (mx.hot != 0) {
        i32a(&a, cblocks);
        a.add(mx.hot);
        for ([_]usize{ mx.hbm_e, i }) |v| i32a(&a, v);
        for ([_]u64{ mx.w1_codes, mx.w1_scales, mx.w3_codes, mx.w3_scales, mx.w2_codes, mx.w2_scales, mx.host_w1_codes, mx.host_w1_scales, mx.host_w3_codes, mx.host_w3_scales, mx.host_w2_codes, mx.host_w2_scales }) |v| a.add(v);
        try cuda.launch.launch(k.combine_hot, .{ .grid = .{ .x = @intCast(cblocks + hot_copy_blocks) }, .block = .{ .x = 256 }, .pdl = true }, s, &a);
    } else try cuda.launch.launch(k.combine, .{ .grid = .{ .x = @intCast(cblocks) }, .block = .{ .x = 256 }, .pdl = true }, s, &a);

    // 6. TF_DS_DUMP_EXPERT_COUNTS: this launch's routed experts into the layer's Grace-mapped counters
    if (mx.count_buf != 0 and !in_prompt and e <= 512) {
        a = .{};
        a.add(pick);
        for ([_]usize{ r, slots, top_k, e }) |v| i32a(&a, v);
        a.add(mx.count_buf);
        try cuda.launch.launch(k.count, .{ .grid = .{ .x = 1 }, .block = .{ .x = 512 }, .pdl = true }, s, &a);
    }
}

/// Prompt MoE (arbitrary R <= sc.max_rows): multi-CTA grouping + MXFP4 r2 + cuBLAS shared FP8 + combine.
pub fn prompt(k: *const Kernels, fp8k: *const fp8_linear.Kernels, blas: *const cublas.Blas, s: cuda.Stream, ws_w: u64, ex: weights.Experts, sc: Scratch, x: u64, x_stride: usize, pick: u64, wts: u64, out: u64, r: usize, slots: usize, limit: f32) !void {
    const mx = ex.mxfp4 orelse return error.NotMxfp4;
    const top_k = slots - 1;
    const p = r * top_k;
    if (r <= 128 and p <= 768) {
        in_prompt = true;
        defer in_prompt = false;
        return decode(k, fp8k, blas, null, s, null, null, null, ex, sc, x, x_stride, pick, wts, out, r, slots, limit);
    }
    if (r > sc.max_rows) return error.ChunkTooLong;
    const d: usize = ex.dims;
    const i: usize = ex.width;
    const e: usize = mx.e_routed;

    // 1. Multi-CTA deterministic grouping
    var a: cuda.Args = .{};
    a.add(pick);
    for ([_]usize{ r, slots, top_k }) |v| i32a(&a, v);
    a.add(sc.counts);
    try cuda.launch.launch(k.group_count, .{ .grid = .{ .x = @intCast(e) }, .block = .{ .x = 256 } }, s, &a);

    if (mx.host_e > 0) {
        a = .{};
        a.add(sc.counts);
        i32a(&a, e);
        a.add(mx.expert_slot);
        i32a(&a, mx.hbm_e);
        for ([_]u64{ sc.active_ids, sc.active_count, sc.member_off, sc.member_cnt, sc.expert_off }) |v| a.add(v);
        if (mx.hot != 0) a.add(mx.hot); // TF_DS_HOT_SWAP: flip a finished exchange first
        try cuda.launch.launch(if (mx.hot != 0) k.group_prefix_split_hot else k.group_prefix_split, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 } }, s, &a);

        a = .{};
        a.add(pick);
        for ([_]usize{ r, slots, top_k }) |v| i32a(&a, v);
        for ([_]u64{ sc.counts, sc.expert_off, sc.members }) |v| a.add(v);
        try cuda.launch.launch(k.group_place, .{ .grid = .{ .x = @intCast(e) }, .block = .{ .x = 256 } }, s, &a);

        // 2. Unified split routed MXFP4 gate+up+SwiGLU (r2, BN=32)
        a = .{};
        a.add(x);
        i32a(&a, x_stride);
        i32a(&a, top_k);
        for ([_]u64{ mx.w1_codes, mx.w1_scales, mx.w3_codes, mx.w3_scales, mx.host_w1_codes, mx.host_w1_scales, mx.host_w3_codes, mx.host_w3_scales }) |v| a.add(v);
        for ([_]usize{ mx.hbm_e, d, i }) |v| i32a(&a, v);
        a.add(limit);
        for ([_]u64{ sc.active_ids, sc.active_count, sc.member_off, sc.member_cnt, sc.members, sc.xd }) |v| a.add(v);
        try cuda.launch.launch(k.gu_r2_split, .{ .grid = .{ .x = @intCast(e), .y = @intCast(i / bn_dec) }, .block = .{ .x = 128 } }, s, &a);

        // 3. Unified split routed MXFP4 down (r2, BN=32; host weights loaded once into SMEM per CTA!)
        a = .{};
        a.add(sc.xd);
        for ([_]u64{ mx.w2_codes, mx.w2_scales, mx.host_w2_codes, mx.host_w2_scales }) |v| a.add(v);
        for ([_]usize{ mx.hbm_e, i, d }) |v| i32a(&a, v);
        for ([_]u64{ sc.active_ids, sc.active_count, sc.member_off, sc.member_cnt, sc.members, sc.y_routed }) |v| a.add(v);
        try cuda.launch.launch(k.dn_r2_split, .{ .grid = .{ .x = @intCast(e), .y = @intCast(d / bn_dec) }, .block = .{ .x = 128 } }, s, &a);
    } else {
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
        i32a(&a, 1);
        for ([_]u64{ sc.active_ids, sc.active_count, sc.member_off, sc.member_cnt, sc.members, 0, 0, sc.xd }) |v| a.add(v);
        try cuda.launch.launch(k.gu_r2, .{ .grid = .{ .x = @intCast(e), .y = @intCast(i / bn), .z = 1 }, .block = .{ .x = 128 } }, s, &a);

        // 3. Routed MXFP4 down (r2)
        a = .{};
        a.add(sc.xd);
        a.add(mx.w2_codes);
        a.add(mx.w2_scales);
        for ([_]usize{ i, d, 1 }) |v| i32a(&a, v);
        for ([_]u64{ sc.active_ids, sc.active_count, sc.member_off, sc.member_cnt, sc.members, sc.y_routed }) |v| a.add(v);
        try cuda.launch.launch(k.dn_r2, .{ .grid = .{ .x = @intCast(e), .y = @intCast(d / bn) }, .block = .{ .x = 128 } }, s, &a);
    }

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
    try std.testing.expectEqual(@as(usize, 52_428_800), sz[15]);
    try std.testing.expectEqual(@as(usize, 640), sz[16]);
}

test "tkTiles bounds the V12 work tiles" {
    // R = 128, top_k = 6: 384 experts plus at most ceil(768 / 8) extra tiles
    try std.testing.expectEqual(@as(usize, 480), tkTiles(768, 384));
    // small R: every tile holds a member, so P bounds it
    try std.testing.expectEqual(@as(usize, 6), tkTiles(6, 6));
    try std.testing.expectEqual(@as(usize, 96), tkTiles(96, 96));
    try std.testing.expectEqual(@as(usize, 298), tkTiles(300, 260));
}

test "loSmem covers the low-R gate/up SMEM" {
    // four warps of LoSmem<st>: 3072 * st + 2560 bytes each
    try std.testing.expectEqual(@as(u32, 59392), loSmem(4));
    try std.testing.expectEqual(@as(u32, 47104), loSmem(3));
    // the split kernel's Grace C2C gate/up tile (4 * 8 * 32 * 16 + 4 * 8 * 160) fits in the same allocation
    try std.testing.expect(loSmem(lo_gu_split_st) >= 4 * 8 * 32 * 16 + 4 * 8 * 160);
}
