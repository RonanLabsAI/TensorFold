//! Grouped experts behind one call: a layer view per format on grouped.zig's plan, decode rows and prompt rows apart.
const std = @import("std");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const grouped = @import("grouped.zig");
const driver = @import("driver.zig");
const ggml = @import("ggml.zig");
const prompt_layout = @import("experts_prompt_layout.zig");

const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;
const Plan = grouped.Plan;
const Affine3Experts = @import("experts3.zig").Affine3Experts;
const Gated = @import("qmmf.zig").Gated;
pub const Bf16Experts = @import("experts_bf16.zig").Bf16Experts;
pub const Mxfp4Experts = @import("experts_mxfp4.zig").Mxfp4Experts;

pub const Format = enum { affine4, affine3, fp8g, nvfp4, nvfp4_csf0, exl3, iq2xxs, bf16, mxfp4 };

/// One layer's experts on the device as each format's make() lays them out; a family stacks its shared ones last.
pub const Layer = struct {
    format: Format,
    exl3: ?@import("exl3_experts.zig").Layer = null,
    up: u64, // affine4 [E][NI/32][D/64][288] int32; fp8g [E][NI/32][D/32][2][32][2][4]; nvfp4 [E][NI/32][D/32][2][144]; nvfp4_csf0 [E][NI/32] blocks (experts32.zig); iq2xxs [E][NI/16][D/256][1056] bytes (ggml.zig); bf16 [E][NI/32][D/32][4][32] uint4
    // mxfp4's up: [E][2][NI][D/2] (gate, then up) and down: [E][D][NI/2] E2M1 bytes as stored.
    down: u64, // affine4 [E][D/32][NI/64][288]; fp8g [E][D/32][NI/32][1][32][2][4]; nvfp4 [E][D/32][NI/32][1][144]; nvfp4_csf0 [E][D/32] blocks; iq2xxs [E][D/16][NI/256][1056]; bf16 [E][D/32][NI/32][4][32]
    up_scale: u64 = 0, // fp8g [E][2][NI/128][D/128] fp32; nvfp4 [E][2]; mxfp4 [E][2][NI][D/32] E8M0; affine4: in blocks
    down_scale: u64 = 0, // fp8g [E][1][D/128][NI/128]; nvfp4 [E][1]; mxfp4 [E][D][NI/32] E8M0
    width: usize, // NI
    dims: usize, // D
    experts: usize,
    limit: f32 = 0.0, // fp8g, nvfp4: the SwiGLU clamp, 0 for none
    situ: [2]f32 = .{ 0, 0 }, // mxfp4: up's SiTU beta and linear beta (ERNIE 5.5's 4 and 25); 0: no up
    after: bool = false, // exl3: clamp silu's output (min(silu(g), L): Ling), not its input (silu(min(g, L))); others refuse it
    relu2: bool = false, // nvfp4: up is one projection under relu^2 (Nemotron), not SwiGLU's gate and up; iq2xxs: always
    swiglu: bool = false, // affine4: up is gate and up interleaved per group ([E][NI/32][D/64][2][288]) under SwiGLU
    shared: i32 = -1, // affine3: the expert whose tables are 4-bit (a SwiGLU pair at shared_up, down at shared_down)
    shared_up: u64 = 0,
    shared_down: u64 = 0,
};

/// A call's epilogue: up with its format's activation (affine4 relu^2, mxfp4 SiTU, else SwiGLU), down to fp32 or bf16.
pub const Epi = enum { up, down_f32, down_bf16 };

/// The rows in: bf16 `x` rows `stride` apart; `up` reads token rows (`slots` pairs a row), down reads pair rows.
pub const Rows = struct { x: u64, stride: usize, slots: usize = 0 };

/// The kernels of every format a family loaded; a layer whose format is not loaded is refused.
pub const Grouped = struct {
    exl3: ?*@import("exl3_grouped.zig").Grouped = null,
    affine4: ?*const Affine4Experts = null,
    affine3: ?*const Affine3Experts = null,
    fp8g: ?*const Fp8Experts = null,
    nvfp4: ?*const Nvfp4Experts = null,
    nvfp4_csf0: ?*const @import("experts32.zig").Nvfp4b32Experts = null,
    iq2xxs: ?*const Iq2xxsExperts = null,
    bf16: ?*const Bf16Experts = null,
    mxfp4: ?*const Mxfp4Experts = null,

    /// Decode rows: `items` bounds the plan, `pairs` its picks; `tile` 16 or 64 (EXL3 only); `skip` an expert or -1.
    pub fn decode(g: Grouped, s: Stream, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, pairs: usize, tile: usize, skip: i32) !void {
        if (l.after and l.format != .exl3) return error.OptionNotBuilt; // the clamp-after order is built for EXL3 only
        switch (l.format) {
            .exl3 => return (g.exl3 orelse return error.FormatNotLoaded).run(s, epi, in, l, p, out, items, pairs, tile, skip),
            .affine4 => {
                const a = g.affine4 orelse return error.FormatNotLoaded;
                if (epi == .down_bf16) return error.EpilogueNotBuilt;
                if (skip >= 0 or l.limit != 0) return error.OptionNotBuilt;
                const up = epi == .up;
                const nb = (if (up) l.width else l.dims) / 32;
                const w = Affine4Experts.view(l, up);
                return a.run(s, up, up and l.swiglu, in.x, in.stride, if (up) in.slots else 0, w.ptr, w.kg, nb, p, out, w.n, items * nb);
            },
            .affine3 => {
                const a = g.affine3 orelse return error.FormatNotLoaded;
                if (epi == .down_bf16) return error.EpilogueNotBuilt;
                if (skip >= 0 or l.limit != 0 or !l.swiglu) return error.OptionNotBuilt;
                return a.run(s, epi == .up, in, l, p, out, items);
            },
            .fp8g => return (g.fp8g orelse return error.FormatNotLoaded).run(s, epi, in, l, p, false, out, items, skip),
            .nvfp4 => return (g.nvfp4 orelse return error.FormatNotLoaded).run(s, epi, in, l, p, out, items, skip),
            .nvfp4_csf0 => return (g.nvfp4_csf0 orelse return error.FormatNotLoaded).run(s, epi, in, l, p, out, items, skip),
            .iq2xxs => return iq2Run(g.iq2xxs orelse return error.FormatNotLoaded, s, false, epi, in, l, p, out, items, skip),
            .bf16 => return (g.bf16 orelse return error.FormatNotLoaded).run(s, false, epi, in, l, p, out, items, skip),
            .mxfp4 => return (g.mxfp4 orelse return error.FormatNotLoaded).run(s, false, epi, in, l, p, out, items, skip),
        }
    }

    /// Prompt rows: `items` bounds the plan, `pairs` its picks; `tile` 16 or 64 (EXL3 only); `skip` an expert or -1.
    pub fn prompt(g: Grouped, s: Stream, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, pairs: usize, tile: usize, skip: i32) !void {
        if (l.after and l.format != .exl3) return error.OptionNotBuilt; // the clamp-after order is built for EXL3 only
        switch (l.format) {
            .exl3 => return (g.exl3 orelse return error.FormatNotLoaded).run(s, epi, in, l, p, out, items, pairs, tile, skip),
            .affine4 => {
                const a = g.affine4 orelse return error.FormatNotLoaded;
                if (epi == .down_f32) return error.EpilogueNotBuilt;
                if (skip >= 0 or l.limit != 0) return error.OptionNotBuilt;
                const up = epi == .up;
                const nb = (if (up) l.width else l.dims) / 32;
                const w = Affine4Experts.view(l, up);
                return a.runPrompt(s, up, up and l.swiglu, in.x, in.stride, if (up) in.slots else 0, w.ptr, w.kg, nb, p, out, w.n, items);
            },
            .affine3 => {
                const a = g.affine3 orelse return error.FormatNotLoaded;
                if (epi == .down_f32) return error.EpilogueNotBuilt;
                if (skip >= 0 or l.limit != 0 or !l.swiglu) return error.OptionNotBuilt;
                return a.runPrompt(s, epi == .up, in, l, p, out, items);
            },
            .fp8g => return (g.fp8g orelse return error.FormatNotLoaded).run(s, epi, in, l, p, true, out, items, skip),
            .nvfp4 => return (g.nvfp4 orelse return error.FormatNotLoaded).runPromptPairs(s, epi, in, l, p, out, items, pairs, skip),
            .nvfp4_csf0 => return (g.nvfp4_csf0 orelse return error.FormatNotLoaded).runPrompt(s, epi, in, l, p, out, items, skip),
            .iq2xxs => return iq2Run(g.iq2xxs orelse return error.FormatNotLoaded, s, true, epi, in, l, p, out, items, skip),
            .bf16 => return (g.bf16 orelse return error.FormatNotLoaded).run(s, true, epi, in, l, p, out, items, skip),
            .mxfp4 => return (g.mxfp4 orelse return error.FormatNotLoaded).run(s, true, epi, in, l, p, out, items, skip),
        }
    }
};

/// TF_SM103_EXPERTS=0 keeps the plain NVFP4 and FP8 expert kernels on every GPU; unset or anything else lets an
/// sm_100 .. sm_109 image run their sm_103 forms (the same bits).
pub fn sm103Enabled() bool {
    return !off(std.c.getenv("TF_SM103_EXPERTS"));
}

/// An opt-out switch's text: exactly "0" turns it off.
fn off(v: ?[*:0]const u8) bool {
    return if (v) |x| std.mem.eql(u8, std.mem.span(x), "0") else false;
}

/// An entry of the module when its SASS is datacenter Blackwell's (sm_100 .. sm_109), else an error.
fn sm103Function(mod: Module, name: [:0]const u8) !Function {
    const f = try mod.function(name);
    if (!datacenterBlackwell(try f.attribute(.binary_version))) return error.NotDatacenterBlackwell;
    return f;
}

/// A function's binary version (SASS major * 10 + minor) is sm_100 .. sm_109's.
pub fn datacenterBlackwell(sass: c_int) bool {
    return sass >= 100 and sass <= 109;
}

/// Pairs a prompt item holds, per format (the Python engines' prompt tiles).
pub fn promptTile(f: Format) usize {
    return switch (f) {
        .affine4, .affine3, .fp8g, .nvfp4, .nvfp4_csf0, .exl3, .iq2xxs, .bf16, .mxfp4 => 64,
    };
}

/// IQ2_XXS experts (ggml.cu): relu^2 up, down to fp32 or bf16; packed by Iq2xxsExperts.pack from the raw blocks.
pub const Iq2xxsExperts = ggml.Kernels;

fn iq2Run(k: *const Iq2xxsExperts, s: Stream, prompt: bool, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32) !void {
    if (l.limit != 0) return error.OptionNotBuilt;
    const up = epi == .up;
    const o: ggml.Out = switch (epi) {
        .up => .relu2,
        .down_f32 => .f32,
        .down_bf16 => .bf16,
    };
    const n = if (up) l.width else l.dims;
    const kk = if (up) l.dims else l.width;
    return k.experts(s, prompt, .iq2xxs, o, in.x, in.stride, if (up) in.slots else 0, if (up) l.up else l.down, n, kk, p, out, items, skip);
}

fn int(x: usize) c_int {
    return @intCast(x);
}

/// MLX affine-4 experts (experts.cu, experts_prefill.cu, experts_pack.cu): relu^2 up, down to fp32 or bf16 sums.
pub const Affine4Experts = struct {
    up_fn: Function,
    down_fn: Function,
    pair_fn: Function,
    pre_up_fn: Function,
    pre_down_fn: Function,
    pre_pair_fn: Function,
    pack_fn: Function,
    resident: [3]usize, // blocks the decode up, down and pair kernels fill: per SM times SMs

    pub const prompt_smem: u32 = 38400; // Pre<64, 1, 2, 2, 4>: three stages of 800 uint4
    pub const pair_prompt_smem: u32 = 34816; // Pre<64, 2, 2, 2, 4>: two stages of 1088 uint4

    /// The instances' names (cuobjdump -symbols of the experts, experts_prefill and experts_pack fatbins).
    pub const symbols = struct {
        pub const up = "_ZN10tf_experts13expert_kernelILi64ELi1ELi1ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif";
        pub const down = "_ZN10tf_experts13expert_kernelILi64ELi1ELi0ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif";
        pub const pair = "_ZN10tf_experts13expert_kernelILi64ELi2ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif";
        pub const pre_up = "_ZN18tf_experts_prefill14prefill_kernelILi64ELi1ELi1ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif";
        pub const pre_down = "_ZN18tf_experts_prefill14prefill_kernelILi64ELi1ELi3ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif";
        pub const pre_pair = "_ZN18tf_experts_prefill14prefill_kernelILi64ELi2ELi2ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif";
        pub const pack = "_ZN15tf_experts_pack11pack_kernelILi2EEEvPKjPKtS4_Pjiiiiii";
    };

    /// From loaded experts, experts_prefill and experts_pack modules.
    pub fn resolve(decode_mod: Module, prompt_mod: Module, pack_mod: Module, sms: usize) !Affine4Experts {
        var a: Affine4Experts = undefined;
        a.up_fn = try decode_mod.function(symbols.up);
        a.down_fn = try decode_mod.function(symbols.down);
        a.pair_fn = try decode_mod.function(symbols.pair);
        a.pre_up_fn = try prompt_mod.function(symbols.pre_up);
        a.pre_down_fn = try prompt_mod.function(symbols.pre_down);
        a.pre_pair_fn = try prompt_mod.function(symbols.pre_pair);
        a.pack_fn = try pack_mod.function(symbols.pack);
        try a.pre_up_fn.allowDynamicShared(prompt_smem);
        try a.pre_down_fn.allowDynamicShared(prompt_smem);
        try a.pre_pair_fn.allowDynamicShared(pair_prompt_smem);
        a.resident = .{ @max(1, try a.up_fn.occupancy(128, 0)) * sms, @max(1, try a.down_fn.occupancy(128, 0)) * sms, @max(1, try a.pair_fn.occupancy(128, 0)) * sms };
        return a;
    }

    /// The table a call reads: up takes D inputs to NI outputs, down NI to D; K in groups of 64.
    fn view(l: Layer, up: bool) struct { ptr: u64, kg: usize, n: usize } {
        return if (up) .{ .ptr = l.up, .kg = l.dims / 64, .n = l.width } else .{ .ptr = l.down, .kg = l.width / 64, .n = l.dims };
    }

    pub fn argsOf(x: u64, x_stride: usize, slots: usize, w: u64, kg: usize, nb: usize, p: Plan, out: u64, n: usize) launch_.Args {
        var a: launch_.Args = .{};
        a.add(x);
        a.add(int(x_stride));
        a.add(int(slots));
        a.add(w);
        a.add(int(kg));
        a.add(int(nb));
        for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
        a.add(int(n));
        a.add(@as(f32, 0.0));
        return a;
    }

    /// experts.run (decode form): `up` takes token rows (relu^2, or SwiGLU over a `pair` table), else pair rows to f32.
    pub fn run(e: *const Affine4Experts, s: Stream, up: bool, pair: bool, x: u64, x_stride: usize, slots: usize, w: u64, kg: usize, nb: usize, p: Plan, out: u64, n: usize, max_units: usize) !void {
        const which: usize = if (!up) 1 else if (pair) 2 else 0;
        const grid = @min((max_units + 3) / 4, e.resident[which]);
        if (grid < 1) return;
        var a = argsOf(x, x_stride, slots, w, kg, nb, p, out, n);
        const cfg: launch_.Config = .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 128 }, .shared = 0 };
        try launch_.launch(if (!up) e.down_fn else if (pair) e.pair_fn else e.up_fn, cfg, s, &a);
    }

    /// experts.prefill: 64 pairs x 128 columns a CTA; `up` relu^2 (or SwiGLU over a `pair` table), else bf16 sums.
    pub fn runPrompt(e: *const Affine4Experts, s: Stream, up: bool, pair: bool, x: u64, x_stride: usize, slots: usize, w: u64, kg: usize, nb: usize, p: Plan, out: u64, n: usize, max_items: usize) !void {
        const grid = max_items * ((nb + 3) / 4);
        if (grid < 1) return;
        var a = argsOf(x, x_stride, slots, w, kg, nb, p, out, n);
        const smem: u32 = if (up and pair) pair_prompt_smem else prompt_smem;
        const cfg: launch_.Config = .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 256 }, .shared = smem };
        try launch_.launch(if (!up) e.pre_down_fn else if (pair) e.pre_pair_fn else e.pre_up_fn, cfg, s, &a);
    }

    /// experts.make: e experts' MLX words (n, k/8), scales and biases (n, k/64) on the device into `out`'s blocks.
    pub fn pack(e: *const Affine4Experts, s: Stream, words: u64, scales: u64, biases: u64, out: u64, count: usize, n: usize, k: usize) !void {
        return e.packInto(s, words, scales, biases, out, count, n, k, 1, 0);
    }

    /// pack into the `mi`-th of `m` interleaved tables ([E][n/32][k/64][m][288]): gate then up for the pair form.
    pub fn packInto(e: *const Affine4Experts, s: Stream, words: u64, scales: u64, biases: u64, out: u64, count: usize, n: usize, k: usize, m: usize, mi: usize) !void {
        const kg = k / 64;
        const nb = n / 32;
        var a: launch_.Args = .{};
        for ([_]u64{ words, scales, biases, out }) |v| a.add(v);
        for ([_]usize{ n, k / 8, kg, nb, m, mi }) |v| a.add(int(v));
        try launch_.launch(e.pack_fn, .{ .grid = .{ .x = @intCast(kg), .y = @intCast(nb), .z = @intCast(count) }, .block = .{ .x = 288 } }, s, &a);
    }

    /// Bytes of e experts' blocks for n outputs from k inputs ([E][n/32][k/64][288] int32).
    pub fn bytes(count: usize, n: usize, k: usize) usize {
        return count * (n / 32) * (k / 64) * 288 * 4;
    }

    /// Bytes of e experts' gate-and-up pair tables ([E][n/32][k/64][2][288] int32).
    pub fn pairBytes(count: usize, n: usize, k: usize) usize {
        return 2 * bytes(count, n, k);
    }
};

pub const RowsExperts = @import("experts_rows.zig").RowsExperts;

/// Block-FP8 experts (fp8/experts.cu): the Python packing, kernels and grid choice, decode and prompt forms.
pub const Fp8Experts = struct {
    mod: Module,
    fns: [2][3]Function, // decode, prompt; by Epi
    resident: [2][3]usize, // blocks the grid may hold: per SM times SMs
    fast: Gated(Fast) = .{}, // fp8_expert_fast: the decode form's sm_103 copy (e4m3 cvt, f32x2 fma), the same bits

    pub const cols = 32; // output columns a warp
    pub const block = 128; // the checkpoint's scale block, both ways

    pub const symbols = struct {
        pub const gate_up = "_ZN14tf_fp8_experts17fp8_expert_kernelILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
        pub const down_f32 = "_ZN14tf_fp8_experts17fp8_expert_kernelILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
        pub const down_bf16 = "_ZN14tf_fp8_experts17fp8_expert_kernelILi1ELi3ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
        pub const p_gate_up = "_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi2ELi2ELi2ELi2EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
        pub const p_down_f32 = "_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi1ELi0ELi4ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
        pub const p_down_bf16 = "_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi1ELi3ELi4ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
        /// fp8_expert_fast, by Epi (fp8_experts.cu): gate_up, down_f32, down_bf16's decode forms on sm_100 .. sm_109.
        pub const fast = [3][:0]const u8{
            "_ZN14tf_fp8_experts15fp8_expert_fastILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
            "_ZN14tf_fp8_experts15fp8_expert_fastILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
            "_ZN14tf_fp8_experts15fp8_expert_fastILi1ELi3ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
        };
        pub const fast_up_w1 = "_ZN14tf_fp8_experts15fp8_expert_fastILi2ELi2ELi1EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
        pub const fast_up_sk4 = "tf_fp8_expert_fast_up_sk4";
        pub const fast_down_bf16_sk4 = "tf_fp8_expert_fast_down_bf16_sk4";
        pub const fast_pf4 = [3][:0]const u8{
            "tf_fp8_expert_fast_up_pf4",
            "tf_fp8_expert_fast_down_f32_pf4",
            "tf_fp8_expert_fast_down_bf16_pf4",
        };
        pub const prompt_cw4 = [3][:0]const u8{
            "tf_fp8_expert_prompt_up_cw4",
            "tf_fp8_expert_prompt_down_f32_cw4",
            "tf_fp8_expert_prompt_down_bf16_cw4",
        };
    };

    /// The decode form's sm_103 copies and the blocks they may hold (TF_SM103_EXPERTS).
    pub const Fast = struct {
        fns: [3]Function,
        resident: [3]usize,
        up_w1: ?Function = null,
        up_w1_resident: usize = 0,
        up_sk4: ?Function = null,
        up_sk4_resident: usize = 0,
        down_bf16_sk4: ?Function = null,
        down_bf16_sk4_resident: usize = 0,
        pf4: ?[3]Function = null,
        prompt_cw4: ?[3]Function = null,
        sms: usize = 0,
    };

    fn pf4Enabled() bool {
        return !off(std.c.getenv("TF_FP8_PF4"));
    }

    fn promptCw4Enabled() bool {
        return !off(std.c.getenv("TF_FP8_PROMPT_CW4"));
    }

    fn resolveTriple(mod: Module, names: [3][:0]const u8) ![3]Function {
        var f: [3]Function = undefined;
        for (names, &f) |name, *x| x.* = try sm103Function(mod, name);
        return f;
    }

    fn resolveFast(mod: Module, sms: usize) !Fast {
        var x: Fast = .{ .fns = undefined, .resident = undefined, .sms = sms };
        for (symbols.fast, &x.fns, &x.resident) |name, *f, *r| {
            f.* = try sm103Function(mod, name);
            r.* = @max(1, try f.occupancy(128, 0)) * sms;
        }
        if (sm103Function(mod, symbols.fast_up_w1)) |w1| {
            x.up_w1 = w1;
            x.up_w1_resident = @max(1, try w1.occupancy(32, 0)) * sms;
        } else |_| {}
        if (sm103Function(mod, symbols.fast_up_sk4)) |sk4| {
            x.up_sk4 = sk4;
            x.up_sk4_resident = @max(1, try sk4.occupancy(128, 0)) * sms;
        } else |_| {}
        if (sm103Function(mod, symbols.fast_down_bf16_sk4)) |dsk4| {
            x.down_bf16_sk4 = dsk4;
            x.down_bf16_sk4_resident = @max(1, try dsk4.occupancy(128, 0)) * sms;
        } else |_| {}
        if (pf4Enabled()) x.pf4 = resolveTriple(mod, symbols.fast_pf4) catch null;
        if (promptCw4Enabled()) x.prompt_cw4 = resolveTriple(mod, symbols.prompt_cw4) catch null;
        return x;
    }

    pub fn load(d: *const Driver, sms: usize) !Fp8Experts {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.fp8_experts);
        errdefer mod.unload();
        var e: Fp8Experts = .{ .mod = mod, .fns = undefined, .resident = undefined };
        const names = [2][3][:0]const u8{ .{ symbols.gate_up, symbols.down_f32, symbols.down_bf16 }, .{ symbols.p_gate_up, symbols.p_down_f32, symbols.p_down_bf16 } };
        for (names, 0..) |set, i| for (set, 0..) |name, j| {
            e.fns[i][j] = try mod.function(name);
            e.resident[i][j] = @max(1, try e.fns[i][j].occupancy(128, 0)) * sms;
        };
        if (sm103Enabled()) e.fast = if (resolveFast(mod, sms)) |x| .of(x) else |_| .{};
        return e;
    }

    pub fn unload(e: *Fp8Experts) void {
        e.mod.unload();
    }

    /// One call of fp8/experts.py's _run on a plan of at most `items` items.
    pub fn run(e: *const Fp8Experts, s: Stream, epi: Epi, in: Rows, l: Layer, p: Plan, prompt: bool, out: u64, items: usize, skip: i32) !void {
        return e.runOpts(s, epi, in, l, p, prompt, out, items, skip, false);
    }

    pub fn runSplitK(e: *const Fp8Experts, s: Stream, epi: Epi, in: Rows, l: Layer, p: Plan, prompt: bool, out: u64, items: usize, skip: i32, split_k: bool) !void {
        return e.runOpts(s, epi, in, l, p, prompt, out, items, skip, split_k);
    }

    fn runOpts(e: *const Fp8Experts, s: Stream, epi: Epi, in: Rows, l: Layer, p: Plan, prompt: bool, out: u64, items: usize, skip: i32, split_k: bool) !void {
        const gate = epi == .up;
        const kg = (if (gate) l.dims else l.width) / 32;
        const nb = (if (gate) l.width else l.dims) / cols;
        const n = if (gate) l.width else l.dims;
        const pi: usize = @intFromBool(prompt);
        const ei: usize = @backingInt(epi);
        const fast: ?*const Fast = e.fast.get();
        const use_prompt_cw4 = prompt and fast != null and fast.?.prompt_cw4 != null and nb % 4 == 0 and kg % 4 == 0 and kg >= 4;
        const use_up_sk4 = !prompt and split_k and gate and fast != null and fast.?.up_sk4 != null and kg % 16 == 0 and kg >= 32;
        const use_dn_sk4 = !prompt and split_k and epi == .down_bf16 and fast != null and fast.?.down_bf16_sk4 != null and kg % 16 == 0 and kg >= 16;
        const use_sk4 = use_up_sk4 or use_dn_sk4;
        // pf4 1-warp/CTA zero-SMEM L2::256B wins cleanly on down projections (M=1, 16 warps/SM, +3% C16);
        // gate-up (M=2) keeps up_sk4 / fp8_expert_fast so mid-batch decode avoids lower-occupancy stalls.
        const use_pf4 = !prompt and !gate and !use_sk4 and fast != null and fast.?.pf4 != null and kg % 4 == 0 and kg >= 4;
        const use_w1 = !prompt and !use_sk4 and !use_pf4 and gate and fast != null and fast.?.up_w1 != null and items * nb <= fast.?.sms * 2;
        const resident = if (use_up_sk4) fast.?.up_sk4_resident else if (use_dn_sk4) fast.?.down_bf16_sk4_resident else if (use_w1) fast.?.up_w1_resident else if (!prompt and fast != null) fast.?.resident[ei] else e.resident[pi][ei];
        const grid: usize = if (use_prompt_cw4) items * (nb / 4) else if (prompt) @min(items * (nb / @as(usize, if (gate) 2 else 4)), resident) else if (use_pf4) items * nb else if (use_sk4 or use_w1) @min(items * nb, resident) else @min((items * nb + 3) / 4, resident);
        if (grid < 1) return;
        var a: launch_.Args = .{};
        a.add(in.x);
        a.add(@as(i32, @intCast(in.stride)));
        a.add(@as(i32, @intCast(if (gate) in.slots else 0)));
        a.add(if (gate) l.up else l.down);
        a.add(if (gate) l.up_scale else l.down_scale);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(n)));
        a.add(if (gate) l.limit else @as(f32, 0.0));
        a.add(skip);
        const f = if (use_prompt_cw4) fast.?.prompt_cw4.?[ei] else if (use_up_sk4) fast.?.up_sk4.? else if (use_dn_sk4) fast.?.down_bf16_sk4.? else if (use_pf4) fast.?.pf4.?[ei] else if (use_w1) fast.?.up_w1.? else if (!prompt and fast != null) fast.?.fns[ei] else e.fns[pi][ei];
        const block_x: u32 = if (use_pf4 or use_w1) 32 else 128;
        try launch_.launch(f, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = block_x, .y = 1, .z = 1 } }, s, &a);
    }

    /// e4m3 [n, k] of one expert as int32 [n/32][k/32][32][2][4]: lane (gq, t)'s half h, tile j (fp8/experts.py pack).
    pub fn packOne(out: []u32, w: []const u8, n: usize, k: usize) void {
        std.debug.assert(n % block == 0 and k % block == 0 and out.len == n * k / 4 and w.len == n * k);
        const words = std.mem.bytesAsSlice(u32, @as([]align(1) const u8, w));
        var i: usize = 0;
        for (0..n / cols) |cb| for (0..k / 32) |g| for (0..8) |gq| for (0..4) |t| for (0..2) |h| for (0..4) |j| {
            const row = cb * cols + j * 8 + gq;
            out[i] = words[row * (k / 4) + g * 8 + h * 4 + t];
            i += 1;
        };
    }

    /// Gate and up interleaved per (column block, k32 group) as make() stacks them: [n/32][k/32][2][32][2][4].
    pub fn packGateUp(gpa: std.mem.Allocator, out: []u32, gate: []const u8, up: []const u8, n: usize, k: usize) !void {
        const half = n * k / 4;
        std.debug.assert(out.len == 2 * half);
        const g = try gpa.alloc(u32, half);
        defer gpa.free(g);
        const u = try gpa.alloc(u32, half);
        defer gpa.free(u);
        packOne(g, gate, n, k);
        packOne(u, up, n, k);
        const unit = 32 * 2 * 4; // a lane block of one k32 group
        for (0..half / unit) |b| {
            @memcpy(out[(2 * b) * unit ..][0..unit], g[b * unit ..][0..unit]);
            @memcpy(out[(2 * b + 1) * unit ..][0..unit], u[b * unit ..][0..unit]);
        }
    }
};

/// NVFP4 experts (nvfp4_experts.cu): decode rows 16 pairs at a time; prompt rows staged, 64 pairs a CTA.
pub const Nvfp4Experts = struct {
    mod: Module,
    fns: [7]Function, // by Epi, then relu^2 up, then experts_waves.zig's
    resident: [7]usize, // blocks the grid may hold: per SM times SMs
    prompt_fns: [3]Function, // relu^2 up, SwiGLU gate-up, bf16 sums down
    pair_fns: [2]Function, // paired prompt SwiGLU gate-up and bf16 down, 128 pairs an item
    fact_fns: [2]Function, // the decode form's sums on prompt tiles: SwiGLU gate-up, fp32 down
    warps: usize = 4,
    sm103: Gated(Sm103) = .{}, // the sm_103 decode entries, when the image has them for this GPU (TF_SM103_EXPERTS)
    prompt_fast: Gated([3]Function) = .{}, // prompt_fns' sm_103 forms (the e2m1 / e4m3 cvt), the same bits

    pub const cols = 32; // output columns a block
    pub const words = 144; // int32 a (32 columns, 32 inputs) block: 128 code words, then 16 of e4m3 scales

    pub const symbols = struct {
        pub const gate_up = "_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
        pub const down_f32 = "_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
        pub const down_bf16 = "_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi1ELi3ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
        pub const up_relu2 = "_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi1ELi1ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
        pub const prompt = [3][:0]const u8{ "tf_nvfp4_prompt_relu2", "tf_nvfp4_prompt_swiglu", "tf_nvfp4_prompt_down" };
        pub const fact = [2][:0]const u8{ "tf_nvfp4_fact_swiglu", "tf_nvfp4_fact_down_f32" };
        pub const pair_prompt = [2][:0]const u8{ "tf_nvfp4_pair_prompt_swiglu", "tf_nvfp4_pair_prompt_down" };
        pub const prompt_fast = [3][:0]const u8{ "tf_nvfp4_prompt_relu2_fast", "tf_nvfp4_prompt_swiglu_fast", "tf_nvfp4_prompt_down_fast" };
    };

    /// The fact entries' warps a CTA (32-column blocks): SwiGLU gate-up, fp32 down; their parts, 2 and 1.
    pub const fact_wn = [2]usize{ 4, 8 };

    /// The prompt entries' warps (32-column blocks) a CTA: relu^2 up, SwiGLU gate-up, down (GB10's fastest tiles).
    pub const prompt_wn = [3]usize{ 8, 4, 8 };
    pub const pair_prompt_wn = [2]usize{ 4, 8 };

    pub fn promptSmem(parts: usize, wn: usize) u32 {
        return prompt_layout.promptSmem(parts, wn);
    }

    pub fn decodeWarps(value: ?[]const u8) !usize {
        const selected = @import("sys").environment.parse("TF_NVFP4_DECODE_WARPS", value) catch return error.BadExpertWarps;
        return if (selected) |index| @as(usize, if (index == 0) 1 else 4) else 4;
    }

    pub fn load(d: *const Driver, sms: usize) !Nvfp4Experts {
        const value = @import("sys").environment.rawText("TF_NVFP4_DECODE_WARPS");
        return loadWarps(d, sms, try decodeWarps(value));
    }

    /// Every warp owns independent tiles; changing CTA grouping preserves each tile's arithmetic.
    pub fn loadWarps(d: *const Driver, sms: usize, warps: usize) !Nvfp4Experts {
        if (warps != 1 and warps != 4) return error.BadExpertWarps;
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.nvfp4_experts);
        errdefer mod.unload();
        var e: Nvfp4Experts = .{ .mod = mod, .fns = undefined, .resident = undefined, .prompt_fns = undefined, .pair_fns = undefined, .fact_fns = undefined, .warps = warps };
        for ([_][:0]const u8{ symbols.gate_up, symbols.down_f32, symbols.down_bf16, symbols.up_relu2 } ++ @import("experts_waves.zig").symbols, 0..) |name, i| {
            var narrow: [256]u8 = undefined;
            const selected = if (warps == 1) blk: {
                const marker = std.mem.indexOf(u8, name, "ELi4E") orelse return error.MissingSymbol;
                @memcpy(narrow[0..name.len], name);
                narrow[marker + 3] = '1';
                narrow[name.len] = 0;
                break :blk narrow[0..name.len :0];
            } else name;
            e.fns[i] = try mod.function(selected);
            e.resident[i] = @max(1, try e.fns[i].occupancy(@intCast(warps * 32), 0)) * sms;
        }
        for (symbols.prompt, &e.prompt_fns, [3]usize{ 1, 2, 1 }, prompt_wn) |name, *f, parts, wn| {
            f.* = try mod.function(name);
            try f.allowDynamicShared(prompt_layout.promptSmem(parts, wn));
        }
        for (symbols.pair_prompt, &e.pair_fns, [2]usize{ 2, 1 }, pair_prompt_wn) |name, *f, parts, wn| {
            f.* = try mod.function(name);
            try f.allowDynamicShared(prompt_layout.pairPromptSmem(parts, wn));
        }
        for (symbols.fact, &e.fact_fns, [2]usize{ 2, 1 }, fact_wn) |name, *f, parts, wn| {
            f.* = try mod.function(name);
            try f.allowDynamicShared(prompt_layout.promptSmem(parts, wn));
        }
        if (sm103Enabled()) {
            // the decode entries replace the 4-warp form only: TF_NVFP4_DECODE_WARPS=1 keeps its own kernels
            if (warps == 4) e.sm103 = if (Sm103.resolve(mod, sms)) |x| .of(x) else |_| .{};
            e.prompt_fast = if (resolvePromptFast(mod)) |x| .of(x) else |_| .{};
        }
        return e;
    }

    fn resolvePromptFast(mod: Module) ![3]Function {
        var f: [3]Function = undefined;
        for (symbols.prompt_fast, &f, [3]usize{ 1, 2, 1 }, prompt_wn) |name, *x, parts, wn| {
            x.* = try sm103Function(mod, name);
            try x.allowDynamicShared(prompt_layout.promptSmem(parts, wn));
        }
        return f;
    }

    /// nvfp4_experts.cu's sm_103 decode rows: Swap-AB mma (the weights' columns its rows, 8 decode rows its columns),
    /// a ring of cp.async stages a warp across units, the e2m1 and e4m3 cvt of native images; the decode form's bits.
    /// Wide: 4 stages, a group an iteration; deep: 16 stages, 4 groups an iteration, for calls of few blocks.
    /// Split (TF_NVFP4_SPLIT): 4 warps share each 8-row half of a block, each a quarter of its k32 groups' products,
    /// then each thread one fp32 chain in group order; the decode bits again, for a shared expert's calls.
    pub const Sm103 = struct {
        fns: [2][4]Function, // wide, deep; by run's entry index (SwiGLU, fp32 down, bf16 down, relu^2 up)
        resident: [2][4]usize,
        reg: ?[4]Function = null, // zero-SMEM L2::256B PF=4 1-warp/CTA decode (TF_NVFP4_REG)
        reg8_up: ?Function = null, // zero-SMEM L2::256B PF=8 1-warp/CTA SwiGLU for low-unit C1 decode
        sms: usize,
        split: ?[4]Function = null, // by the same index; null without the entries or under TF_NVFP4_SPLIT=0
        split_resident: [4]usize = @splat(0),

        pub const entries = [2][4][:0]const u8{
            .{ "tf_nvfp4_decode_swiglu", "tf_nvfp4_decode_down_f32", "tf_nvfp4_decode_down_bf16", "tf_nvfp4_decode_relu2" },
            .{ "tf_nvfp4_decode_swiglu_deep", "tf_nvfp4_decode_down_f32_deep", "tf_nvfp4_decode_down_bf16_deep", "tf_nvfp4_decode_relu2_deep" },
        };
        pub const reg_entries = [4][:0]const u8{
            "tf_nvfp4_decode_swiglu_reg",
            "tf_nvfp4_decode_down_f32_reg",
            "tf_nvfp4_decode_down_bf16_reg",
            "tf_nvfp4_decode_relu2_reg",
        };
        pub const reg8_up_entry: [:0]const u8 = "tf_nvfp4_decode_swiglu_reg8";
        pub const split_entries = [4][:0]const u8{ "tf_nvfp4_split_swiglu", "tf_nvfp4_split_down_f32", "tf_nvfp4_split_down_bf16", "tf_nvfp4_split_relu2" };
        pub const stages = [2]usize{ 4, 16 };
        pub const deep_groups = 4; // k32 groups a deep iteration: K / 32 a multiple of it
        pub const split_warps = 4; // warps sharing a split unit's groups: K / 32 at least this
        pub const split_items = 2; // plan bounds the split form takes: a shared expert's one or two items

        /// Dynamic shared bytes: 4 warps' rings, a stage `parts` blocks of 36 uint4 and 16 rows' inputs (64 uint4).
        pub fn smem(parts: usize, depth: usize) u32 {
            return @intCast(4 * stages[depth] * (parts * 36 + 64) * 16);
        }

        /// The split form's dynamic shared bytes (split_smem_bytes<M, 4, 4>): 4 warps' rings of 4 stages of `parts`
        /// blocks and 8 rows' inputs (32 uint4), then two rounds of 4 groups' products (float2) and scales.
        pub fn splitSmem(parts: usize) u32 {
            return @intCast(4 * 4 * (parts * 36 + 32) * 16 + 2 * 4 * (8 * parts) * 32 * 8 + 2 * 4 * (64 * parts) * 4);
        }

        /// Blocks (items x 32-column blocks) a split call may hold: up to 2.5 a SM.
        pub fn splitUnits(sms: usize) usize {
            return sms * 5 / 2;
        }

        /// The form a call of at most `items` items, `units` blocks and `kg` k32 groups takes on `sms` SMs (GB300
        /// cold-L2 timings): split for a shared expert's few items, deep below 4 blocks a SM, wide otherwise.
        pub fn pick(items: usize, units: usize, kg: usize, sms: usize, split: bool) enum { wide, deep, split } {
            if (split and items <= split_items and units <= splitUnits(sms) and kg >= split_warps) return .split;
            return if (units < 4 * sms and kg % deep_groups == 0) .deep else .wide;
        }

        /// The entries when the module has them and its SASS is datacenter Blackwell's (sm_100 .. sm_109).
        fn resolve(mod: Module, sms: usize) !Sm103 {
            var x: Sm103 = .{ .fns = undefined, .resident = undefined, .sms = sms };
            for (entries, 0..) |set, v| for (set, 0..) |name, i| {
                const f = try sm103Function(mod, name);
                const need = smem(if (i == 0) 2 else 1, v);
                try f.allowDynamicShared(need);
                x.fns[v][i] = f;
                x.resident[v][i] = @max(1, try f.occupancy(128, need)) * sms;
            };
            if (regEnabled()) {
                x.reg = resolveReg(mod) catch null;
                x.reg8_up = sm103Function(mod, reg8_up_entry) catch null;
            }
            if (splitEnabled()) x.split = resolveSplit(mod, sms, &x.split_resident) catch null;
            return x;
        }

        fn resolveReg(mod: Module) ![4]Function {
            var f: [4]Function = undefined;
            for (reg_entries, &f) |name, *x| x.* = try sm103Function(mod, name);
            return f;
        }

        fn resolveSplit(mod: Module, sms: usize, resident: *[4]usize) ![4]Function {
            var f: [4]Function = undefined;
            for (split_entries, &f, resident, 0..) |name, *x, *r, i| {
                x.* = try sm103Function(mod, name);
                const need = splitSmem(if (i == 0) 2 else 1);
                try x.allowDynamicShared(need);
                r.* = @max(1, try x.occupancy(128, need)) * sms;
            }
            return f;
        }
    };

    /// TF_NVFP4_SPLIT=0 keeps a shared expert's calls on the deep or wide form; unset or anything else lets them split
    /// (the same bits either way).
    pub fn splitEnabled() bool {
        return !off(std.c.getenv("TF_NVFP4_SPLIT"));
    }

    pub fn regEnabled() bool {
        return !off(std.c.getenv("TF_NVFP4_REG"));
    }

    pub fn unload(e: *Nvfp4Experts) void {
        e.mod.unload();
    }

    /// One call of nvfp4/experts.py's _run on a plan of at most `items` items.
    pub fn run(e: *const Nvfp4Experts, s: Stream, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32) !void {
        const gate = epi == .up;
        const kg = (if (gate) l.dims else l.width) / 32;
        const nb = (if (gate) l.width else l.dims) / cols;
        const ei: usize = if (gate and l.relu2) 3 else @backingInt(epi);
        const units = items * nb;
        // the sm_103 rows read inputs 8 bytes at a time: rows 16-byte aligned (the engines' always are)
        const fast: ?*const Sm103 = if (e.sm103.get()) |x| (if (in.x % 16 == 0 and in.stride % 8 == 0) x else null) else null;
        const form = if (fast) |x| Sm103.pick(items, units, kg, x.sms, x.split != null) else .wide;
        const reg_shape = l.dims >= 2048 and l.width >= 1024;
        const use_reg8 = fast != null and reg_shape and form == .deep and ei == 0 and fast.?.reg8_up != null and kg % 8 == 0 and kg >= 8;
        const use_reg4 = fast != null and reg_shape and form != .split and !use_reg8 and fast.?.reg != null and kg % 4 == 0 and kg >= 4;
        const use_reg = use_reg8 or use_reg4;
        const grid = if (use_reg) units else if (fast) |x| switch (form) {
            .split => @min(2 * units, x.split_resident[ei]),
            .deep => @min((units + 3) / 4, x.resident[1][ei]),
            .wide => @min((units + 3) / 4, x.resident[0][ei]),
        } else @min((items * nb + e.warps - 1) / e.warps, e.resident[ei]);
        if (grid < 1) return;
        var a: launch_.Args = .{};
        a.add(in.x);
        a.add(@as(i32, @intCast(in.stride)));
        a.add(@as(i32, @intCast(if (gate) in.slots else 0)));
        a.add(if (gate) l.up else l.down);
        a.add(if (gate) l.up_scale else l.down_scale);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(if (gate) l.width else l.dims)));
        a.add(if (gate) l.limit else @as(f32, 0.0));
        a.add(skip);
        if (use_reg) {
            const fn_reg = if (use_reg8) fast.?.reg8_up.? else fast.?.reg.?[ei];
            return launch_.launch(fn_reg, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &a);
        }
        if (fast) |x| {
            const parts: usize = if (ei == 0) 2 else 1;
            const cfg: launch_.Config = .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 }, .shared = switch (form) {
                .split => Sm103.splitSmem(parts),
                .deep => Sm103.smem(parts, 1),
                .wide => Sm103.smem(parts, 0),
            } };
            return launch_.launch(switch (form) {
                .split => x.split.?[ei],
                .deep => x.fns[1][ei],
                .wide => x.fns[0][ei],
            }, cfg, s, &a);
        }
        try launch_.launch(e.fns[ei], .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = @intCast(e.warps * 32), .y = 1, .z = 1 } }, s, &a);
    }

    /// Prompt rows on a plan of at most `items` items of 64 pairs: up (relu^2 or SwiGLU by the layer), bf16 sums down.
    pub fn runPrompt(e: *const Nvfp4Experts, s: Stream, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32) !void {
        return e.runPromptPairs(s, epi, in, l, p, out, items, 0, skip);
    }

    pub fn runPromptPairs(e: *const Nvfp4Experts, s: Stream, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, pairs: usize, skip: i32) !void {
        if (epi == .down_f32) return error.EpilogueNotBuilt;
        const gate = epi == .up;
        const parts: usize = if (gate and !l.relu2) 2 else 1;
        const kg = (if (gate) l.dims else l.width) / 32;
        const nb = (if (gate) l.width else l.dims) / cols;
        if (items < 1) return;
        const fast: ?*const Sm103 = if (e.sm103.get()) |x| (if (in.x % 16 == 0 and in.stride % 8 == 0) x else null) else null;
        // Sparse prompt batches (average <= 8 routed pairs/expert, e.g. short prompts or C16 verify) run 2x+ faster on
        // the zero-SMEM L2::256B 1-warp/CTA kernel than staging 64-row tiles in SMEM, with identical FP32 sum order.
        const use_reg_prompt = fast != null and fast.?.reg != null and l.dims >= 2048 and l.width >= 1024 and pairs > 0 and l.experts > 0 and pairs <= l.experts * 8 and kg % 4 == 0 and kg >= 4;
        var a: launch_.Args = .{};
        a.add(in.x);
        a.add(@as(i32, @intCast(in.stride)));
        a.add(@as(i32, @intCast(if (gate) in.slots else 0)));
        a.add(if (gate) l.up else l.down);
        a.add(if (gate) l.up_scale else l.down_scale);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(if (gate) l.width else l.dims)));
        a.add(if (gate) l.limit else @as(f32, 0.0));
        a.add(skip);
        if (use_reg_prompt) {
            const ei: usize = if (gate and l.relu2) 3 else @backingInt(epi);
            return launch_.launch(fast.?.reg.?[ei], .{ .grid = .{ .x = @intCast(items * nb), .y = 1, .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &a);
        }
        const fi: usize = if (!gate) 2 else if (l.relu2) 0 else 1;
        const cfg: launch_.Config = .{ .grid = .{ .x = @intCast(items * ((nb + prompt_wn[fi] - 1) / prompt_wn[fi])), .y = 1, .z = 1 }, .block = .{ .x = @intCast(prompt_wn[fi] * 32), .y = 1, .z = 1 }, .shared = prompt_layout.promptSmem(parts, prompt_wn[fi]) };
        try launch_.launch(if (e.prompt_fast.get()) |x| x[fi] else e.prompt_fns[fi], cfg, s, &a);
    }

    /// The decode form's sums on the prompt tiles (experts_fact.zig).
    pub const runFact = @import("experts_fact.zig").runFact;

    /// Bytes of `count` experts' blocks for n outputs from k inputs: [E][n/32][k/32][parts][144] int32.
    pub fn bytes(count: usize, n: usize, k: usize, parts: usize) usize {
        return count * (n / cols) * (k / 32) * parts * words * 4;
    }

    /// Where input 16h + 4t + q of a lane's word sits: nibble 2h + q/2 + 4(q%2) (fp4pair's field order).
    pub fn slot(h: usize, q: usize) u5 {
        return @intCast(4 * (2 * h + q / 2 + 4 * (q % 2)));
    }

    /// One expert's words [n, k/2] (low nibble first) and e4m3 scales [n, k/16] as blocks [n/32][k/32][144] (_pack).
    pub fn packOne(out: []u32, codes: []const u8, scales: []const u8, n: usize, k: usize) void {
        packPart(out, 1, 0, codes, scales, n, k);
    }

    /// Gate and up interleaved as make() stacks them, [n/32][k/32][2][144], packed in place (a loader packs thousands).
    pub fn packGateUp(out: []u32, gate: [2][]const u8, up: [2][]const u8, n: usize, k: usize) void {
        packPart(out, 2, 0, gate[0], gate[1], n, k);
        packPart(out, 2, 1, up[0], up[1], n, k);
    }

    /// packOne into matrix `part` of `parts` stacked per (column block, k32 group).
    fn packPart(out: []u32, parts: usize, part: usize, codes: []const u8, scales: []const u8, n: usize, k: usize) void {
        const kg = k / 32;
        std.debug.assert(n % cols == 0 and k % 32 == 0 and out.len == n / cols * kg * parts * words and part < parts);
        std.debug.assert(codes.len == n * k / 2 and scales.len == n * k / 16);
        for (0..n / cols) |cb| for (0..kg) |g| {
            const block = out[((cb * kg + g) * parts + part) * words ..][0..words];
            for (0..8) |gq| for (0..4) |t| for (0..4) |j| {
                const row = cb * cols + j * 8 + gq;
                var w: u32 = 0;
                for (0..2) |h| for (0..4) |q| {
                    const input = g * 32 + h * 16 + t * 4 + q;
                    const byte = codes[row * (k / 2) + input / 2];
                    const nib: u32 = if (input & 1 == 0) byte & 0xF else byte >> 4;
                    w |= nib << slot(h, q);
                };
                block[(gq * 4 + t) * 4 + j] = w;
            };
            const sc = std.mem.sliceAsBytes(block[128..]);
            for (0..4) |t| for (0..2) |h| for (0..4) |j| for (0..2) |c| {
                const row = cb * cols + j * 8 + t * 2 + c;
                sc[((t * 2 + h) * 4 + j) * 2 + c] = scales[row * (k / 16) + g * 2 + h];
            };
        };
    }
};

test "a packed nvfp4 block puts each nibble and scale where nvfp4/experts.py's _pack does" {
    const gpa = std.testing.allocator;
    const n = 64;
    const k = 64;
    const codes = try gpa.alloc(u8, n * k / 2);
    defer gpa.free(codes);
    for (codes, 0..) |*c, i| c.* = @truncate(i * 29 + 3);
    var scales: [n * k / 16]u8 = undefined;
    for (&scales, 0..) |*c, i| c.* = @truncate(i * 7 + 1);
    var out: [n / 32 * (k / 32) * Nvfp4Experts.words]u32 = undefined;
    Nvfp4Experts.packOne(&out, codes, &scales, n, k);
    const words = Nvfp4Experts.words;
    // block (cb 1, g 1), lane gq 3, t 2, tile j 1: row 32 + 8 + 3 = 43; input 32 + 16 + 8 + 3 (h 1, q 3) -> slot 7
    const w = out[(1 * 2 + 1) * words + (3 * 4 + 2) * 4 + 1];
    try std.testing.expectEqual(@as(u32, codes[43 * 32 + 59 / 2] >> 4), (w >> Nvfp4Experts.slot(1, 3)) & 0xF);
    // its scale byte (t 2, h 1, j 1, c 0): row 32 + 8 + 4 = 44, k16 group 3
    const sc = std.mem.sliceAsBytes(out[(1 * 2 + 1) * words + 128 ..][0..16]);
    try std.testing.expectEqual(scales[44 * 4 + 3], sc[((2 * 2 + 1) * 4 + 1) * 2]);
}

test "packGateUp stacks packOne's gate and up blocks per (column block, k32 group)" {
    const n = 64;
    const k = 64;
    const words = Nvfp4Experts.words;
    var codes: [2][n * k / 2]u8 = undefined;
    var scales: [2][n * k / 16]u8 = undefined;
    for (0..2) |m| {
        for (&codes[m], 0..) |*c, i| c.* = @truncate(i * 29 + 3 + m * 101);
        for (&scales[m], 0..) |*c, i| c.* = @truncate(i * 7 + 1 + m * 13);
    }
    var one: [2][n / 32 * (k / 32) * words]u32 = undefined;
    for (0..2) |m| Nvfp4Experts.packOne(&one[m], &codes[m], &scales[m], n, k);
    var both: [2 * one[0].len]u32 = undefined;
    Nvfp4Experts.packGateUp(&both, .{ &codes[0], &scales[0] }, .{ &codes[1], &scales[1] }, n, k);
    for (0..one[0].len / words) |b| for (0..2) |m| {
        try std.testing.expectEqualSlices(u32, one[m][b * words ..][0..words], both[(2 * b + m) * words ..][0..words]);
    };
}

test "nvfp4 rows of either kind are refused when the format is not loaded" {
    const g: Grouped = .{};
    const l: Layer = .{ .format = .nvfp4, .up = 0, .down = 0, .width = 64, .dims = 64, .experts = 2, .relu2 = true };
    const s: Stream = undefined; // never reached: the refusal comes first
    const p: Plan = .{ .members = 0, .items = 0, .counts = 0, .rank = 0, .hist = 0 };
    try std.testing.expectError(error.FormatNotLoaded, g.prompt(s, .up, .{ .x = 0, .stride = 64 }, l, p, 0, 1, 1, 64, -1));
    try std.testing.expectError(error.FormatNotLoaded, g.decode(s, .down_bf16, .{ .x = 0, .stride = 64 }, l, p, 0, 1, 1, 16, -1));
    try std.testing.expectEqual(@as(usize, 2 * 2 * 3 * 144 * 4), Nvfp4Experts.bytes(2, 64, 96, 1));
}

test "the sm_103 NVFP4 decode forms' shared bytes and the form each call takes" {
    const S = Nvfp4Experts.Sm103;
    // nvfp4_experts.cu smem_bytes<M, 2, ST>(4): 4 warps x ST stages x (36 M + 64) uint4
    try std.testing.expectEqual(@as(u32, 4 * 4 * 100 * 16), S.smem(1, 0));
    try std.testing.expectEqual(@as(u32, 4 * 16 * 136 * 16), S.smem(2, 1));
    // split_smem_bytes<M, 4, 4>: 4 warps x 4 stages x (36 M + 32) uint4, 2 x 4 groups x 8 M float2 x 32 lanes, 2 x 4 x 64 M floats
    try std.testing.expectEqual(@as(u32, 17408 + 16384 + 2048), S.splitSmem(1));
    try std.testing.expectEqual(@as(u32, 26624 + 32768 + 4096), S.splitSmem(2));
    // GB300's 152 SMs: a shared expert's up (116 blocks, one item) splits; routed calls of six or eight items do not
    try std.testing.expectEqual(.split, S.pick(1, 116, 84, 152, true));
    try std.testing.expectEqual(.split, S.pick(2, 2 * 116, 84, 152, true));
    try std.testing.expectEqual(.deep, S.pick(1, 116, 84, 152, false)); // TF_NVFP4_SPLIT=0
    try std.testing.expectEqual(.deep, S.pick(6, 348, 84, 152, true));
    try std.testing.expectEqual(.wide, S.pick(6, 504, 58, 152, true)); // K / 32 not a multiple of 4
    try std.testing.expectEqual(.wide, S.pick(64, 1218, 84, 152, true));
    try std.testing.expect(Nvfp4Experts.Sm103.splitUnits(152) == 380);
    try std.testing.expect(datacenterBlackwell(103) and datacenterBlackwell(100) and !datacenterBlackwell(120) and !datacenterBlackwell(90));
}

test "the sm_103 copies are named as fp8_experts.cu and nvfp4_experts.cu instantiate them" {
    try std.testing.expectEqualStrings("_ZN14tf_fp8_experts15fp8_expert_fastILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi", Fp8Experts.symbols.fast[1]);
    // the fast names differ from the registered ones only in the template's name
    for (Fp8Experts.symbols.fast, [3][]const u8{ Fp8Experts.symbols.gate_up, Fp8Experts.symbols.down_f32, Fp8Experts.symbols.down_bf16 }) |fast, plain| {
        try std.testing.expectEqualStrings(plain["_ZN14tf_fp8_experts17fp8_expert_kernel".len..], fast["_ZN14tf_fp8_experts15fp8_expert_fast".len..]);
    }
    for (Nvfp4Experts.symbols.prompt_fast, Nvfp4Experts.symbols.prompt) |fast, plain| try std.testing.expect(std.mem.startsWith(u8, fast, plain) and std.mem.endsWith(u8, fast, "_fast"));
}

test "a packed fp8 expert puts each word where fp8/experts.py's pack does" {
    const gpa = std.testing.allocator;
    const n = 128;
    const k = 128;
    const w = try gpa.alloc(u8, n * k);
    defer gpa.free(w);
    for (w, 0..) |*b, i| b.* = @truncate(i * 31 + 7);
    const out = try gpa.alloc(u32, n * k / 4);
    defer gpa.free(out);
    Fp8Experts.packOne(out, w, n, k);
    // (cb 1, g 2, gq 5, t 3, h 1, j 2): row 32 + 16 + 5 = 53, word 2 * 8 + 4 + 3 = 23
    const idx = (((((1 * 4 + 2) * 8 + 5) * 4 + 3) * 2 + 1) * 4) + 2;
    const words = std.mem.bytesAsSlice(u32, @as([]align(1) const u8, w));
    try std.testing.expectEqual(words[53 * (k / 4) + 23], out[idx]);
}

test {
    _ = @import("experts_host_test.zig"); // Grouped's refusals before any launch
}
