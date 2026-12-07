//! bf16 experts (experts_bf16.cu): a checkpoint's bf16 weights in mma fragment blocks, relu^2 up, fp32 or bf16 down.
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const grouped = @import("grouped.zig");
const driver = @import("driver.zig");
const experts = @import("experts.zig");

const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;
const Plan = grouped.Plan;
const Epi = experts.Epi;
const Rows = experts.Rows;
const Layer = experts.Layer;

pub const Bf16Experts = struct {
    mod: Module,
    fns: [2][3]Function, // decode, prompt; by Epi
    swiglu_fns: [2]Function, // decode, prompt; SwiGLU gate+up
    swiglu_w1_fn: ?Function = null,
    swiglu_sk4_fn: ?Function = null,
    resident: [3]usize, // decode blocks the grid may hold: per SM times SMs
    swiglu_resident: usize,
    swiglu_w1_resident: usize = 0,
    swiglu_sk4_resident: usize = 0,
    sms: usize = 0,
    pack_fn: Function,
    pack_pair_fn: Function,

    pub const cols = 32; // output columns a block
    pub const warps = 4;
    /// Bytes of a (32 columns, 32 inputs) block.
    pub const block = 32 * 32 * 2;

    pub const symbols = struct {
        pub const decode = [3][:0]const u8{ "tf_bf16_experts_up", "tf_bf16_experts_down_f32", "tf_bf16_experts_down_bf16" };
        pub const prompt = [3][:0]const u8{ "tf_bf16_experts_prompt_up", "tf_bf16_experts_prompt_down_f32", "tf_bf16_experts_prompt_down_bf16" };
        pub const swiglu = [2][:0]const u8{ "tf_bf16_experts_swiglu", "tf_bf16_experts_prompt_swiglu" };
        pub const swiglu_w1 = "tf_bf16_experts_swiglu_w1";
        pub const swiglu_sk4 = "tf_bf16_experts_swiglu_sk4";
        pub const pack = "tf_bf16_experts_pack";
        pub const pack_pair = "tf_bf16_experts_pack_pair";
    };

    pub fn load(d: *const driver.Driver, sms: usize) !Bf16Experts {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.experts_bf16);
        errdefer mod.unload();
        var e: Bf16Experts = .{
            .mod = mod,
            .fns = undefined,
            .swiglu_fns = undefined,
            .resident = undefined,
            .swiglu_resident = 0,
            .sms = sms,
            .pack_fn = try mod.function(symbols.pack),
            .pack_pair_fn = try mod.function(symbols.pack_pair),
        };
        for (symbols.decode, symbols.prompt, 0..) |dn, pn, i| {
            e.fns[0][i] = try mod.function(dn);
            e.fns[1][i] = try mod.function(pn);
            e.resident[i] = @max(1, try e.fns[0][i].occupancy(warps * 32, 0)) * sms;
        }
        e.swiglu_fns[0] = try mod.function(symbols.swiglu[0]);
        e.swiglu_fns[1] = try mod.function(symbols.swiglu[1]);
        e.swiglu_resident = @max(1, try e.swiglu_fns[0].occupancy(warps * 32, 0)) * sms;
        if (mod.function(symbols.swiglu_w1)) |w1| {
            e.swiglu_w1_fn = w1;
            e.swiglu_w1_resident = @max(1, try w1.occupancy(32, 0)) * sms;
        } else |_| {}
        if (mod.function(symbols.swiglu_sk4)) |sk4| {
            e.swiglu_sk4_fn = sk4;
            e.swiglu_sk4_resident = @max(1, try sk4.occupancy(warps * 32, 0)) * sms;
        } else |_| {}
        return e;
    }

    pub fn unload(e: *Bf16Experts) void {
        e.mod.unload();
    }

    /// One call on a plan of at most `items` items: 16 pairs an item in decode, 64 in a prompt.
    pub fn run(e: *const Bf16Experts, s: Stream, prompt: bool, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32) !void {
        return e.runOpts(s, prompt, epi, in, l, p, out, items, skip, false);
    }

    pub fn runSplitK(e: *const Bf16Experts, s: Stream, prompt: bool, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32, split_k: bool) !void {
        return e.runOpts(s, prompt, epi, in, l, p, out, items, skip, split_k);
    }

    fn runOpts(e: *const Bf16Experts, s: Stream, prompt: bool, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32, split_k: bool) !void {
        if (l.limit != 0) return error.OptionNotBuilt;
        if (l.relu2 == l.swiglu) return error.OptionNotBuilt;
        if (l.width % 32 != 0 or l.dims % 32 != 0) return error.UnexpectedShape; // whole blocks, as pack takes
        const up = epi == .up;
        const kg = (if (up) l.dims else l.width) / 32;
        const nb = (if (up) l.width else l.dims) / cols;
        const ei = @backingInt(epi);
        const use_swiglu = up and l.swiglu;
        const units = items * nb;
        const use_sk4 = split_k and !prompt and use_swiglu and e.swiglu_sk4_fn != null and kg % 4 == 0 and kg >= 16;
        const use_w1 = !use_sk4 and !prompt and use_swiglu and e.swiglu_w1_fn != null and units <= e.sms * 2;
        const cap = if (use_sk4) e.swiglu_sk4_resident else if (use_w1) e.swiglu_w1_resident else if (use_swiglu) e.swiglu_resident else e.resident[ei];
        const grid = if (prompt) (units + warps - 1) / warps else if (use_sk4 or use_w1) @min(units, cap) else @min((units + warps - 1) / warps, cap);
        if (grid < 1) return;
        var a: launch_.Args = .{};
        a.add(in.x);
        a.add(@as(i32, @intCast(in.stride)));
        a.add(@as(i32, @intCast(if (up) in.slots else 0)));
        a.add(if (up) l.up else l.down);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(if (up) l.width else l.dims)));
        a.add(skip);
        const f = if (use_sk4) e.swiglu_sk4_fn.? else if (use_w1) e.swiglu_w1_fn.? else if (use_swiglu) e.swiglu_fns[@intFromBool(prompt)] else e.fns[@intFromBool(prompt)][ei];
        const block_x: u32 = if (use_w1) 32 else warps * 32;
        try launch_.launch(f, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = block_x, .y = 1, .z = 1 } }, s, &a);
    }

    /// Bytes of `count` experts' blocks for n outputs from k inputs.
    pub fn bytes(count: usize, n: usize, k: usize) usize {
        return count * (n / cols) * (k / 32) * block;
    }

    /// Bytes of `count` experts' interleaved gate+up blocks for SwiGLU.
    pub fn pairBytes(count: usize, n: usize, k: usize) usize {
        return 2 * bytes(count, n, k);
    }

    /// A source matrix: experts `stride` apart, rows of `ld`, its first output and input, [k][n] (x @ W) or [n][k].
    pub const Source = struct { stride: usize = 0, ld: usize, n0: usize = 0, k0: usize = 0, in_out: bool };

    /// `count` bf16 matrices of n outputs from k inputs at `src` into their blocks at `dst` (bytes(count, n, k)).
    pub fn pack(e: *const Bf16Experts, s: Stream, src: u64, from: Source, dst: u64, count: usize, n: usize, k: usize) !void {
        if (n % cols != 0 or k % 32 != 0) return error.UnexpectedShape;
        const per = bytes(1, n, k) / 16;
        var a: launch_.Args = .{};
        a.add(src);
        a.add(@as(i64, @intCast(from.stride)));
        for ([_]usize{ from.ld, from.n0, from.k0, @intFromBool(from.in_out), n, k }) |v| a.add(@as(i32, @intCast(v)));
        a.add(dst);
        try launch_.launch(e.pack_fn, .{ .grid = .{ .x = @intCast((per + 255) / 256), .y = @intCast(count), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &a);
    }

    /// `count` bf16 [n][k] gate and up pairs into interleaved SwiGLU blocks at `dst` (pairBytes(count, n, k)).
    pub fn packPair(e: *const Bf16Experts, s: Stream, gate: u64, up: u64, stride: usize, ld: usize, dst: u64, count: usize, n: usize, k: usize) !void {
        if (n % cols != 0 or k % 32 != 0) return error.UnexpectedShape;
        const per = bytes(1, n, k) / 16;
        var a: launch_.Args = .{};
        a.add(gate);
        a.add(up);
        a.add(@as(i64, @intCast(stride)));
        for ([_]usize{ ld, n, k }) |v| a.add(@as(i32, @intCast(v)));
        a.add(dst);
        try launch_.launch(e.pack_pair_fn, .{ .grid = .{ .x = @intCast((per + 255) / 256), .y = @intCast(count), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &a);
    }
};
