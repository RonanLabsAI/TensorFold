//! Amazon Ergo 1.1T CUDA kernel handles and typed launch wrappers.
const std = @import("std");
const cuda = @import("cuda");

const grouped = cuda.grouped;
const experts = cuda.experts;

const torch_argmax = "tf_argmax_rows_i32_kernel";
const torch_to_bf16 = "tf_f32_to_bf16_kernel";

pub const Kernels = struct {
    lane: cuda.qmmf.Lane,
    mxfp4: experts.Mxfp4Experts,
    router: grouped.Router,
    ergo_mod: cuda.Module,
    mods: [4]cuda.Module, // experts (plan), sample, torch_argmax, torch_pointwise
    rms_fn: cuda.Function,
    qk_rope_fn: cuda.Function,
    res_gate_fn: cuda.Function,
    relu2_fn: cuda.Function,
    route_ep_fn: cuda.Function,
    expert_norm_fn: cuda.Function,
    shared_norm_fn: cuda.Function,
    bf16_to_f32_fn: cuda.Function,
    sum_ranks2_fn: cuda.Function,
    argmax_fn: cuda.Function,
    to_bf16_fn: cuda.Function,
    draws: cuda.sample.Draws,
    win: cuda.window_attention.WindowAttention,
    tree: cuda.tree_attention.TreeAttention,

    pub fn load(ctx: *const cuda.Context) !Kernels {
        const d = ctx.d;
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var k: Kernels = undefined;
        const kk = cuda.kernels;
        const images = [_][]const u8{ kk.experts, kk.sample, kk.torch_argmax, kk.torch_pointwise };
        var loaded: usize = 0;
        errdefer for (k.mods[0..loaded]) |*m| m.unload();
        for (images, 0..) |img, i| {
            k.mods[i] = try cuda.Module.load(d, img);
            loaded += 1;
        }
        k.ergo_mod = try cuda.Module.load(d, kk.ergo);
        errdefer k.ergo_mod.unload();
        k.rms_fn = try k.ergo_mod.function("tf_ergo_rms_f32_to_bf16");
        k.qk_rope_fn = try k.ergo_mod.function("tf_ergo_qk_rope_cache");
        k.res_gate_fn = try k.ergo_mod.function("tf_ergo_res_gate_rms");
        k.relu2_fn = try k.ergo_mod.function("tf_ergo_relu2_bf16");
        k.route_ep_fn = try k.ergo_mod.function("tf_ergo_route_ep");
        k.expert_norm_fn = try k.ergo_mod.function("tf_ergo_expert_norm_combine");
        k.shared_norm_fn = try k.ergo_mod.function("tf_ergo_shared_norm_add");
        k.bf16_to_f32_fn = try k.ergo_mod.function("tf_ergo_bf16_to_f32");
        k.sum_ranks2_fn = try k.ergo_mod.function("tf_ergo_sum_ranks2_f32");

        k.router = try grouped.Router.resolve(k.mods[0]);
        k.draws = try cuda.sample.Draws.resolve(k.mods[1]);
        k.argmax_fn = try k.mods[2].function(torch_argmax);
        k.to_bf16_fn = try k.mods[3].function(torch_to_bf16);

        k.lane = try cuda.qmmf.Lane.load(d, (try ctx.capability()) / 10);
        errdefer k.lane.unload();
        const sms: usize = @intCast(try ctx.attribute(.multiprocessor_count));
        k.mxfp4 = try experts.Mxfp4Experts.load(d, sms);
        errdefer k.mxfp4.unload();
        k.win = try cuda.window_attention.WindowAttention.load(d);
        errdefer k.win.unload();
        k.tree = try cuda.tree_attention.TreeAttention.load(d);
        k.tree.sms = sms;
        return k;
    }

    pub fn deinit(k: *Kernels) void {
        k.tree.unload();
        k.win.unload();
        k.mxfp4.unload();
        k.lane.unload();
        k.ergo_mod.unload();
        for (&k.mods) |*m| m.unload();
    }
};

fn blocks256(count: usize) u32 {
    return @intCast(@max(1, @min((count + 255) / 256, 65535)));
}

pub const Ops = struct {
    k: *const Kernels,
    s: cuda.Stream,

    fn one(o: Ops, f: cuda.Function, grid: u32, block: u32, a: *cuda.Args) !void {
        try cuda.launch.launch(f, .{ .grid = .{ .x = grid }, .block = .{ .x = block } }, o.s, a);
    }

    pub fn rmsF32ToBf16(o: Ops, x: u64, w: u64, out: u64, rows: usize, d: usize, eps: f32) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ x, w, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(d)));
        a.add(eps);
        try o.one(o.k.rms_fn, @intCast(rows), 256, &a);
    }

    pub const QkvArgs = struct {
        wqkv: u64,
        q_norm: u64,
        k_norm: u64,
        inv_freq: u64,
        pos: u64,
        slots: u64,
        q_out: u64,
        k_out: u64,
        v_out: u64,
        kc: u64,
        vc: u64,
        h: usize,
        hk: usize,
        d: usize,
        rope: bool,
        eps: f32,
        cache_len: usize,
    };

    pub fn qkRopeCache(o: Ops, p: QkvArgs, rows: usize) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ p.wqkv, p.q_norm, p.k_norm, p.inv_freq, p.pos, p.slots, p.q_out, p.k_out, p.v_out, p.kc, p.vc }) |v| a.add(v);
        a.add(@as(i32, @intCast(p.h)));
        a.add(@as(i32, @intCast(p.hk)));
        a.add(@as(i32, @intCast(p.d)));
        a.add(@as(i32, @intFromBool(p.rope)));
        a.add(p.eps);
        a.add(@as(i64, @intCast(p.cache_len)));
        const grid: cuda.Dim3 = .{ .x = @intCast(rows), .y = @intCast(p.h + 2 * p.hk), .z = 1 };
        try cuda.launch.launch(o.k.qk_rope_fn, .{ .grid = grid, .block = .{ .x = @intCast(p.d) } }, o.s, &a);
    }

    pub fn resGateRms(o: Ops, sub_out: u64, post_w: u64, gate_w: u64, res: u64, next_w: u64, next_out: u64, rows: usize, d: usize, eps: f32) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ sub_out, post_w, gate_w, res, next_w, next_out }) |v| a.add(v);
        a.add(@as(i32, @intCast(d)));
        a.add(eps);
        try o.one(o.k.res_gate_fn, @intCast(rows), 256, &a);
    }

    pub fn relu2Bf16(o: Ops, x: u64, n: usize) !void {
        if (n == 0) return;
        var a: cuda.Args = .{};
        a.add(x);
        a.add(@as(i64, @intCast(n)));
        try o.one(o.k.relu2_fn, blocks256(n), 256, &a);
    }

    pub fn routeEp(o: Ops, logits: u64, bias: u64, pick: u64, wts: u64, rows: usize, experts_n: usize, k: usize, scale: f32, ep_start: usize, local_e: usize) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ logits, bias, pick, wts }) |v| a.add(v);
        a.add(@as(i32, @intCast(experts_n)));
        a.add(@as(i32, @intCast(k)));
        a.add(scale);
        a.add(@as(i32, @intCast(ep_start)));
        a.add(@as(i32, @intCast(local_e)));
        try o.one(o.k.route_ep_fn, @intCast(rows), 256, &a);
    }

    pub fn expertNormCombine(o: Ops, expert_y: u64, expert_norm_w: u64, pick: u64, wts: u64, moe_out: u64, rows: usize, k: usize, d: usize, local_e: usize, eps: f32) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ expert_y, expert_norm_w, pick, wts, moe_out }) |v| a.add(v);
        a.add(@as(i32, @intCast(k)));
        a.add(@as(i32, @intCast(d)));
        a.add(@as(i32, @intCast(local_e)));
        a.add(eps);
        try o.one(o.k.expert_norm_fn, @intCast(rows), 256, &a);
    }

    pub fn sharedNormAdd(o: Ops, shared_out: u64, shared_norm_w: u64, moe_out: u64, rows: usize, d: usize, eps: f32) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ shared_out, shared_norm_w, moe_out }) |v| a.add(v);
        a.add(@as(i32, @intCast(d)));
        a.add(eps);
        try o.one(o.k.shared_norm_fn, @intCast(rows), 256, &a);
    }

    pub fn bf16ToF32(o: Ops, x: u64, y: u64, n: usize) !void {
        if (n == 0) return;
        var a: cuda.Args = .{};
        a.add(x);
        a.add(y);
        a.add(@as(i64, @intCast(n)));
        try o.one(o.k.bf16_to_f32_fn, blocks256(n), 256, &a);
    }

    pub fn sumRanks2F32(o: Ops, gathered: u64, dst: u64, n: usize) !void {
        if (n == 0) return;
        var a: cuda.Args = .{};
        a.add(gathered);
        a.add(dst);
        a.add(@as(i64, @intCast(n)));
        try o.one(o.k.sum_ranks2_fn, blocks256(n), 256, &a);
    }

    pub fn argmax(o: Ops, logits: u64, rows: usize, v: usize, out: u64) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(logits);
        a.add(out);
        for ([_]usize{ rows, v, v }) |x| a.add(@as(i64, @intCast(x)));
        a.add(@as(i32, 1)); // fp32
        try o.one(o.k.argmax_fn, @intCast(rows), 1024, &a);
    }

    pub fn toBf16(o: Ops, x: u64, y: u64, n: usize) !void {
        if (n == 0) return;
        var a: cuda.Args = .{};
        a.add(x);
        a.add(y);
        a.add(@as(u64, n));
        try o.one(o.k.to_bf16_fn, blocks256(n), 256, &a);
    }
};
