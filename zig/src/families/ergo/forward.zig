//! Amazon Ergo 1.1T CUDA forward engine:
//! - Supports TP=1 (thin single-GPU numerical verification via TF_ERGO_LAYERS)
//! - Supports TP=2 + EP=2 over NCCL/RoCE (attention/dense/shared/head TP=2, 256 MXFP4 routed experts EP=2)
//! - Supports Stage 6A 4-GPU heterogeneous pipeline (layers 0..tail_from on GB300, layers tail_from..64 on RTX PRO 6000)
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const Config = @import("config.zig").Config;
const wts = @import("weights.zig");
const kern = @import("kernels.zig");

const DeviceBuffer = cuda.DeviceBuffer;
const grouped = cuda.grouped;
const experts = cuda.experts;
const TreeAttention = cuda.tree_attention.TreeAttention;
const WindowAttention = cuda.window_attention.WindowAttention;

pub const prompt_rows: usize = 512;
pub const round_rows: usize = 32;
pub const max_window: usize = 16;
const key_block: usize = 64;

pub fn ringSize(rows: usize, window: usize) usize {
    return (rows + window + key_block - 1) / key_block * key_block;
}

pub fn elementsFrom(origin: u64, at: u64) i64 {
    return @divExact(@as(i64, @bitCast(at -% origin)), 2);
}

pub const Chain = struct { slot: usize, p0: usize, tokens: []const u32 };

/// Tree plan builder (linear serial chains, matching kolibri1/tree.zig layout for TreeAttention).
pub const ChainPlan = struct {
    flat: []i32,
    n_rows: usize,
    n_streams: usize,

    pub fn streamsAt(p: ChainPlan) u64 {
        return p.n_rows * 4;
    }

    pub fn parentsAt(p: ChainPlan) u64 {
        return (p.n_rows + p.n_streams * 4) * 4;
    }

    pub fn build(gpa: std.mem.Allocator, chains: []const Chain) !ChainPlan {
        var n: usize = 0;
        for (chains) |ch| n += ch.tokens.len;
        const flat = try gpa.alloc(i32, n + chains.len * 4 + n);
        var at: usize = 0;
        for (chains, 0..) |ch, s| {
            flat[n + s * 4 + 0] = @intCast(at);
            flat[n + s * 4 + 1] = @intCast(ch.tokens.len);
            flat[n + s * 4 + 2] = @intCast(ch.p0);
            flat[n + s * 4 + 3] = 0;
            for (0..ch.tokens.len) |i| {
                flat[at] = @intCast(s);
                flat[n + chains.len * 4 + at] = if (i == 0) -1 else @intCast(at - 1);
                at += 1;
            }
        }
        return .{ .flat = flat, .n_rows = n, .n_streams = chains.len };
    }
};

pub const TailHook = struct {
    ctx: *anyopaque,
    run: *const fn (ctx: *anyopaque, s: cuda.Stream, res_dev: u64, chains: []const Chain, prompt: bool) anyerror!void,
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    w: *const wts.Weights,
    c: Config,
    rank: usize,
    world: usize,
    context: usize,
    slots: usize,
    ring: usize,
    max_rows: usize,
    groups: usize,
    /// Per local layer: K and V cache pointers [slots, len, local_hk, 128] bf16.
    k: []u64 = &.{},
    v: []u64 = &.{},
    rows_k: []u64 = &.{},
    rows_v: []u64 = &.{},
    inv_freq: u64 = 0, // f32 [64]
    origin: u64 = 0,
    s: Scratch = undefined,
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    /// Optional NCCL communicator for world == 2.
    nccl_lib: ?*const cuda.nccl.Library = null,
    nccl_comm: cuda.nccl.Comm = null,
    /// Optional tp_group with RoCE fast-path all-gather (replaces NCCL AllReduce for <= 1 MiB decode payloads).
    group: ?*const cuda.tp_group.Group = null,
    gather_max_bytes: usize = 1024 * 1024,
    /// CUDA Graph cache for decode rounds, keyed by (n, n_chains, ng).
    graphs_enabled: bool = true,
    graphs: std.AutoHashMapUnmanaged(u64, cuda.graph.Exec) = .empty,
    /// Optional Stage 6A tail worker (runs layers tail_from..64 on secondary GPU).
    tail: ?TailHook = null,
    /// Host staging buffer for embedding gather [max_rows * hidden] f32.
    embed_stage: []f32 = &.{},

    const Scratch = struct {
        pos: u64,
        slot: u64,
        res: u64, // f32 [max_rows, D]
        x: u64, // bf16 [max_rows, D]
        qkv: u64, // bf16 [max_rows, (lh + 2*lhk)*128]
        q: u64, // bf16 [max_rows, lh, 128]
        att: u64, // bf16 [max_rows, lh, 128]
        sub: u64, // f32 [max_rows, D] (attention out or dense out)
        mlp_mid: u64, // bf16 [max_rows, max(dense_inter/W, shared_inter/W)]
        router_logits: u64, // f32 [max_rows, E]
        pick: u64, // i32 [max_rows, top_k]
        wts: u64, // f32 [max_rows, top_k]
        plan: grouped.Plan,
        act: u64, // bf16 [max_rows * top_k, moe_inter]
        exp_y: u64, // f32 [max_rows * top_k, D]
        /// Contiguous [2, max_rows, D] f32: [0] = moe_out, [1] = shared_out (fused 1-call AllReduce!)
        moe_shared: u64,
        /// 2-rank RoCE all-gather scratch (2 * 1 MiB).
        gather: u64,
        part: u64, // qmmf slice partials
        flat: u64,
        paths: u64,
        depths: u64,
        offs: u64,
        win: u64,
        tree: u64,
        sel: u64, // bf16 [round_rows, D]
        logits_local: u64, // f32 [round_rows, V/W]
    };

    fn alloc(m: *Model, bytes: usize) !u64 {
        var b = try DeviceBuffer.alloc(m.d, @max(bytes, 256));
        errdefer b.free();
        try m.buffers.append(m.gpa, b);
        return b.ptr;
    }

    fn zeros(m: *Model, s: cuda.Stream, bytes: usize) !u64 {
        const p = try m.alloc(bytes);
        try m.d.check(m.d.api.cuMemsetD8Async(p, 0, @max(bytes, 256), s.handle), "cuMemsetD8Async");
        return p;
    }

    fn upload(m: *Model, s: cuda.Stream, dst: u64, src: []const u8) !void {
        if (src.len == 0) return;
        try m.d.check(m.d.api.cuMemcpyHtoDAsync_v2(dst, src.ptr, src.len, s.handle), "cuMemcpyHtoDAsync");
    }

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, w: *const wts.Weights, k: *const kern.Kernels, context: usize, slots: usize) !Model {
        const c = w.config;
        const cap: usize = prompt_rows;
        const floor_r: usize = round_rows;
        const clamped_ctx: usize = if (context > floor_r) context else floor_r;
        const max_r: usize = if (clamped_ctx < cap) clamped_ctx else cap;
        std.debug.assert(max_r >= floor_r and max_r <= cap);
        var m: Model = .{
            .gpa = gpa,
            .d = d,
            .w = w,
            .c = c,
            .rank = w.rank,
            .world = w.world,
            .context = context,
            .slots = slots,
            .ring = ringSize(max_r, c.window),
            .max_rows = max_r,
            .groups = TreeAttention.groups(context + round_rows),
        };
        errdefer m.deinit();

        const nl = w.layers.len;
        const lh = c.localHeads(w.world);
        const lhk = c.localKvHeads(w.world);
        const dh = c.head_dim;

        m.k = try gpa.alloc(u64, nl);
        m.v = try gpa.alloc(u64, nl);
        m.rows_k = try gpa.alloc(u64, nl);
        m.rows_v = try gpa.alloc(u64, nl);
        @memset(m.k, 0);
        @memset(m.v, 0);

        for (w.layers, 0..) |L, i| {
            const len = if (L.is_global) context else m.ring;
            const bytes = slots * len * lhk * dh * 2;
            m.k[i] = try m.zeros(s, bytes);
            m.v[i] = try m.zeros(s, bytes);
            if (m.origin == 0) m.origin = m.k[i];
        }
        // Shared temporary kn/vn per call (only one layer executes at a time)
        const kn_buf = try m.alloc(max_r * lhk * dh * 2);
        const vn_buf = try m.alloc(max_r * lhk * dh * 2);
        for (0..nl) |i| {
            m.rows_k[i] = kn_buf;
            m.rows_v[i] = vn_buf;
        }

        // Precompute inv_freq in f32 (matches modeling_ergo.py:105)
        var inv: [64]f32 = undefined;
        core.rope_freq.inverseFrequencies(c.rope_theta, dh, &inv);
        m.inv_freq = try m.alloc(64 * 4);
        try m.upload(s, m.inv_freq, std.mem.sliceAsBytes(&inv));

        // Allocate scratch
        const local_e = c.localExperts(w.world);
        const max_pairs = max_r * c.top_k;
        const max_mid = @max(c.dense_intermediate / w.world, c.shared_intermediate / w.world);
        const qkv_cols = (lh + 2 * lhk) * dh;
        const max_n_lin = @max(@max(qkv_cols, c.hidden), max_mid);
        const part_bytes = @max(
            cuda.qmmf_part_bytes.required(max_r, max_n_lin, 8, true),
            cuda.qmmf_part_bytes.required(round_rows, c.localVocab(w.world), 8, true),
        );
        const win_bytes = WindowAttention.scratchBytes(m.window(), round_rows);
        const tree_bytes = TreeAttention.scratchBytes(round_rows, lh, lhk, m.groups, dh);

        // Plan buffers (for local_e + 1 dummy skip bucket)
        const plan_buckets = local_e + 1;
        const plan_items = grouped.maxItems(max_pairs, plan_buckets, 16);
        const plan_blocks = (max_pairs + grouped.small - 1) / grouped.small;
        const plan: grouped.Plan = .{
            .members = try m.alloc(max_pairs * 4),
            .items = try m.alloc(plan_items * 12),
            .counts = try m.alloc((plan_buckets + 1) * 4),
            .rank = try m.alloc(max_pairs * 4),
            .hist = try m.alloc(@max(plan_blocks, 1) * plan_buckets * 4),
        };

        const moe_shared_bytes: usize = @intCast(@as(u64, max_r) * @as(u64, c.hidden) * 8);
        std.debug.assert(moe_shared_bytes >= c.hidden * 8);

        m.s = .{
            .pos = try m.alloc(max_r * 4),
            .slot = try m.alloc(max_r * 4),
            .res = try m.alloc(max_r * c.hidden * 4),
            .x = try m.alloc(max_r * c.hidden * 2),
            .qkv = try m.alloc(max_r * qkv_cols * 2),
            .q = try m.alloc(max_r * lh * dh * 2),
            .att = try m.alloc(max_r * lh * dh * 2),
            .sub = try m.alloc(max_r * c.hidden * 4),
            .mlp_mid = try m.alloc(max_r * max_mid * 2),
            .router_logits = try m.alloc(max_r * c.experts * 4),
            .pick = try m.alloc(max_pairs * 4),
            .wts = try m.alloc(max_pairs * 4),
            .plan = plan,
            .act = try m.alloc(max_pairs * c.moe_intermediate * 2),
            .exp_y = try m.alloc(max_pairs * c.hidden * 4),
            .moe_shared = try m.alloc(moe_shared_bytes),
            .gather = try m.alloc(2 * 1024 * 1024),
            .part = try m.alloc(@max(part_bytes, 4096)),
            .flat = try m.alloc((round_rows * 2 + slots * 4) * 4),
            .paths = try m.alloc(round_rows * cuda.tree_attention.max_depth * 4),
            .depths = try m.alloc(round_rows * 4),
            .offs = try m.alloc(@max(nl, 1) * slots * 16),
            .win = try m.alloc(win_bytes),
            .tree = try m.alloc(tree_bytes),
            .sel = try m.alloc(round_rows * c.hidden * 2),
            .logits_local = try m.alloc(round_rows * c.localVocab(w.world) * 4),
        };
        _ = k;
        if (w.embed_host.len > 0) {
            m.embed_stage = try gpa.alloc(f32, max_r * c.hidden);
        }
        try s.synchronize();
        return m;
    }

    pub fn deinit(m: *Model) void {
        var git = m.graphs.valueIterator();
        while (git.next()) |exec| exec.deinit();
        m.graphs.deinit(m.gpa);
        for (m.buffers.items) |*b| b.free();
        m.buffers.deinit(m.gpa);
        m.gpa.free(m.k);
        m.gpa.free(m.v);
        m.gpa.free(m.rows_k);
        m.gpa.free(m.rows_v);
        if (m.embed_stage.len > 0) m.gpa.free(m.embed_stage);
    }

    fn window(m: *const Model) cuda.window_attention.Window {
        return .{
            .h = m.c.localHeads(m.world),
            .hk = m.c.localKvHeads(m.world),
            .d = m.c.head_dim,
            .win = m.c.window,
            .ring = m.ring,
            .scale = m.c.scale(),
        };
    }

    fn allReduceF32(m: *const Model, o: kern.Ops, ptr: u64, count: usize) !void {
        if (m.world <= 1) return;
        const bytes = count * 4;
        if (m.group) |g| {
            if (g.fast) |f| if (f.fits(bytes) and bytes <= m.gather_max_bytes) {
                try g.allGather(o.s, ptr, m.s.gather, bytes);
                try o.sumRanks2F32(m.s.gather, ptr, count);
                return;
            };
        }
        const lib = m.nccl_lib orelse return error.MissingNccl;
        try lib.check(lib.api.ncclAllReduce(ptr, ptr, count, .f32, .sum, m.nccl_comm, o.s.handle), "ncclAllReduce");
    }

    fn allGatherF32(m: *const Model, s: cuda.Stream, send_ptr: u64, recv_ptr: u64, per_rank_count: usize) !void {
        if (m.world <= 1) return;
        const lib = m.nccl_lib orelse return error.MissingNccl;
        try lib.check(lib.api.ncclAllGather(send_ptr, recv_ptr, per_rank_count, .f32, m.nccl_comm, s.handle), "ncclAllGather");
    }

    /// Runs local layers `[w.first_layer .. w.last_layer)` starting from `m.s.res` (F32 [n, D]).
    pub fn runLocalLayers(m: *Model, o: kern.Ops, chains: []const Chain, prompt: bool) !void {
        const c = m.c;
        const s = o.s;
        const w = m.w;
        const lhk = c.localKvHeads(m.world);
        const dh = c.head_dim;

        var n: usize = 0;
        for (chains) |ch| n += ch.tokens.len;
        if (n == 0 or n > m.max_rows) return error.TooManyRows;

        // Upload pos and slot arrays
        const host = try m.gpa.alloc(i32, 2 * n);
        defer m.gpa.free(host);
        var at: usize = 0;
        for (chains) |ch| for (0..ch.tokens.len) |i| {
            host[at] = @intCast(ch.p0 + i);
            host[n + at] = @intCast(ch.slot);
            at += 1;
        };
        try m.upload(s, m.s.pos, std.mem.sliceAsBytes(host[0..n]));
        try m.upload(s, m.s.slot, std.mem.sliceAsBytes(host[n .. 2 * n]));

        // For decode rounds with global layers, prepare TreeAttention metadata once
        var t_rows: ?cuda.tree_attention.Rows = null;
        var ng: usize = 0;
        var parents_off: u64 = 0;
        if (!prompt) {
            var most: usize = 0;
            for (chains) |ch| most = @max(most, ch.p0 + ch.tokens.len);
            ng = TreeAttention.groups(most);
            const plan = try ChainPlan.build(m.gpa, chains);
            defer m.gpa.free(plan.flat);
            try m.upload(s, m.s.flat, std.mem.sliceAsBytes(plan.flat));
            parents_off = plan.parentsAt();
            const per = m.context * lhk * dh * 2;
            const offs = try m.gpa.alloc(i64, @max(w.layers.len, 1) * 2 * chains.len);
            defer m.gpa.free(offs);
            for (0..w.layers.len) |li| for (chains, 0..) |ch, j| {
                const off_bytes = ch.slot * per;
                offs[(li * chains.len + j) * 2] = elementsFrom(m.origin, m.k[li] + off_bytes);
                offs[(li * chains.len + j) * 2 + 1] = elementsFrom(m.origin, m.v[li] + off_bytes);
            };
            try m.upload(s, m.s.offs, std.mem.sliceAsBytes(offs));
            t_rows = .{
                .row_stream = m.s.flat,
                .streams = m.s.flat + plan.streamsAt(),
                .offs = m.s.offs,
                .origin = m.origin,
                .paths = m.s.paths,
                .depths = m.s.depths,
            };
        }

        if (w.layers.len == 0) return;

        // Decode CUDA Graph capture/replay when all collectives use RoCE fast-path (or world == 1)
        const roce_covers = m.world == 1 or (if (m.group) |g| (if (g.fast) |f| f.fits(2 * n * c.hidden * 4) and (2 * n * c.hidden * 4) <= m.gather_max_bytes else false) else false);
        if (!prompt and m.graphs_enabled and roce_covers) {
            const key: u64 = (@as(u64, n) << 32) | (@as(u64, chains.len) << 16) | @as(u64, ng);
            if (m.graphs.get(key)) |exec| {
                try exec.launchOn(s);
                return;
            }
            if (cuda.graph.beginCapture(s, .thread_local)) |_| {
                var cap_ok = true;
                m.launchLocalLayers(o, chains, prompt, n, ng, parents_off, t_rows) catch {
                    cap_ok = false;
                };
                if (cap_ok) {
                    if (cuda.graph.endCapture(s)) |g_val| {
                        var g = g_val;
                        defer g.deinit();
                        if (g.instantiate()) |exec_val| {
                            var exec = exec_val;
                            exec.upload(s) catch {};
                            m.graphs.put(m.gpa, key, exec) catch {
                                exec.deinit();
                            };
                            if (m.graphs.get(key)) |saved| {
                                try saved.launchOn(s);
                                return;
                            }
                        } else |_| {
                            m.graphs_enabled = false;
                        }
                    } else |_| {
                        m.graphs_enabled = false;
                    }
                } else {
                    if (cuda.graph.endCapture(s)) |g_val| {
                        var g = g_val;
                        g.deinit();
                    } else |_| {}
                    m.graphs_enabled = false;
                }
            } else |_| {
                m.graphs_enabled = false;
            }
        }

        try m.launchLocalLayers(o, chains, prompt, n, ng, parents_off, t_rows);
    }

    fn launchLocalLayers(m: *const Model, o: kern.Ops, chains: []const Chain, prompt: bool, n: usize, ng: usize, parents_off: u64, t_rows: ?cuda.tree_attention.Rows) !void {
        const c = m.c;
        const s = o.s;
        const w = m.w;
        const lh = c.localHeads(m.world);
        const lhk = c.localKvHeads(m.world);
        const dh = c.head_dim;
        const local_e = c.localExperts(m.world);
        const ep_start = m.rank * local_e;

        if (!prompt) {
            try o.k.tree.paths(s, m.s.flat + parents_off, m.s.paths, m.s.depths, n);
        }

        // First input_layernorm
        try o.rmsF32ToBf16(m.s.res, w.layers[0].attention_norm, m.s.x, n, c.hidden, c.eps);

        const pairs = n * c.top_k;
        const tile: usize = if (prompt) 64 else 16;
        const plan_buckets = local_e + 1;
        const items = grouped.maxItems(pairs, plan_buckets, tile);
        const gx: experts.Grouped = .{ .mxfp4 = &o.k.mxfp4 };

        for (w.layers, 0..) |L, li| {
            // 1. Attention: wqkv (bf16 -> bf16)
            try o.k.lane.matmul(s, m.s.x, c.hidden, n, L.wqkv, m.s.qkv, m.s.part);

            const cache_len = if (L.is_global) m.context else m.ring;
            try o.qkRopeCache(.{
                .wqkv = m.s.qkv,
                .q_norm = L.q_norm,
                .k_norm = L.k_norm,
                .inv_freq = m.inv_freq,
                .pos = m.s.pos,
                .slots = m.s.slot,
                .q_out = m.s.q,
                .k_out = m.rows_k[li],
                .v_out = m.rows_v[li],
                .kc = m.k[li],
                .vc = m.v[li],
                .h = lh,
                .hk = lhk,
                .d = dh,
                .rope = !L.is_global,
                .eps = c.eps,
                .cache_len = cache_len,
            }, n);

            if (prompt) {
                const ch = chains[0];
                const per = cache_len * lhk * dh * 2;
                var win = m.window();
                if (L.is_global) {
                    win.win = 0;
                    win.ring = m.context;
                }
                try o.k.win.prompt(s, m.s.q, m.k[li] + ch.slot * per, m.v[li] + ch.slot * per, m.s.att, ch.p0, n, win);
            } else if (!L.is_global) {
                try o.k.win.decode(s, m.s.q, m.k[li], m.v[li], m.s.att, m.s.pos, m.s.slot, m.window(), m.s.win, n);
            } else {
                var tr = t_rows.?;
                tr.offs += li * chains.len * 16;
                const sc = TreeAttention.scratch(m.s.tree, round_rows, lh, lhk, ng, dh);
                try o.k.tree.run(s, m.s.q, m.rows_k[li], m.rows_v[li], tr, sc, m.s.att, n, lh, lhk, dh, ng, c.scale());
            }

            // wo -> f32 partial -> AllReduce -> post_attn_norm + residual_gate + ffn_norm -> bf16 x
            try o.k.lane.matmulF32(s, m.s.att, lh * dh, n, L.wo, m.s.sub, m.s.part);
            try m.allReduceF32(o, m.s.sub, n * c.hidden);
            try o.resGateRms(m.s.sub, L.post_attn_norm, L.post_attn_gate, m.s.res, L.ffn_norm, m.s.x, n, c.hidden, c.eps);

            // 2. Feed-forward (Dense Layer 0 vs MoE Layers 1..63)
            const next_attn_norm: u64 = if (li + 1 < w.layers.len) w.layers[li + 1].attention_norm else 0;
            if (L.is_dense) {
                const local_di = c.dense_intermediate / m.world;
                try o.k.lane.matmul(s, m.s.x, c.hidden, n, L.dense_up, m.s.mlp_mid, m.s.part);
                try o.relu2Bf16(m.s.mlp_mid, n * local_di);
                try o.k.lane.matmulF32(s, m.s.mlp_mid, local_di, n, L.dense_down, m.s.sub, m.s.part);
                try m.allReduceF32(o, m.s.sub, n * c.hidden);
                try o.resGateRms(m.s.sub, L.post_ffn_norm, L.post_ffn_gate, m.s.res, next_attn_norm, if (next_attn_norm != 0) m.s.x else 0, n, c.hidden, c.eps);
            } else {
                // Router: x [n, D] @ router [E, D]^T -> f32 logits [n, E]
                try o.k.lane.matmulF32(s, m.s.x, c.hidden, n, L.router, m.s.router_logits, m.s.part);
                try o.routeEp(m.s.router_logits, L.router_bias, m.s.pick, m.s.wts, n, c.experts, c.top_k, c.routed_scaling, ep_start, local_e);
                try o.k.router.route(s, m.s.pick, pairs, plan_buckets, tile, m.s.plan);

                const skip_id: i32 = @intCast(local_e);
                const up_in: experts.Rows = .{ .x = m.s.x, .stride = c.hidden, .slots = c.top_k };
                const down_in: experts.Rows = .{ .x = m.s.act, .stride = c.moe_intermediate };
                if (prompt) {
                    try gx.prompt(s, .up, up_in, L.experts, m.s.plan, m.s.act, items, pairs, tile, skip_id);
                    try gx.prompt(s, .down_f32, down_in, L.experts, m.s.plan, m.s.exp_y, items, pairs, tile, skip_id);
                } else {
                    try gx.decode(s, .up, up_in, L.experts, m.s.plan, m.s.act, items, pairs, tile, skip_id);
                    try gx.decode(s, .down_f32, down_in, L.experts, m.s.plan, m.s.exp_y, items, pairs, tile, skip_id);
                }

                const moe_out = m.s.moe_shared;
                const shared_out = m.s.moe_shared + n * c.hidden * 4;
                try o.expertNormCombine(m.s.exp_y, L.expert_norm, m.s.pick, m.s.wts, moe_out, n, c.top_k, c.hidden, local_e, c.eps);

                // Shared expert TP shard
                const local_si = c.shared_intermediate / m.world;
                try o.k.lane.matmul(s, m.s.x, c.hidden, n, L.shared_up, m.s.mlp_mid, m.s.part);
                try o.relu2Bf16(m.s.mlp_mid, n * local_si);
                try o.k.lane.matmulF32(s, m.s.mlp_mid, local_si, n, L.shared_down, shared_out, m.s.part);

                // Single fused AllReduce of BOTH moe_out and shared_out!
                try m.allReduceF32(o, m.s.moe_shared, 2 * n * c.hidden);

                try o.sharedNormAdd(shared_out, L.shared_norm, moe_out, n, c.hidden, c.eps);
                try o.resGateRms(moe_out, L.post_ffn_norm, L.post_ffn_gate, m.s.res, next_attn_norm, if (next_attn_norm != 0) m.s.x else 0, n, c.hidden, c.eps);
            }
        }
    }

    /// Full forward pass: host-gathered F32 embeddings -> local layers -> optional Stage 6A tail -> final norm -> lm_head -> FP32 logits [pick.len, V].
    pub fn forward(m: *Model, o: kern.Ops, chains: []const Chain, prompt: bool, pick_opt: ?[]const usize, logits_out: u64) !void {
        const c = m.c;
        const s = o.s;
        var n: usize = 0;
        for (chains) |ch| n += ch.tokens.len;
        if (n == 0 or n > m.max_rows) return error.TooManyRows;

        // Gather F32 token embeddings on host and copy to GPU m.s.res
        var at: usize = 0;
        for (chains) |ch| for (ch.tokens) |tok| {
            if (tok >= c.vocab) return error.BadToken;
            const src = m.w.embed_host[@as(usize, tok) * c.hidden ..][0..c.hidden];
            @memcpy(m.embed_stage[at * c.hidden ..][0..c.hidden], src);
            at += 1;
        };
        try m.upload(s, m.s.res, std.mem.sliceAsBytes(m.embed_stage[0 .. n * c.hidden]));

        // Run local layers [first_layer .. last_layer)
        try m.runLocalLayers(o, chains, prompt);

        // If Stage 6A tail worker is attached, hand off m.s.res to secondary GPU for layers [tail_from .. 64)
        if (m.tail) |th| {
            try th.run(th.ctx, s, m.s.res, chains, prompt);
        }

        // Select rows for final norm + lm_head
        var default_ends: [round_rows]usize = undefined;
        const pick = pick_opt orelse blk: {
            var e: usize = 0;
            for (chains, 0..) |ch, j| {
                e += ch.tokens.len;
                default_ends[j] = e - 1;
            }
            break :blk default_ends[0..chains.len];
        };

        // Final RMSNorm on selected rows -> m.s.sel (bf16 [pick.len, D])
        for (pick, 0..) |r, j| {
            try o.rmsF32ToBf16(m.s.res + r * c.hidden * 4, m.w.norm, m.s.sel + j * c.hidden * 2, 1, c.hidden, c.eps);
        }

        // lm_head (TP=1 direct into logits_out; TP=2 AllGather per row)
        const head_w = m.w.head orelse return error.MissingHead;
        if (m.world == 1) {
            try o.k.lane.matmulF32(s, m.s.sel, c.hidden, pick.len, head_w, logits_out, m.s.part);
        } else {
            const local_v = c.localVocab(m.world);
            try o.k.lane.matmulF32(s, m.s.sel, c.hidden, pick.len, head_w, m.s.logits_local, m.s.part);
            for (0..pick.len) |j| {
                try m.allGatherF32(s, m.s.logits_local + j * local_v * 4, logits_out + j * c.vocab * 4, local_v);
            }
        }
    }
};
