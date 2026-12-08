//! Safetensors routed experts (BF16 and 128x128 block-FP8) for official Qwen4-35B-A3B checkpoints on CUDA.
const std = @import("std");
const cfg = @import("config.zig");
const moe = @import("moe_quant.zig");
const weights = @import("weights.zig");
const native = @import("cuda_experts.zig");
const st = @import("core").safetensors;

pub fn Experts(comptime C: type) type {
    const Fp8 = C.experts.Fp8Experts;
    const Bf16 = C.experts.Bf16Experts;
    const Router = C.grouped.Router;
    const Plan = C.grouped.Plan;
    const Layer = C.experts.Layer;
    const Rows = C.experts.Rows;

    const LayerBufs = struct {
        up: C.DeviceBuffer,
        down: C.DeviceBuffer,
        up_scale: ?C.DeviceBuffer = null,
        down_scale: ?C.DeviceBuffer = null,
        meta: Layer,

        fn deinit(self: *@This()) void {
            self.up.free();
            self.down.free();
            if (self.up_scale) |*b| b.free();
            if (self.down_scale) |*b| b.free();
        }
    };

    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        format: weights.RoutedFormat,
        plan_mod: C.Module,
        router: Router,
        fp8: ?Fp8 = null,
        bf16: ?Bf16 = null,
        route: C.Function,
        mix: C.Function,
        members: C.DeviceBuffer,
        items: C.DeviceBuffer,
        counts: C.DeviceBuffer,
        rank: C.DeviceBuffer,
        hist: C.DeviceBuffer,
        layers: []LayerBufs,
        rows: usize,

        fn scratchBytes(rows: usize) !usize {
            const pairs = try std.math.mul(usize, rows, moe.top);
            const max_items = C.grouped.maxItems(pairs, moe.experts, 16);
            const nblk = (pairs + C.grouped.small - 1) / C.grouped.small;
            const hist_bytes = try std.math.mul(usize, nblk * (moe.experts + 1), 4);
            var total = try std.math.mul(usize, pairs, 8); // members + rank
            total = try std.math.add(usize, total, try std.math.mul(usize, max_items, 12));
            total = try std.math.add(usize, total, hist_bytes);
            return std.math.add(usize, total, 64);
        }

        pub fn bytes(c: *const cfg.Config, routed: weights.RoutedFormat, rows: usize, has_mtp: bool) !usize {
            try moe.geometry(c);
            const per_layer: usize = switch (routed) {
                .safetensors_bf16, .safetensors_bf16_fused => blk: {
                    const up = Bf16.pairBytes(c.experts, c.intermediate, c.hidden);
                    const down = Bf16.bytes(c.experts, c.hidden, c.intermediate);
                    break :blk try std.math.add(usize, up, down);
                },
                .safetensors_fp8 => blk: {
                    const blk_sz = Fp8.block;
                    const up_w = try std.math.mul(usize, c.experts, try std.math.mul(usize, 2, try std.math.mul(usize, c.intermediate, c.hidden)));
                    const down_w = try std.math.mul(usize, c.experts, try std.math.mul(usize, c.hidden, c.intermediate));
                    const scale_blk = (c.intermediate / blk_sz) * (c.hidden / blk_sz);
                    const up_s = try std.math.mul(usize, c.experts, 2 * scale_blk * 4);
                    const down_s = try std.math.mul(usize, c.experts, scale_blk * 4);
                    break :blk try std.math.add(usize, try std.math.add(usize, up_w, down_w), try std.math.add(usize, up_s, down_s));
                },
                .external => return error.Qwen4RoutedLayer,
            };
            const total_layers = c.layers + @as(usize, @intFromBool(has_mtp));
            const all_layers = try std.math.mul(usize, total_layers, per_layer);
            // BF16 GPU packing uses a reusable one-layer staging buffer during load; count it in peak budget.
            const staging: usize = if (routed == .safetensors_bf16 or routed == .safetensors_bf16_fused)
                try std.math.mul(usize, c.experts, try std.math.mul(usize, c.intermediate, c.hidden) * 2 * 2)
            else
                0;
            return std.math.add(usize, try std.math.add(usize, all_layers, staging), try scratchBytes(rows));
        }

        pub fn load(a: std.mem.Allocator, g: anytype, reader: anytype, rows: usize, p: *cfg.Problem) !Self {
            const c = g.c;
            const routed = reader.stats.routed;
            try moe.geometry(c);
            if (rows == 0 or rows > 1024 or c.hidden % 128 != 0 or c.intermediate % 128 != 0)
                return p.reject("Qwen4 safetensors expert launch geometry");
            try g.backend.enter();
            const d = g.backend.driver;
            const sms: usize = if (g.backend.context) |ctx| @intCast(try ctx.attribute(.multiprocessor_count)) else 152;
            const route = try g.activation.?.module.function("q4_route");
            const mix = try g.activation.?.module.function("q4_mix");
            var plan_mod = try C.Module.load(d, C.kernels.experts);
            errdefer plan_mod.unload();
            const router = try Router.resolve(plan_mod);

            var fp8_k: ?Fp8 = null;
            errdefer if (fp8_k) |*k| k.unload();
            var bf16_k: ?Bf16 = null;
            errdefer if (bf16_k) |*k| k.unload();
            switch (routed) {
                .safetensors_fp8 => fp8_k = try Fp8.load(d, sms),
                .safetensors_bf16, .safetensors_bf16_fused => bf16_k = try Bf16.load(d, sms),
                .external => return error.Qwen4RoutedLayer,
            }

            const pairs = rows * moe.top;
            const max_items = C.grouped.maxItems(pairs, moe.experts, 16);
            const nblk = (pairs + C.grouped.small - 1) / C.grouped.small;
            var members = try C.DeviceBuffer.alloc(d, pairs * 4);
            errdefer members.free();
            var items = try C.DeviceBuffer.alloc(d, max_items * 12);
            errdefer items.free();
            var counts = try C.DeviceBuffer.alloc(d, 16);
            errdefer counts.free();
            var rank = try C.DeviceBuffer.alloc(d, @max(@as(usize, 1), pairs) * 4);
            errdefer rank.free();
            var hist = try C.DeviceBuffer.alloc(d, @max(@as(usize, 1), nblk * (moe.experts + 1)) * 4);
            errdefer hist.free();

            const total_layers = c.layers + @as(usize, @intFromBool(reader.stats.has_mtp));
            const layers = try a.alloc(LayerBufs, total_layers);
            errdefer a.free(layers);
            var loaded: usize = 0;
            errdefer for (layers[0..loaded]) |*l| l.deinit();

            const pre = reader.namespace.prefix();
            switch (routed) {
                .safetensors_fp8 => {
                    for (0..c.layers) |layer_idx| {
                        layers[layer_idx] = try loadFp8Layer(a, d, reader, pre, layer_idx, c.experts, c.hidden, c.intermediate);
                        loaded += 1;
                    }
                    if (reader.stats.has_mtp) {
                        layers[c.layers] = try loadFp8Layer(a, d, reader, "mtp.", 0, c.experts, c.hidden, c.intermediate);
                        loaded += 1;
                    }
                },
                .safetensors_bf16_fused => {
                    const mat_bytes = c.intermediate * c.hidden * 2;
                    var stage = try C.DeviceBuffer.alloc(d, c.experts * 2 * mat_bytes);
                    defer stage.free();
                    for (0..c.layers) |layer_idx| {
                        layers[layer_idx] = try loadBf16FusedLayer(d, g.backend.stream, &bf16_k.?, reader, pre, layer_idx, c.experts, c.hidden, c.intermediate, &stage);
                        loaded += 1;
                    }
                    if (reader.stats.has_mtp) {
                        layers[c.layers] = try loadBf16FusedLayer(d, g.backend.stream, &bf16_k.?, reader, "mtp.", 0, c.experts, c.hidden, c.intermediate, &stage);
                        loaded += 1;
                    }
                    try g.backend.stream.synchronize();
                },
                .safetensors_bf16 => {
                    const elem_per_mat = c.intermediate * c.hidden;
                    const mat_bytes = elem_per_mat * 2;
                    var stage_a = try C.DeviceBuffer.alloc(d, c.experts * mat_bytes);
                    defer stage_a.free();
                    var stage_b = try C.DeviceBuffer.alloc(d, c.experts * mat_bytes);
                    defer stage_b.free();
                    for (0..c.layers) |layer_idx| {
                        layers[layer_idx] = try loadBf16Layer(d, g.backend.stream, &bf16_k.?, reader, pre, layer_idx, c.experts, c.hidden, c.intermediate, &stage_a, &stage_b);
                        loaded += 1;
                    }
                    if (reader.stats.has_mtp) {
                        layers[c.layers] = try loadBf16Layer(d, g.backend.stream, &bf16_k.?, reader, "mtp.", 0, c.experts, c.hidden, c.intermediate, &stage_a, &stage_b);
                        loaded += 1;
                    }
                    try g.backend.stream.synchronize();
                },
                .external => unreachable,
            }

            return .{
                .a = a,
                .format = routed,
                .plan_mod = plan_mod,
                .router = router,
                .fp8 = fp8_k,
                .bf16 = bf16_k,
                .route = route,
                .mix = mix,
                .members = members,
                .items = items,
                .counts = counts,
                .rank = rank,
                .hist = hist,
                .layers = layers,
                .rows = rows,
            };
        }

        pub fn deinit(self: *Self) void {
            for (self.layers) |*l| l.deinit();
            self.a.free(self.layers);
            self.hist.free();
            self.rank.free();
            self.counts.free();
            self.items.free();
            self.members.free();
            if (self.fp8) |*k| k.unload();
            if (self.bf16) |*k| k.unload();
            self.plan_mod.unload();
        }

        pub fn forward(self: *const Self, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared_out: anytype, picks: anytype, weights_t: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
            const rows = x.rows;
            const width = g.c.hidden;
            const top = moe.top;
            if (rows == 0 or rows > self.rows or layer >= self.layers.len) return error.Qwen4RouterShape;
            const in = try native.bind(x, rows, width, .bf16);
            const scores = try native.bind(logits, rows, moe.experts, .bf16);
            const ids = try native.bind(picks, rows, top, .i32);
            const w = try native.bind(weights_t, rows, top, .bf16);
            const gate = try native.bind(shared_gate, rows, 1, .bf16);
            const residual = try native.bind(shared_out, rows, width, .bf16);
            const scratch = try native.bind(acts, rows, top * g.c.intermediate, .bf16);
            const experts_b = try native.bind(expert_out, rows, top * width, .bf16);
            const out = try native.bind(y, rows, width, .bf16);
            const stream = g.backend.stream;

            try native.dispatchRoute(C, self.route, stream, scores, ids, w, rows);
            const pairs = rows * top;
            // FP8 prompt_cw4 uses a 128-col shared-X tile with adaptive RT=1/2 so tile=64 wins from rows > 128.
            // BF16 routed experts keep tile=16 up to 512 rows where average expert occupancy is <= 16.
            const default_prompt_from: usize = if (self.fp8 != null) 128 else 512;
            const prompt_from: usize = if (std.c.getenv("TF_QWEN4_MOE_PROMPT_ROWS")) |v|
                std.fmt.parseInt(usize, std.mem.span(v), 10) catch default_prompt_from
            else
                default_prompt_from;
            const is_prompt = rows > prompt_from;
            const tile: usize = if (is_prompt) 64 else 16;
            const default_sk4_max: usize = if (self.fp8 != null) 32 else 7;
            const sk4_max: usize = if (std.c.getenv("TF_QWEN4_SK4_MAX_ROWS")) |v|
                std.fmt.parseInt(usize, std.mem.span(v), 10) catch default_sk4_max
            else
                default_sk4_max;
            const default_dn_sk4_max: usize = if (self.fp8 != null) 8 else 0;
            const dn_sk4_max: usize = if (std.c.getenv("TF_QWEN4_DN_SK4_MAX_ROWS")) |v|
                std.fmt.parseInt(usize, std.mem.span(v), 10) catch default_dn_sk4_max
            else
                default_dn_sk4_max;
            const use_sk4 = g.fast_bf16 and rows <= sk4_max;
            const use_dn_sk4 = g.fast_bf16 and rows <= dn_sk4_max;
            const max_it = C.grouped.maxItems(pairs, moe.experts, tile);
            const plan: Plan = .{
                .members = self.members.ptr,
                .items = self.items.ptr,
                .counts = self.counts.ptr,
                .rank = self.rank.ptr,
                .hist = self.hist.ptr,
            };
            try self.router.route(stream, ids.addr, pairs, moe.experts, tile, plan);

            const l = self.layers[layer].meta;
            const up_in: Rows = .{ .x = in.addr, .stride = width, .slots = top };
            const dn_in: Rows = .{ .x = scratch.addr, .stride = g.c.intermediate, .slots = 0 };
            switch (self.format) {
                .safetensors_fp8 => {
                    const k = &self.fp8.?;
                    try k.runSplitK(stream, .up, up_in, l, plan, is_prompt, scratch.addr, max_it, -1, use_sk4);
                    try k.runSplitK(stream, .down_bf16, dn_in, l, plan, is_prompt, experts_b.addr, max_it, -1, use_dn_sk4);
                },
                .safetensors_bf16, .safetensors_bf16_fused => {
                    const k = &self.bf16.?;
                    try k.runSplitK(stream, is_prompt, .up, up_in, l, plan, scratch.addr, max_it, -1, use_sk4);
                    try k.run(stream, is_prompt, .down_bf16, dn_in, l, plan, experts_b.addr, max_it, -1);
                },
                .external => return error.Qwen4RoutedLayer,
            }
            try native.dispatchMix(C, self.mix, stream, experts_b, w, residual, gate, out, rows, width);
        }

        fn copyScaleInv(t: st.Tensor, dst: []f32) !void {
            switch (t.dtype) {
                .f32 => {
                    if (t.bytes.len != dst.len * 4) return error.UnexpectedTensor;
                    @memcpy(std.mem.sliceAsBytes(dst), t.bytes);
                },
                .bf16 => {
                    if (t.bytes.len != dst.len * 2) return error.UnexpectedTensor;
                    for (dst, 0..) |*v, i| {
                        const bits = std.mem.readInt(u16, t.bytes[i * 2 ..][0..2], .little);
                        v.* = @bitCast(@as(u32, bits) << 16);
                    }
                },
                else => return error.UnexpectedTensor,
            }
        }

        fn loadFp8Layer(a: std.mem.Allocator, d: *const C.Driver, reader: anytype, pre: []const u8, layer_idx: usize, count: usize, dims: usize, width: usize) !LayerBufs {
            const blk = Fp8.block;
            const up_words_per = 2 * (width * dims / 4);
            const dn_words_per = dims * width / 4;
            const scale_per = (width / blk) * (dims / blk);

            const up_host = try a.alloc(u32, count * up_words_per);
            defer a.free(up_host);
            const dn_host = try a.alloc(u32, count * dn_words_per);
            defer a.free(dn_host);
            const up_scale = try a.alloc(f32, count * 2 * scale_per);
            defer a.free(up_scale);
            const dn_scale = try a.alloc(f32, count * scale_per);
            defer a.free(dn_scale);

            // Resolve mmap slices on the main thread (Checkpoint.find mutates its internal cache).
            const RawExpert = struct { gw: []const u8, uw: []const u8, dw: []const u8 };
            const raws = try a.alloc(RawExpert, count);
            defer a.free(raws);
            var nb: [256]u8 = undefined;
            for (0..count) |e| {
                const gw = try reader.get(try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.experts.{d}.gate_proj.weight", .{ pre, layer_idx, e }));
                const gs = try reader.get(try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.experts.{d}.gate_proj.weight_scale_inv", .{ pre, layer_idx, e }));
                const uw = try reader.get(try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.experts.{d}.up_proj.weight", .{ pre, layer_idx, e }));
                const us = try reader.get(try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.experts.{d}.up_proj.weight_scale_inv", .{ pre, layer_idx, e }));
                const dw = try reader.get(try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.experts.{d}.down_proj.weight", .{ pre, layer_idx, e }));
                const ds = try reader.get(try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.experts.{d}.down_proj.weight_scale_inv", .{ pre, layer_idx, e }));
                try copyScaleInv(gs, up_scale[(e * 2) * scale_per ..][0..scale_per]);
                try copyScaleInv(us, up_scale[(e * 2 + 1) * scale_per ..][0..scale_per]);
                try copyScaleInv(ds, dn_scale[e * scale_per ..][0..scale_per]);
                raws[e] = .{ .gw = gw.bytes, .uw = uw.bytes, .dw = dw.bytes };
            }

            const Ctx = struct {
                raws: []const RawExpert,
                dims: usize,
                width: usize,
                up_words_per: usize,
                dn_words_per: usize,
                up_host: []u32,
                dn_host: []u32,
                next: std.atomic.Value(usize) = .init(0),
                failed: std.atomic.Value(bool) = .init(false),

                fn work(ctx: *@This()) void {
                    const gpa = std.heap.page_allocator;
                    const tmp_g = gpa.alloc(u32, ctx.up_words_per / 2) catch {
                        ctx.failed.store(true, .release);
                        return;
                    };
                    defer gpa.free(tmp_g);
                    const tmp_u = gpa.alloc(u32, ctx.up_words_per / 2) catch {
                        ctx.failed.store(true, .release);
                        return;
                    };
                    defer gpa.free(tmp_u);
                    const unit = 32 * 2 * 4;
                    while (true) {
                        const e = ctx.next.fetchAdd(1, .monotonic);
                        if (e >= ctx.raws.len) return;
                        const r = ctx.raws[e];
                        Fp8.packOne(tmp_g, r.gw, ctx.width, ctx.dims);
                        Fp8.packOne(tmp_u, r.uw, ctx.width, ctx.dims);
                        const out_up = ctx.up_host[e * ctx.up_words_per ..][0..ctx.up_words_per];
                        for (0..tmp_g.len / unit) |blk_i| {
                            @memcpy(out_up[(2 * blk_i) * unit ..][0..unit], tmp_g[blk_i * unit ..][0..unit]);
                            @memcpy(out_up[(2 * blk_i + 1) * unit ..][0..unit], tmp_u[blk_i * unit ..][0..unit]);
                        }
                        Fp8.packOne(ctx.dn_host[e * ctx.dn_words_per ..][0..ctx.dn_words_per], r.dw, ctx.dims, ctx.width);
                    }
                }
            };

            var ctx: Ctx = .{
                .raws = raws,
                .dims = dims,
                .width = width,
                .up_words_per = up_words_per,
                .dn_words_per = dn_words_per,
                .up_host = up_host,
                .dn_host = dn_host,
            };
            const n_threads: usize = @min(@as(usize, 16), @max(@as(usize, 1), std.Thread.getCpuCount() catch 8));
            var threads: [16]std.Thread = undefined;
            var spawned: usize = 0;
            for (0..n_threads - 1) |ti| {
                threads[ti] = std.Thread.spawn(.{}, Ctx.work, .{&ctx}) catch break;
                spawned += 1;
            }
            ctx.work();
            for (0..spawned) |ti| threads[ti].join();
            if (ctx.failed.load(.acquire)) return error.UnexpectedTensor;

            var up = try C.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(up_host));
            errdefer up.free();
            var down = try C.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(dn_host));
            errdefer down.free();
            var us_buf = try C.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(up_scale));
            errdefer us_buf.free();
            var ds_buf = try C.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(dn_scale));
            errdefer ds_buf.free();
            return .{
                .up = up,
                .down = down,
                .up_scale = us_buf,
                .down_scale = ds_buf,
                .meta = .{
                    .format = .fp8g,
                    .up = up.ptr,
                    .down = down.ptr,
                    .up_scale = us_buf.ptr,
                    .down_scale = ds_buf.ptr,
                    .width = width,
                    .dims = dims,
                    .experts = count,
                },
            };
        }

        fn loadBf16FusedLayer(d: *const C.Driver, stream: C.Stream, k: *const Bf16, reader: anytype, pre: []const u8, layer_idx: usize, count: usize, dims: usize, width: usize, stage: *C.DeviceBuffer) !LayerBufs {
            const elem_per = width * dims;
            var up = try C.DeviceBuffer.alloc(d, Bf16.pairBytes(count, width, dims));
            errdefer up.free();
            var down = try C.DeviceBuffer.alloc(d, Bf16.bytes(count, dims, width));
            errdefer down.free();

            var b: [256]u8 = undefined;
            const gu = try reader.get(try std.fmt.bufPrint(&b, "{s}layers.{d}.mlp.experts.gate_up_proj", .{ pre, layer_idx }));
            try stage.upload(0, gu.bytes);
            try k.packPair(stream, stage.ptr, stage.ptr + elem_per * 2, 2 * elem_per, dims, up.ptr, count, width, dims);
            try stream.synchronize();

            const dn = try reader.get(try std.fmt.bufPrint(&b, "{s}layers.{d}.mlp.experts.down_proj", .{ pre, layer_idx }));
            try stage.upload(0, dn.bytes);
            try k.pack(stream, stage.ptr, .{ .stride = elem_per, .ld = width, .in_out = false }, down.ptr, count, dims, width);
            try stream.synchronize();

            return .{
                .up = up,
                .down = down,
                .meta = .{
                    .format = .bf16,
                    .up = up.ptr,
                    .down = down.ptr,
                    .width = width,
                    .dims = dims,
                    .experts = count,
                    .swiglu = true,
                },
            };
        }

        fn loadBf16Layer(d: *const C.Driver, stream: C.Stream, k: *const Bf16, reader: anytype, pre: []const u8, layer_idx: usize, count: usize, dims: usize, width: usize, stage_a: *C.DeviceBuffer, stage_b: *C.DeviceBuffer) !LayerBufs {
            const elem_per = width * dims;
            const mat_bytes = elem_per * 2;
            var up = try C.DeviceBuffer.alloc(d, Bf16.pairBytes(count, width, dims));
            errdefer up.free();
            var down = try C.DeviceBuffer.alloc(d, Bf16.bytes(count, dims, width));
            errdefer down.free();

            var b: [256]u8 = undefined;
            for (0..count) |e| {
                const gw = try reader.get(try std.fmt.bufPrint(&b, "{s}layers.{d}.mlp.experts.{d}.gate_proj.weight", .{ pre, layer_idx, e }));
                const uw = try reader.get(try std.fmt.bufPrint(&b, "{s}layers.{d}.mlp.experts.{d}.up_proj.weight", .{ pre, layer_idx, e }));
                try stage_a.upload(e * mat_bytes, gw.bytes);
                try stage_b.upload(e * mat_bytes, uw.bytes);
            }
            try k.packPair(stream, stage_a.ptr, stage_b.ptr, elem_per, dims, up.ptr, count, width, dims);
            try stream.synchronize();

            for (0..count) |e| {
                const dw = try reader.get(try std.fmt.bufPrint(&b, "{s}layers.{d}.mlp.experts.{d}.down_proj.weight", .{ pre, layer_idx, e }));
                try stage_a.upload(e * mat_bytes, dw.bytes);
            }
            try k.pack(stream, stage_a.ptr, .{ .stride = elem_per, .ld = width, .in_out = false }, down.ptr, count, dims, width);
            try stream.synchronize();

            return .{
                .up = up,
                .down = down,
                .meta = .{
                    .format = .bf16,
                    .up = up.ptr,
                    .down = down.ptr,
                    .width = width,
                    .dims = dims,
                    .experts = count,
                    .swiglu = true,
                },
            };
        }
    };
}
