//! CUDA implements the same dense graph and raw weight products on the engine's own driver and inference stream.
const std = @import("std");
const cfg = @import("config.zig");
const core = @import("core");
pub fn Gpu(comptime C: type) type {
    const B = @import("cuda_storage.zig").Backend(C);
    const Model = @import("model.zig").Model(B);
    const Scratch = @import("arena.zig").Arena(B);
    const Tensor = Scratch.Tensor;
    const Routed = if (@hasDecl(C, "tfq5")) @import("cuda_experts.zig").Experts(C) else void;
    const Tfp6 = if (@hasDecl(C, "tfq6")) @import("cuda_tfq6_experts.zig").Experts(C) else void;
    const SafetensorsRouted = if (@hasDecl(C, "experts") and @hasDecl(C, "grouped")) @import("cuda_safetensors_experts.zig").Experts(C) else void;
    const Gemms = if (@hasDecl(C, "vit")) C.vit.Gemms else void;
    const Projection = core.weight_only_cuda_adapter(core.weight_only, C);
    const Activation = core.hc_activation_cuda_adapter(core.hc_activation, C);
    const Pointwise = core.hc_pointwise_cuda_adapter(core.hc_pointwise, C);
    const Hc = @import("cuda_hc.zig").Kernels(C);
    const Gdn = @import("cuda_gdn.zig").Kernels(C);
    const Attention = @import("cuda_attention.zig").Kernels(C);
    const Ple = @import("cuda_ple.zig").Kernels(C);
    return struct {
        const Self = @This();
        pub const Storage = B;
        pub const kind: @import("native_admission.zig").Backend = .cuda;
        pub const Images = struct { projection: []const u8, hc_scalar: []const u8, hc: []const u8, gdn: []const u8, attention: []const u8, batch: []const u8, ple: []const u8 };
        pub const has_graph = @hasDecl(C, "graph");
        pub const GraphKey = struct {
            count: u8,
            slots: [16]u8 = @splat(0),
            cur_slots: [16]u8 = @splat(0),
            rows: [16]u8 = @splat(1),
            pub fn eql(a: GraphKey, b: GraphKey) bool {
                return a.count == b.count and
                    std.mem.eql(u8, a.slots[0..a.count], b.slots[0..a.count]) and
                    std.mem.eql(u8, a.cur_slots[0..a.count], b.cur_slots[0..a.count]) and
                    std.mem.eql(u8, a.rows[0..a.count], b.rows[0..a.count]);
            }
        };
        pub const GraphHit = struct { logits: Tensor, scratch_used: usize };
        pub const MtpGraphKey = struct {
            slot: u8,
            rows: u8,
            src_kind: u8,
            pub fn eql(a: MtpGraphKey, b: MtpGraphKey) bool {
                return a.slot == b.slot and a.rows == b.rows and a.src_kind == b.src_kind;
            }
        };
        pub const MtpChainGraphKey = struct {
            slot: u8,
            absorb_rows: u8,
            depth: u8,
            from_prompt: bool,
            pub fn eql(a: MtpChainGraphKey, b: MtpChainGraphKey) bool {
                return a.slot == b.slot and a.absorb_rows == b.absorb_rows and a.depth == b.depth and a.from_prompt == b.from_prompt;
            }
        };
        const GraphEntry = if (has_graph) struct {
            key: GraphKey,
            exec: C.graph.Exec,
            logits: Tensor,
            scratch_used: usize,
            tick: u64,
        } else void;
        const MtpGraphEntry = if (has_graph) struct {
            key: MtpGraphKey,
            exec: C.graph.Exec,
            logits: Tensor,
            scratch_used: usize,
            tick: u64,
        } else void;
        const MtpChainGraphEntry = if (has_graph) struct {
            key: MtpChainGraphKey,
            exec: C.graph.Exec,
            scratch_used: usize,
            tick: u64,
        } else void;
        const CachedFp8Weight = struct {
            buf: C.DeviceBuffer,
            scale: C.DeviceBuffer,
        };
        experts: ?Routed = null,
        tfp6: ?Tfp6 = null,
        st_experts: ?SafetensorsRouted = null,
        gemms: ?Gemms = null,
        gpa: std.mem.Allocator = undefined,
        bf16_gemv: ?[7]C.Function = null,
        bf16_gemv_small: ?C.Function = null,
        bf16_gemv_small_hc: ?C.Function = null,
        dense_gate_up_swiglu_fn: ?C.Function = null,
        dense_act_split_fn: ?C.Function = null,
        hc_down_inject_fn: ?C.Function = null,
        fused_linear: [cfg.max_layers]?Model.Matrix = @splat(null),
        fused_indexed: [cfg.max_layers]?Model.Matrix = @splat(null),
        fused_dense_gu: [cfg.max_layers]?Model.Matrix = @splat(null),
        fused_mtp_indexed: ?Model.Matrix = null,
        fused_mtp_gu: ?Model.Matrix = null,
        fused_bufs: std.ArrayListUnmanaged(C.DeviceBuffer) = .empty,
        gdn_prep_chunk_fn: ?C.Function = null,
        gdn_recur_chunk_fn: ?C.Function = null,
        gdn_post_chunk_fn: ?C.Function = null,
        gdn_wy_prep_fn: ?C.Function = null,
        gdn_wy_recur_fn: ?C.Function = null,
        wy_gdn_enabled: bool = true,
        hc_norm_fused: ?C.Function = null,
        hc_writeback_fused: ?C.Function = null,
        hc_dense_mix_fast: ?C.Function = null,
        pdl: bool = false,
        rmsnorm_fn: ?C.Function = null,
        mtp_add_fn: ?C.Function = null,
        embed_u32_fn: ?C.Function = null,
        argmax_bf16_fn: ?C.Function = null,
        argmax_part_fn: ?C.Function = null,
        argmax_reduce_fn: ?C.Function = null,
        argmax_scratch: ?C.DeviceBuffer = null,
        gdn_chunk_work: ?C.DeviceBuffer = null,
        embed_gpu: ?C.DeviceBuffer = null,
        embed_gpu_owned: bool = false,
        decode_tok_ids: ?C.DeviceBuffer = null,
        mtp_chain_toks: ?C.DeviceBuffer = null,
        mtp_chain_pos: ?C.DeviceBuffer = null,
        mtp_chain_entries: [32]?MtpChainGraphEntry = @splat(null),
        mtp_chain_seen: [32]?MtpChainGraphKey = @splat(null),
        mtp_chain_seen_idx: usize = 0,
        mtp_chain_tick: u64 = 0,
        pack_cols: ?C.Function = null,
        save_conv_fn: ?C.Function = null,
        gdn_batch_fn: ?C.Function = null,
        gdn_batch_1024_fn: ?C.Function = null,
        cublaslt_min_n: usize = 65536,
        absmax_bf16_fn: ?C.Function = null,
        quant_bf16_to_fp8_fn: ?C.Function = null,
        fast_bf16: bool = true,
        tcgen05_fp8: bool = false,
        fp8_weights: std.AutoHashMapUnmanaged(u64, CachedFp8Weight) = .empty,
        fp8_act_buf: ?C.DeviceBuffer = null,
        fp8_act_scale: ?C.DeviceBuffer = null,
        fp8_amax_buf: ?C.DeviceBuffer = null,
        graphs_enabled: bool = true,
        graph_capturing: bool = false,
        graph_pos: ?C.DeviceBuffer = null,
        graph_ple: ?C.DeviceBuffer = null,
        mtp_graph_pos: ?C.DeviceBuffer = null,
        mtp_graph_embed: ?C.DeviceBuffer = null,
        lanes_tab: ?C.DeviceBuffer = null,
        qsa_index: [cfg.max_layers]u8 = @splat(0),
        qsa_count: usize = 0,
        graph_entries: [64]?GraphEntry = @splat(null),
        graph_seen: [64]?GraphKey = @splat(null),
        graph_seen_idx: usize = 0,
        graph_tick: u64 = 0,
        mtp_graph_entries: [32]?MtpGraphEntry = @splat(null),
        mtp_graph_seen: [32]?MtpGraphKey = @splat(null),
        mtp_graph_seen_idx: usize = 0,
        mtp_graph_tick: u64 = 0,
        backend: *B,
        c: *const cfg.Config,
        rounding: core.hc_pointwise.Rounding,
        projection: ?Projection.Kernels = null,
        activation: ?Activation.Kernels = null,
        pointwise: ?Pointwise.Kernels = null,
        hc: ?Hc = null,
        gdn: ?Gdn = null,
        attention: ?Attention = null,
        lexical: ?Ple = null,
        rope: ?C.DeviceBuffer = null,
        trace: ?@import("node_trace.zig").Sink(B) = null,
        pub fn load(a: std.mem.Allocator, b: *B, c: *const cfg.Config, p: *cfg.Problem, images: Images, rounding: core.hc_pointwise.Rounding) !Self {
            try b.enter();
            if (b.stream.d != b.driver) return error.Qwen4DeviceContext;
            _ = try @import("native_admission.zig").check(c, .cuda, p);
            const tcgen05_on = blk: {
                const v = std.c.getenv("TF_TCGEN05_FP8") orelse break :blk false;
                break :blk std.mem.eql(u8, std.mem.span(v), "1");
            };
            const wy_on = blk: {
                const v = std.c.getenv("TF_QWEN4_WY_GDN") orelse break :blk true;
                break :blk !std.mem.eql(u8, std.mem.span(v), "0");
            };
            const pdl_on = blk: {
                const want = if (std.c.getenv("TF_QWEN4_PDL")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
                if (!want) break :blk false;
                if (@hasField(B, "context")) {
                    if (b.context) |ctx| {
                        const maj = ctx.attribute(.compute_capability_major) catch break :blk false;
                        break :blk maj >= 9;
                    }
                }
                break :blk false;
            };
            const lt_min_n: usize = if (std.c.getenv("TF_QWEN4_CUBLASLT_MIN_N")) |v|
                std.fmt.parseInt(usize, std.mem.span(v), 10) catch 65536
            else
                65536;
            var out: Self = .{ .gpa = a, .backend = b, .c = c, .rounding = rounding, .fast_bf16 = fastBf16Enabled(), .tcgen05_fp8 = tcgen05_on, .graphs_enabled = graphsEnabled(), .wy_gdn_enabled = wy_on, .pdl = pdl_on, .cublaslt_min_n = lt_min_n };
            errdefer out.drop();
            out.projection = try Projection.Kernels.load(b.driver, images.projection, false);
            if (out.fast_bf16) {
                const mod = out.projection.?.module;
                if (mod.function("tf_qwen4_bf16_gemv_r1")) |f1| {
                    if (mod.function("tf_qwen4_bf16_gemv_r2")) |f2| {
                        if (mod.function("tf_qwen4_bf16_gemv_r3")) |f3| {
                            if (mod.function("tf_qwen4_bf16_gemv_r4")) |f4| {
                                if (mod.function("tf_qwen4_bf16_gemv_r5")) |f5| {
                                    if (mod.function("tf_qwen4_bf16_gemv_r6")) |f6| {
                                        if (mod.function("tf_qwen4_bf16_gemv_r7")) |f7| {
                                            out.bf16_gemv = .{ f1, f2, f3, f4, f5, f6, f7 };
                                        } else |_| {}
                                    } else |_| {}
                                } else |_| {}
                            } else |_| {}
                        } else |_| {}
                    } else |_| {}
                } else |_| {}
                out.bf16_gemv_small = mod.function("tf_qwen4_bf16_gemv_small") catch null;
                out.bf16_gemv_small_hc = mod.function("tf_qwen4_bf16_gemv_small_hc") catch null;
                out.dense_gate_up_swiglu_fn = mod.function("tf_qwen4_dense_gate_up_swiglu") catch null;
                out.dense_act_split_fn = mod.function("tf_qwen4_dense_act_split") catch null;
                out.hc_down_inject_fn = mod.function("tf_qwen4_hc_down_inject") catch null;
                out.gdn_prep_chunk_fn = mod.function("tf_qwen4_gdn_prep_chunk") catch null;
                out.gdn_recur_chunk_fn = mod.function("tf_qwen4_gdn_recur_chunk") catch null;
                out.gdn_post_chunk_fn = mod.function("tf_qwen4_gdn_post_chunk") catch null;
                out.gdn_wy_prep_fn = mod.function("tf_qwen4_gdn_wy_prep") catch null;
                out.gdn_wy_recur_fn = mod.function("tf_qwen4_gdn_wy_recur") catch null;
                out.pack_cols = mod.function("tf_qwen4_pack_cols") catch null;
                out.save_conv_fn = mod.function("tf_qwen4_save_conv") catch null;
                out.gdn_batch_fn = mod.function("tf_qwen4_gdn_step1_batch") catch null;
                out.gdn_batch_1024_fn = mod.function("tf_qwen4_gdn_step1_batch_1024") catch null;
                out.absmax_bf16_fn = mod.function("tf_qwen4_absmax_bf16") catch null;
                out.quant_bf16_to_fp8_fn = mod.function("tf_qwen4_quant_bf16_to_fp8") catch null;
                if (Gemms != void) out.gemms = Gemms.init(a, b.driver) catch null;
            }
            out.activation = try Activation.Kernels.load(b.driver, images.hc_scalar, false);
            {
                const amod = out.activation.?.module;
                out.rmsnorm_fn = amod.function("qwen4_rmsnorm") catch null;
                out.mtp_add_fn = amod.function("qwen4_mtp_add_streams") catch null;
                out.embed_u32_fn = amod.function("qwen4_embed_u32") catch null;
                out.argmax_bf16_fn = amod.function("qwen4_argmax_bf16") catch null;
                out.argmax_part_fn = amod.function("qwen4_argmax_bf16_part") catch null;
                out.argmax_reduce_fn = amod.function("qwen4_argmax_bf16_reduce") catch null;
                if (out.fast_bf16) {
                    out.hc_norm_fused = amod.function("qwen4_hc_norm_fused") catch null;
                    out.hc_writeback_fused = amod.function("qwen4_hc_writeback_fused") catch null;
                    out.hc_dense_mix_fast = amod.function("qwen4_hc_dense_mix_fast") catch null;
                }
            }
            out.pointwise = try Pointwise.Kernels.load(b.driver, images.hc_scalar, false);
            out.hc = try Hc.load(b.driver, images.hc, .{ .hidden = c.hidden, .streams = c.streams });
            try out.hc.?.bindDense(try out.activation.?.module.function("qwen4_dense_act"));
            var linear = false;
            var sparse = false;
            for (c.kinds[0..c.layers], 0..) |layer_kind, li| {
                linear = linear or layer_kind == .linear_attention;
                if (layer_kind == .indexed_attention) {
                    sparse = true;
                    out.qsa_index[li] = @intCast(out.qsa_count);
                    out.qsa_count += 1;
                }
            }
            if (linear) out.gdn = try Gdn.load(b.driver, images.gdn);
            if (sparse) {
                out.attention = try Attention.load(b.driver, images.attention, images.batch);
                const table = try a.alloc(f32, 3 + c.rotary / 2);
                defer a.free(table);
                try @import("rotary_table.zig").fill(c.theta, c.rotary, table);
                // CUDA reads INV[i] directly; the three-word Metal prefix is not part of this buffer.
                out.rope = try b.upload(std.mem.sliceAsBytes(table[if (c.rotary == 0) 2 else 3..]));
            }
            if (c.ple_count > 0) out.lexical = try Ple.load(b.driver, images.ple, c);
            return out;
        }
        pub fn loadExperts(g: *Self, a: std.mem.Allocator, io: std.Io, dir: []const u8, rows: usize, p: *cfg.Problem) !void {
            if (Routed == void) return error.Qwen4RoutedLayer;
            g.experts = try Routed.load(a, io, dir, g, rows, p);
        }
        pub fn safetensorsExpertsBytes(c: *const cfg.Config, routed: @import("weights.zig").RoutedFormat, rows: usize, has_mtp: bool) !usize {
            if (SafetensorsRouted == void) return error.Qwen4RoutedLayer;
            return SafetensorsRouted.bytes(c, routed, rows, has_mtp);
        }
        pub fn loadSafetensorsExperts(g: *Self, a: std.mem.Allocator, reader: anytype, rows: usize, p: *cfg.Problem) !void {
            if (SafetensorsRouted == void) return error.Qwen4RoutedLayer;
            g.st_experts = try SafetensorsRouted.load(a, g, reader, rows, p);
        }
        pub fn usesTfp6(_: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
            return Tfp6 != void and @import("cuda_tfq6_pack.zig").marked(io, dir);
        }
        pub fn tfp6Bytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, rows: usize, p: *cfg.Problem) !usize {
            if (Tfp6 == void) return error.Qwen4RoutedLayer;
            return Tfp6.bytes(a, io, dir, c, rows, p);
        }
        pub fn loadTfp6(g: *Self, a: std.mem.Allocator, io: std.Io, dir: []const u8, rows: usize, budget: usize, p: *cfg.Problem) !void {
            if (Tfp6 == void) return error.Qwen4RoutedLayer;
            g.tfp6 = try Tfp6.load(a, io, dir, g, rows, budget, p);
        }
        pub fn sharedExpertForward(g: *Self, layer: usize, x: Tensor, acts: Tensor, out: Tensor) !void {
            if (Tfp6 == void) return error.Qwen4RoutedLayer;
            const packed_experts = if (g.tfp6) |*v| v else return error.Qwen4RoutedLayer;
            try packed_experts.shared(g, layer, x, acts, out);
        }
        pub fn expertsForward(g: *Self, layer: usize, x: Tensor, logits: Tensor, shared_gate: Tensor, shared: Tensor, picks: Tensor, weights: Tensor, acts: Tensor, expert_out: Tensor, y: Tensor) !void {
            if (SafetensorsRouted != void) if (g.st_experts) |*v|
                return v.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
            if (Tfp6 != void) if (g.tfp6) |*v|
                return v.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
            if (Routed == void) return error.Qwen4RoutedLayer;
            try g.experts.?.forward(g, layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
        }
        fn drop(g: *Self) void {
            if (comptime has_graph) {
                for (&g.graph_entries) |*slot| {
                    if (slot.*) |*entry| {
                        entry.exec.deinit();
                        slot.* = null;
                    }
                }
                for (&g.mtp_graph_entries) |*slot| {
                    if (slot.*) |*entry| {
                        entry.exec.deinit();
                        slot.* = null;
                    }
                }
                for (&g.mtp_chain_entries) |*slot| {
                    if (slot.*) |*entry| {
                        entry.exec.deinit();
                        slot.* = null;
                    }
                }
            }
            if (g.gdn_chunk_work) |b| g.backend.release(b);
            for (g.fused_bufs.items) |b| g.backend.release(b);
            g.fused_bufs.deinit(g.gpa);
            if (g.argmax_scratch) |b| g.backend.release(b);
            if (g.mtp_chain_pos) |b| g.backend.release(b);
            if (g.mtp_chain_toks) |b| g.backend.release(b);
            if (g.decode_tok_ids) |b| g.backend.release(b);
            if (g.embed_gpu_owned) if (g.embed_gpu) |b| g.backend.release(b);
            var fit = g.fp8_weights.valueIterator();
            while (fit.next()) |cw| {
                g.backend.release(cw.buf);
                g.backend.release(cw.scale);
            }
            g.fp8_weights.deinit(g.gpa);
            if (g.fp8_act_buf) |b| g.backend.release(b);
            if (g.fp8_act_scale) |b| g.backend.release(b);
            if (g.fp8_amax_buf) |b| g.backend.release(b);
            if (g.mtp_graph_embed) |b| g.backend.release(b);
            if (g.mtp_graph_pos) |b| g.backend.release(b);
            if (g.lanes_tab) |b| g.backend.release(b);
            if (g.graph_ple) |b| g.backend.release(b);
            if (g.graph_pos) |b| g.backend.release(b);
            if (Gemms != void) if (g.gemms) |*gm| gm.deinit();
            if (SafetensorsRouted != void) if (g.st_experts) |*e| e.deinit();
            if (Routed != void) if (g.experts) |*e| e.deinit();
            if (Tfp6 != void) if (g.tfp6) |*e| e.deinit();
            inline for (.{ "lexical", "gdn", "hc", "pointwise", "activation", "projection" }) |field| if (@field(g, field)) |*k| k.module.unload();
            if (g.attention) |*k| {
                k.batch.unload();
                k.attention.unload();
            }
            if (g.rope) |b| g.backend.release(b);
            g.* = undefined;
        }
        pub fn close(g: *Self) !void {
            try g.backend.drain();
            g.drop();
        }
        pub fn deinitDrained(g: *Self) void {
            g.drop();
        }
        pub fn begin(g: *Self) !void {
            try g.backend.enter();
        }
        pub fn submit(_: *Self) !void {}
        pub fn discard(_: *Self) void {}
        fn view(comptime V: type, t: *const Tensor) !V {
            return .{ .buffer = &t.buffer, .offset = t.offset, .len = try t.bytes() };
        }
        fn raw(comptime V: type, b: *const C.DeviceBuffer) V {
            return .{ .buffer = b, .len = b.len };
        }
        fn fastBf16Enabled() bool {
            const v = std.c.getenv("TF_QWEN4_FAST_BF16") orelse return true;
            return !std.mem.eql(u8, std.mem.span(v), "0");
        }
        fn graphsEnabled() bool {
            const v = std.c.getenv("TF_QWEN4_GRAPHS") orelse return true;
            return !std.mem.eql(u8, std.mem.span(v), "0");
        }
        fn gpuEmbedEnabled() bool {
            const v = std.c.getenv("TF_QWEN4_GPU_EMBED") orelse return true;
            return !std.mem.eql(u8, std.mem.span(v), "0");
        }
        fn fuseWeightsEnabled() bool {
            const v = std.c.getenv("TF_QWEN4_FUSE_WEIGHTS") orelse return true;
            return !std.mem.eql(u8, std.mem.span(v), "0");
        }
        fn concatBf16Matrices(g: *Self, mats: []const Model.Matrix) ?Model.Matrix {
            if (mats.len == 0) return null;
            const k = mats[0].params.k;
            var total_n: usize = 0;
            for (mats) |m| {
                if (m.params.format != .bf16 or m.params.k != k) return null;
                total_n += @intCast(m.params.n);
            }
            const total_bytes = total_n * @as(usize, @intCast(k)) * 2;
            const buf = g.backend.allocate(total_bytes) catch return null;
            var off: usize = 0;
            for (mats) |m| {
                const bytes = @as(usize, @intCast(m.params.n)) * @as(usize, @intCast(k)) * 2;
                g.backend.copy(buf, off, m.weight, 0, bytes) catch {
                    g.backend.release(buf);
                    return null;
                };
                off += bytes;
            }
            g.fused_bufs.append(g.gpa, buf) catch {
                g.backend.release(buf);
                return null;
            };
            var p = mats[0].params;
            p.n = @intCast(total_n);
            return .{ .params = p, .weight = buf, .scales = mats[0].scales, .biases = mats[0].biases };
        }
        pub fn loadFusedWeights(g: *Self, model: *const Model) void {
            if (!g.fast_bf16 or !fuseWeightsEnabled()) return;
            var count: usize = 0;
            for (model.layers, 0..) |layer, li| {
                switch (layer.mixer) {
                    .linear => |w| {
                        if (g.concatBf16Matrices(&.{ w.qkv, w.z, w.b, w.a })) |m| {
                            g.fused_linear[li] = m;
                            count += 1;
                        }
                    },
                    .indexed => |w| {
                        if (g.concatBf16Matrices(&.{ w.q, w.k, w.v, w.index })) |m| {
                            g.fused_indexed[li] = m;
                            count += 1;
                        }
                    },
                }
                if (layer.dense) |d| {
                    if (g.dense_act_split_fn != null) {
                        if (g.concatBf16Matrices(&.{ d.gate, d.up })) |m| {
                            g.fused_dense_gu[li] = m;
                            count += 1;
                        }
                    }
                }
            }
            if (model.mtp) |mtp| {
                switch (mtp.layer.mixer) {
                    .indexed => |w| {
                        if (g.concatBf16Matrices(&.{ w.q, w.k, w.v, w.index })) |m| {
                            g.fused_mtp_indexed = m;
                            count += 1;
                        }
                    },
                    else => {},
                }
                if (mtp.layer.dense) |d| {
                    if (g.dense_act_split_fn != null) {
                        if (g.concatBf16Matrices(&.{ d.gate, d.up })) |m| {
                            g.fused_mtp_gu = m;
                            count += 1;
                        }
                    }
                }
            }
            if (count > 0) {
                g.backend.drain() catch {};
                std.log.info("qwen4: fused {d} BF16 projection groups at load", .{count});
            }
        }
        pub fn fusedLinearMatrix(g: *const Self, layer: usize) ?Model.Matrix {
            return if (layer < g.fused_linear.len) g.fused_linear[layer] else null;
        }
        pub fn fusedIndexedMatrix(g: *const Self, layer: usize) ?Model.Matrix {
            return if (layer < g.fused_indexed.len) g.fused_indexed[layer] else null;
        }
        pub fn fusedDenseGuMatrix(g: *const Self, layer: usize) ?Model.Matrix {
            return if (layer < g.fused_dense_gu.len) g.fused_dense_gu[layer] else null;
        }
        pub fn fusedMtpIndexedMatrix(g: *const Self) ?Model.Matrix {
            return g.fused_mtp_indexed;
        }
        pub fn fusedMtpDenseGuMatrix(g: *const Self) ?Model.Matrix {
            return g.fused_mtp_gu;
        }
        pub fn denseActSplit(g: *Self, gu: Tensor, out: Tensor) !void {
            const f = g.dense_act_split_fn orelse return error.Qwen4HcBuffer;
            const total = out.rows * out.width;
            var args: C.Args = .{};
            args.add(try gu.buffer.at(gu.offset));
            args.add(try out.buffer.at(out.offset));
            args.add(@as(i32, @intCast(out.rows)));
            args.add(@as(i32, @intCast(out.width)));
            try g.launchPdl(f, .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } }, &args);
        }
        pub fn loadGpuEmbed(g: *Self, weights: anytype, model: *const Model, p: *cfg.Problem) void {
            if (!gpuEmbedEnabled() or g.embed_u32_fn == null) return;
            if (g.c.tie_embeddings and model.head.params.format == .bf16) {
                g.embed_gpu = model.head.weight;
                g.embed_gpu_owned = false;
                return;
            }
            if (weights.bf16TableBytes(model.embedding, p)) |bytes| {
                if (g.backend.upload(bytes)) |buf| {
                    g.embed_gpu = buf;
                    g.embed_gpu_owned = true;
                } else |_| {}
            }
        }
        pub fn hasGpuEmbed(g: *const Self) bool {
            return g.embed_gpu != null and g.embed_u32_fn != null;
        }
        pub fn hasGpuMtpChain(g: *const Self) bool {
            return g.hasGpuEmbed() and g.argmax_bf16_fn != null;
        }
        pub fn embedFromDevIds(g: *Self, tok_buf: C.DeviceBuffer, tok_off: usize, out: Tensor, rows: usize, streams: usize) !void {
            const f = g.embed_u32_fn orelse return error.Qwen4HcBuffer;
            const table = g.embed_gpu orelse return error.Qwen4HcBuffer;
            var args: C.Args = .{};
            args.add(try tok_buf.at(tok_off));
            args.add(table.ptr);
            args.add(try out.buffer.at(out.offset));
            args.add(@as(i32, @intCast(rows)));
            args.add(@as(i32, @intCast(g.c.hidden)));
            args.add(@as(i32, @intCast(streams)));
            try g.launchPdl(f, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(streams) }, .block = .{ .x = 256 } }, &args);
        }
        pub fn embedTokens(g: *Self, tokens: []const u32, out: Tensor, streams: usize) !void {
            const need = @max(@as(usize, 128), tokens.len) * 4;
            if (g.decode_tok_ids == null or g.decode_tok_ids.?.len < need) {
                if (g.decode_tok_ids) |old| g.backend.release(old);
                g.decode_tok_ids = try g.backend.allocate(need);
            }
            const buf = g.decode_tok_ids.?;
            try g.backend.write(buf, 0, std.mem.sliceAsBytes(tokens));
            try g.embedFromDevIds(buf, 0, out, tokens.len, streams);
        }
        pub fn argmaxBf16(g: *Self, logits: Tensor, out_buf: C.DeviceBuffer, out_off: usize) !void {
            if (g.argmax_part_fn != null and g.argmax_reduce_fn != null and g.argmax_scratch != null) {
                const sbuf = g.argmax_scratch.?;
                const nblocks: i32 = 64;
                const val_ptr = sbuf.ptr;
                const idx_ptr = sbuf.ptr + 64 * 4;
                const has_ptr = sbuf.ptr + 128 * 4;
                var a1: C.Args = .{};
                a1.add(try logits.buffer.at(logits.offset));
                a1.add(val_ptr);
                a1.add(idx_ptr);
                a1.add(has_ptr);
                a1.add(@as(i32, @intCast(logits.width)));
                try g.launchPdl(g.argmax_part_fn.?, .{ .grid = .{ .x = 64 }, .block = .{ .x = 256 } }, &a1);
                var a2: C.Args = .{};
                a2.add(val_ptr);
                a2.add(idx_ptr);
                a2.add(has_ptr);
                a2.add(try out_buf.at(out_off));
                a2.add(nblocks);
                try g.launchPdl(g.argmax_reduce_fn.?, .{ .grid = .{ .x = 1 }, .block = .{ .x = 64 } }, &a2);
                return;
            }
            const f = g.argmax_bf16_fn orelse return error.Qwen4HcBuffer;
            var args: C.Args = .{};
            args.add(try logits.buffer.at(logits.offset));
            args.add(try out_buf.at(out_off));
            args.add(@as(i32, @intCast(logits.width)));
            try g.launchPdl(f, .{ .grid = .{ .x = 1 }, .block = .{ .x = 1024 } }, &args);
        }
        pub fn mtpChainEnsureBuffers(g: *Self) !void {
            if (g.mtp_chain_toks == null) g.mtp_chain_toks = try g.backend.allocate(16 * 4);
            if (g.mtp_chain_pos == null) g.mtp_chain_pos = try g.backend.allocate(16 * 4);
            if (g.argmax_scratch == null) g.argmax_scratch = try g.backend.allocate(256 * 4);
        }
        pub fn mtpChainWriteInputs(g: *Self, follow: []const u32, positions: []const i32) !void {
            const tbuf = g.mtp_chain_toks orelse return error.Qwen4StateRange;
            const pbuf = g.mtp_chain_pos orelse return error.Qwen4StateRange;
            try g.backend.write(tbuf, 0, std.mem.sliceAsBytes(follow));
            try g.backend.write(pbuf, 0, std.mem.sliceAsBytes(positions));
        }
        pub fn mtpChainReadDrafts(g: *Self, out: []u32) !void {
            const tbuf = g.mtp_chain_toks orelse return error.Qwen4StateRange;
            try g.backend.enter();
            try tbuf.downloadAsync(8 * 4, std.mem.sliceAsBytes(out), g.backend.stream.handle);
            try g.backend.stream.synchronize();
        }
        pub fn mtpChainGraphHas(g: *const Self, key: MtpChainGraphKey) bool {
            if (comptime !has_graph) return false;
            for (g.mtp_chain_entries) |slot| if (slot) |entry| if (entry.key.eql(key)) return true;
            return false;
        }
        pub fn mtpChainGraphReplay(g: *Self, key: MtpChainGraphKey) !?usize {
            if (comptime !has_graph) return null;
            for (&g.mtp_chain_entries) |*slot| {
                if (slot.*) |*entry| {
                    if (entry.key.eql(key)) {
                        g.mtp_chain_tick += 1;
                        entry.tick = g.mtp_chain_tick;
                        try entry.exec.launchOn(g.backend.stream);
                        return entry.scratch_used;
                    }
                }
            }
            return null;
        }
        pub fn mtpChainGraphShouldCapture(g: *Self, key: MtpChainGraphKey) bool {
            if (comptime !has_graph) return false;
            _ = g;
            _ = key;
            return true;
        }
        pub fn mtpChainGraphEndCaptureAndLaunch(g: *Self, key: MtpChainGraphKey, scratch_used: usize) !bool {
            if (comptime !has_graph) return false;
            g.graph_capturing = false;
            var gr = C.graph.endCapture(g.backend.stream) catch return false;
            defer gr.deinit();
            var exec = gr.instantiate() catch return false;
            errdefer exec.deinit();
            exec.upload(g.backend.stream) catch {};
            try exec.launchOn(g.backend.stream);
            g.mtp_chain_tick += 1;
            var target: usize = 0;
            var oldest: u64 = std.math.maxInt(u64);
            for (g.mtp_chain_entries, 0..) |entry, i| {
                if (entry == null) {
                    target = i;
                    break;
                }
                if (entry.?.tick < oldest) {
                    oldest = entry.?.tick;
                    target = i;
                }
            }
            if (g.mtp_chain_entries[target]) |*old| old.exec.deinit();
            g.mtp_chain_entries[target] = .{ .key = key, .exec = exec, .scratch_used = scratch_used, .tick = g.mtp_chain_tick };
            return true;
        }
        pub fn decodeGraphReady(g: *Self, c: *const cfg.Config) bool {
            if (comptime !has_graph) return false;
            return g.graphs_enabled and c.ple_count <= 1;
        }
        pub fn mtpGraphEnsureBuffers(g: *Self, c: *const cfg.Config) !void {
            if (g.mtp_graph_pos == null) g.mtp_graph_pos = try g.backend.allocate(16);
            if (g.mtp_graph_embed == null) g.mtp_graph_embed = try g.backend.allocate(16 * c.hidden * 2);
        }
        pub fn mtpGraphEmbedTensor(g: *const Self, rows: usize, hidden: usize) ?Tensor {
            const buf = g.mtp_graph_embed orelse return null;
            return .{ .buffer = buf, .offset = 0, .rows = rows, .width = hidden, .kind = .bf16, .allocation_bytes = rows * hidden * 2 };
        }
        pub fn mtpGraphWritePos(g: *Self, pos: i32) !void {
            const buf = g.mtp_graph_pos orelse return error.Qwen4StateRange;
            const padded = [4]i32{ pos, 0, 0, 0 };
            try g.backend.write(buf, 0, std.mem.sliceAsBytes(&padded));
        }
        pub fn mtpGraphHas(g: *const Self, key: MtpGraphKey) bool {
            if (comptime !has_graph) return false;
            for (g.mtp_graph_entries) |slot| if (slot) |entry| if (entry.key.eql(key)) return true;
            return false;
        }
        pub fn mtpGraphReplay(g: *Self, key: MtpGraphKey) !?GraphHit {
            if (comptime !has_graph) return null;
            for (&g.mtp_graph_entries) |*slot| {
                if (slot.*) |*entry| {
                    if (entry.key.eql(key)) {
                        g.mtp_graph_tick += 1;
                        entry.tick = g.mtp_graph_tick;
                        try entry.exec.launchOn(g.backend.stream);
                        return .{ .logits = entry.logits, .scratch_used = entry.scratch_used };
                    }
                }
            }
            return null;
        }
        pub fn mtpGraphShouldCapture(g: *Self, key: MtpGraphKey) bool {
            if (comptime !has_graph) return false;
            for (g.mtp_graph_seen) |seen| if (seen) |k| if (k.eql(key)) return true;
            g.mtp_graph_seen[g.mtp_graph_seen_idx] = key;
            g.mtp_graph_seen_idx = (g.mtp_graph_seen_idx + 1) % g.mtp_graph_seen.len;
            return false;
        }
        pub fn mtpGraphEndCaptureAndLaunch(g: *Self, key: MtpGraphKey, logits: Tensor, scratch_used: usize) !bool {
            if (comptime !has_graph) return false;
            g.graph_capturing = false;
            var gr = C.graph.endCapture(g.backend.stream) catch return false;
            defer gr.deinit();
            var exec = gr.instantiate() catch return false;
            errdefer exec.deinit();
            exec.upload(g.backend.stream) catch {};
            try exec.launchOn(g.backend.stream);
            g.mtp_graph_tick += 1;
            var target: usize = 0;
            var oldest: u64 = std.math.maxInt(u64);
            for (g.mtp_graph_entries, 0..) |entry, i| {
                if (entry == null) {
                    target = i;
                    break;
                }
                if (entry.?.tick < oldest) {
                    oldest = entry.?.tick;
                    target = i;
                }
            }
            if (g.mtp_graph_entries[target]) |*old| old.exec.deinit();
            g.mtp_graph_entries[target] = .{ .key = key, .exec = exec, .logits = logits, .scratch_used = scratch_used, .tick = g.mtp_graph_tick };
            return true;
        }
        fn launchPdl(g: *const Self, f: C.Function, cfg_in: C.launch.Config, args: *C.Args) !void {
            var cfg_use = cfg_in;
            cfg_use.pdl = g.pdl;
            try C.launch.launch(f, cfg_use, g.backend.stream, args);
        }
        pub fn rmsnorm(g: *Self, n: Model.Norm, x: Tensor, y: Tensor, eps: f32) !void {
            const f = g.rmsnorm_fn orelse return error.Qwen4HcBuffer;
            var args: C.Args = .{};
            args.add(try x.buffer.at(x.offset));
            args.add(n.buffer.ptr);
            args.add(try y.buffer.at(y.offset));
            args.add(eps);
            args.add(@as(i32, @intCast(x.width)));
            try g.launchPdl(f, .{ .grid = .{ .x = @intCast(x.rows) }, .block = .{ .x = 256 } }, &args);
        }
        pub fn mtpAddStreams(g: *Self, branch: Tensor, h_fc: Tensor, out: Tensor) !void {
            const f = g.mtp_add_fn orelse return error.Qwen4HcBuffer;
            const total = out.rows * g.c.streams * g.c.hidden;
            var args: C.Args = .{};
            args.add(try branch.buffer.at(branch.offset));
            args.add(try h_fc.buffer.at(h_fc.offset));
            args.add(try out.buffer.at(out.offset));
            args.add(@as(i32, @intCast(out.rows)));
            args.add(@as(i32, @intCast(g.c.hidden)));
            args.add(@as(i32, @intCast(g.c.streams)));
            try g.launchPdl(f, .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } }, &args);
        }
        pub fn indexedMtp(
            g: *Self,
            scratch: *Scratch,
            w: Model.Indexed,
            kv_buf: C.DeviceBuffer,
            kv_offsets: [4]usize,
            kv_lens: [4]usize,
            capacity: usize,
            start_pos: usize,
            x: Tensor,
            y: Tensor,
            use_graph_pos: bool,
        ) !void {
            return g.indexedMtpAtPos(scratch, w, kv_buf, kv_offsets, kv_lens, capacity, start_pos, x, y, if (use_graph_pos) g.mtp_graph_pos else null, 0);
        }
        pub fn indexedMtpAtPos(
            g: *Self,
            scratch: *Scratch,
            w: Model.Indexed,
            kv_buf: C.DeviceBuffer,
            kv_offsets: [4]usize,
            kv_lens: [4]usize,
            capacity: usize,
            start_pos: usize,
            x: Tensor,
            y: Tensor,
            pos_buf: ?C.DeviceBuffer,
            pos_off: usize,
        ) !void {
            var problem: cfg.Problem = .{};
            const geometry = try @import("cuda_attention.zig").Geometry.of(g.c, &problem);
            const p: @import("cuda_attention.zig").Call = .{ .rows = x.rows, .start = start_pos, .capacity = capacity, .eps = g.c.eps, .gate = false };
            const z = try @import("cuda_attention.zig").sizes(geometry, p);
            const mark = scratch.used;
            defer scratch.rewind(mark) catch unreachable;
            var buffers: [23]C.DeviceBuffer = undefined;
            var views: [23]Attention.View = undefined;
            for ([_]usize{ 1, 7, 10, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22 }) |i| {
                if (i == 1 and pos_buf != null) {
                    buffers[1] = pos_buf.?;
                    views[1] = .{ .buffer = &buffers[1], .offset = pos_off, .len = 4 };
                    continue;
                }
                const span = try scratch.take(1, (z.bytes[i] + 3) / 4, .f32);
                buffers[i] = span.buffer;
                views[i] = .{ .buffer = &buffers[i], .offset = span.offset, .len = try span.bytes() };
            }
            buffers[0] = x.buffer;
            views[0] = try view(Attention.View, &x);
            buffers[2] = w.qn.buffer;
            buffers[3] = w.kn.buffer;
            buffers[4] = w.iqn.buffer;
            buffers[5] = w.ikn.buffer;
            buffers[6] = g.rope.?;
            for (2..7) |i| views[i] = raw(Attention.View, &buffers[i]);
            for ([_]usize{ 8, 9, 11, 12 }, 0..) |idx, k| {
                buffers[idx] = kv_buf;
                views[idx] = .{ .buffer = &buffers[idx], .offset = kv_offsets[k], .len = kv_lens[k] };
            }
            if (pos_buf == null) {
                const start: i32 = @intCast(start_pos);
                try g.backend.driver.check(g.backend.driver.api.cuMemsetD32Async(try buffers[1].at(views[1].offset), @bitCast(start), 1, g.backend.stream.handle), "qwen4 mtp attn pos");
            }
            try g.attention.?.encode(g.backend.stream, geometry, p, views);
            try g.pointwise.?.encode(g.backend.stream, .{ .rows = @intCast(x.rows), .hidden = @intCast(y.width), .streams = 1, .op = .output_gate, .round_mid = g.rounding, .gate_stride = @intCast(x.width), .gate_dim = 256 }, .{ .{ .buffer = views[20].buffer, .offset = views[20].offset, .len = views[20].len }, try view(Pointwise.View, &x), raw(Pointwise.View, &w.qn.buffer), try view(Pointwise.View, &y) });
        }
        pub fn decodeGraphEnsureBuffers(g: *Self, c: *const cfg.Config) !void {
            if (g.graph_pos == null) g.graph_pos = try g.backend.allocate(16 * 16);
            if (c.ple_count > 0 and g.graph_ple == null) g.graph_ple = try g.backend.allocate(16 * c.ple_dim * 2);
        }
        pub fn decodeGraphPleTensor(g: *const Self, rows: usize, ple_dim: usize) ?Tensor {
            const buf = g.graph_ple orelse return null;
            return .{
                .buffer = buf,
                .offset = 0,
                .rows = rows,
                .width = ple_dim,
                .kind = .bf16,
                .allocation_bytes = rows * ple_dim * 2,
            };
        }
        pub fn decodeGraphWritePos(g: *Self, positions: []const i32) !void {
            const buf = g.graph_pos orelse return error.Qwen4StateRange;
            var padded: [16][4]i32 = @splat(.{ 0, 0, 0, 0 });
            for (positions, 0..) |pos, i| padded[i][0] = pos;
            try g.backend.write(buf, 0, std.mem.sliceAsBytes(padded[0..positions.len]));
        }
        const lanes_max: usize = 32;
        const lanes_li_bytes: usize = (4 * lanes_max + 128) * 4;
        fn lanesTabBytes(g: *const Self) usize {
            return g.qsa_count * lanes_max * 4 * 8 + lanes_li_bytes;
        }
        pub fn stageLanesTab(g: *Self, segments: anytype) !void {
            if (g.qsa_count == 0 or segments.len == 0 or segments.len > lanes_max) return;
            const total_bytes = g.lanesTabBytes();
            if (g.lanes_tab == null) g.lanes_tab = try g.backend.allocate(total_bytes);
            var stack_buf: [32 * 32 * 4 * 8 + lanes_li_bytes]u8 = undefined;
            if (total_bytes > stack_buf.len) return;
            const tab = stack_buf[0..total_bytes];
            @memset(tab, 0);
            const ptrs_bytes = g.qsa_count * lanes_max * 4 * 8;
            const ptrs: []u64 = @alignCast(std.mem.bytesAsSlice(u64, tab[0..ptrs_bytes]));
            const ints: []i32 = @alignCast(std.mem.bytesAsSlice(i32, tab[ptrs_bytes..]));
            var row0: usize = 0;
            for (segments, 0..) |seg, i| {
                const n = seg.tokens.len;
                const pos = seg.state.pos;
                ints[i] = @as(i32, @intCast(pos)) - @as(i32, @intCast(row0));
                ints[lanes_max + i] = @intCast(pos);
                ints[2 * lanes_max + i] = @intCast(n);
                ints[3 * lanes_max + i] = @intCast(row0);
                for (0..n) |r| ints[4 * lanes_max + row0 + r] = @intCast(i);
                for (0..g.c.layers) |li| {
                    if (g.c.kinds[li] != .indexed_attention) continue;
                    const ai = g.qsa_index[li];
                    const l = seg.state.layout.layers[li];
                    const kc = try seg.state.kv(l.key);
                    const vc = try seg.state.kv(l.value);
                    const ikc = try seg.state.kv(l.index);
                    const pooled = try seg.state.kv(l.pooled);
                    ptrs[(ai * lanes_max + i) * 4 ..][0..4].* = .{
                        try kc.buffer.at(kc.offset),
                        try vc.buffer.at(vc.offset),
                        try ikc.buffer.at(ikc.offset),
                        try pooled.buffer.at(pooled.offset),
                    };
                }
                row0 += n;
            }
            try g.backend.write(g.lanes_tab.?, 0, tab);
        }
        pub fn decodeGraphHas(g: *const Self, key: GraphKey) bool {
            if (comptime !has_graph) return false;
            for (g.graph_entries) |slot| {
                if (slot) |entry| if (entry.key.eql(key)) return true;
            }
            return false;
        }
        pub fn decodeGraphReplay(g: *Self, key: GraphKey) !?GraphHit {
            if (comptime !has_graph) return null;
            for (&g.graph_entries) |*slot| {
                if (slot.*) |*entry| {
                    if (entry.key.eql(key)) {
                        g.graph_tick += 1;
                        entry.tick = g.graph_tick;
                        try entry.exec.launchOn(g.backend.stream);
                        return .{ .logits = entry.logits, .scratch_used = entry.scratch_used };
                    }
                }
            }
            return null;
        }
        pub fn decodeGraphShouldCapture(g: *Self, key: GraphKey) bool {
            if (comptime !has_graph) return false;
            if (key.count == 1 and key.rows[0] <= 8) return true;
            for (g.graph_seen) |seen| {
                if (seen) |k| if (k.eql(key)) return true;
            }
            g.graph_seen[g.graph_seen_idx] = key;
            g.graph_seen_idx = (g.graph_seen_idx + 1) % g.graph_seen.len;
            return false;
        }
        pub fn decodeGraphBeginCapture(g: *Self) !void {
            if (comptime !has_graph) return error.GraphNotPermitted;
            try C.graph.beginCapture(g.backend.stream, .thread_local);
            g.graph_capturing = true;
        }
        pub fn decodeGraphAbortCapture(g: *Self) void {
            if (comptime !has_graph) return;
            if (!g.graph_capturing) return;
            g.graph_capturing = false;
            if (C.graph.endCapture(g.backend.stream)) |graph_val| {
                var owned = graph_val;
                owned.deinit();
            } else |_| {}
        }
        pub fn decodeGraphEndCaptureAndLaunch(g: *Self, key: GraphKey, logits: Tensor, scratch_used: usize) !bool {
            if (comptime !has_graph) return false;
            g.graph_capturing = false;
            var gr = C.graph.endCapture(g.backend.stream) catch {
                return false;
            };
            defer gr.deinit();
            var exec = gr.instantiate() catch {
                return false;
            };
            errdefer exec.deinit();
            exec.upload(g.backend.stream) catch {};
            try exec.launchOn(g.backend.stream);
            g.graph_tick += 1;
            var target: usize = 0;
            var oldest: u64 = std.math.maxInt(u64);
            for (g.graph_entries, 0..) |entry, i| {
                if (entry == null) {
                    target = i;
                    break;
                }
                if (entry.?.tick < oldest) {
                    oldest = entry.?.tick;
                    target = i;
                }
            }
            if (g.graph_entries[target]) |*old| old.exec.deinit();
            g.graph_entries[target] = .{
                .key = key,
                .exec = exec,
                .logits = logits,
                .scratch_used = scratch_used,
                .tick = g.graph_tick,
            };
            return true;
        }
        pub fn packCols(g: *Self, src: Tensor, dst: Tensor, col0: usize) !bool {
            const f = g.pack_cols orelse return false;
            const rows = src.rows;
            const src_w = src.width;
            const dst_w = dst.width;
            const total = if (((src_w | dst_w | col0) & 7) == 0) rows * (src_w / 8) else rows * src_w;
            var args: C.Args = .{};
            args.add(try src.buffer.at(src.offset));
            args.add(try dst.buffer.at(dst.offset));
            args.add(@as(i32, @intCast(rows)));
            args.add(@as(i32, @intCast(src_w)));
            args.add(@as(i32, @intCast(dst_w)));
            args.add(@as(i32, @intCast(col0)));
            try g.launchPdl(f, .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } }, &args);
            return true;
        }
        fn quantizeBf16ToFp8(g: *Self, src: u64, dst_fp8: u64, scale_dst: u64, total: usize) !void {
            const af = g.absmax_bf16_fn orelse return error.Qwen4HcBuffer;
            const qf = g.quant_bf16_to_fp8_fn orelse return error.Qwen4HcBuffer;
            const amax = g.fp8_amax_buf orelse return error.Qwen4HcBuffer;
            try g.backend.driver.check(g.backend.driver.api.cuMemsetD32Async(amax.ptr, 0, 1, g.backend.stream.handle), "fp8 amax zero");
            const n8 = total >> 3;
            const grid_abs: u32 = @intCast(@min(@as(usize, 256), (n8 + 255) / 256));
            var a1: C.Args = .{};
            a1.add(src);
            a1.add(amax.ptr);
            a1.add(@as(u64, @intCast(total)));
            try C.launch.launch(af, .{ .grid = .{ .x = @max(@as(u32, 1), grid_abs) }, .block = .{ .x = 256 } }, g.backend.stream, &a1);
            const grid_q: u32 = @intCast(@min(@as(usize, 1024), (n8 + 255) / 256));
            var a2: C.Args = .{};
            a2.add(src);
            a2.add(amax.ptr);
            a2.add(dst_fp8);
            a2.add(scale_dst);
            a2.add(@as(u64, @intCast(total)));
            try C.launch.launch(qf, .{ .grid = .{ .x = @max(@as(u32, 1), grid_q) }, .block = .{ .x = 256 } }, g.backend.stream, &a2);
        }
        fn tryProjectFp8(g: *Self, gm: *Gemms, x_addr: u64, w_ptr: u64, y_addr: u64, rows: usize, n: usize, k: usize) !bool {
            if (!g.tcgen05_fp8 or g.absmax_bf16_fn == null or g.quant_bf16_to_fp8_fn == null) return false;
            if (rows < 16 or (rows & 15) != 0 or (n & 15) != 0 or (k & 15) != 0 or n < 512 or k < 512) return false;
            const act_bytes = rows * k;
            if (g.graph_capturing) {
                if (g.fp8_amax_buf == null or g.fp8_act_scale == null) return false;
                if (g.fp8_act_buf == null or g.fp8_act_buf.?.len < act_bytes) return false;
                const cw = g.fp8_weights.get(w_ptr) orelse return false;
                try g.quantizeBf16ToFp8(x_addr, g.fp8_act_buf.?.ptr, g.fp8_act_scale.?.ptr, act_bytes);
                gm.runFp8(g.backend.stream, g.fp8_act_buf.?.ptr, cw.buf.ptr, g.fp8_act_scale.?.ptr, cw.scale.ptr, y_addr, rows, n, k, .bf16) catch return false;
                return true;
            }
            if (g.fp8_amax_buf == null) g.fp8_amax_buf = try g.backend.allocate(16);
            if (g.fp8_act_scale == null) g.fp8_act_scale = try g.backend.allocate(16);
            if (g.fp8_act_buf == null or g.fp8_act_buf.?.len < act_bytes) {
                if (g.fp8_act_buf) |old| g.backend.release(old);
                g.fp8_act_buf = try g.backend.allocate(@max(act_bytes, 16 * 8192));
            }
            const cw = if (g.fp8_weights.get(w_ptr)) |existing| existing else blk: {
                const w_bytes = n * k;
                const w_buf = try g.backend.allocate(w_bytes);
                errdefer g.backend.release(w_buf);
                const w_sc = try g.backend.allocate(16);
                errdefer g.backend.release(w_sc);
                try g.quantizeBf16ToFp8(w_ptr, w_buf.ptr, w_sc.ptr, w_bytes);
                const entry: CachedFp8Weight = .{ .buf = w_buf, .scale = w_sc };
                try g.fp8_weights.put(g.gpa, w_ptr, entry);
                break :blk entry;
            };
            try g.quantizeBf16ToFp8(x_addr, g.fp8_act_buf.?.ptr, g.fp8_act_scale.?.ptr, act_bytes);
            gm.runFp8(g.backend.stream, g.fp8_act_buf.?.ptr, cw.buf.ptr, g.fp8_act_scale.?.ptr, cw.scale.ptr, y_addr, rows, n, k, .bf16) catch return false;
            return true;
        }
        pub fn projectStrided(g: *Self, w: Model.Matrix, x: Tensor, dst: Tensor, col0: usize) !bool {
            if (!g.fast_bf16 or g.trace != null) return false;
            if (w.params.format != .bf16 or (w.params.k & 7) != 0) return false;
            const n: usize = @intCast(w.params.n);
            const k: usize = @intCast(w.params.k);
            if (x.width != k or x.kind != .bf16 or x.rows == 0 or x.rows > 7) return false;
            if (n >= 65536) return false;
            const x_addr = try x.buffer.at(x.offset);
            const y_addr = try dst.buffer.at(dst.offset + col0 * 2);
            const out_ld: i32 = @intCast(dst.width);
            if (g.bf16_gemv_small) |sf| {
                if (n < 8 or (x.rows <= 7 and n <= 512)) {
                    var args: C.Args = .{};
                    args.add(x_addr);
                    args.add(w.weight.ptr);
                    args.add(y_addr);
                    args.add(@as(i32, @intCast(n)));
                    args.add(@as(i32, @intCast(k)));
                    args.add(out_ld);
                    try g.launchPdl(sf, .{ .grid = .{ .x = @intCast(n), .y = @intCast(x.rows) }, .block = .{ .x = 256 } }, &args);
                    return true;
                }
            }
            if (g.bf16_gemv) |fns| {
                var args: C.Args = .{};
                args.add(x_addr);
                args.add(w.weight.ptr);
                args.add(y_addr);
                args.add(@as(i32, @intCast(n)));
                args.add(@as(i32, @intCast(k)));
                args.add(out_ld);
                try g.launchPdl(fns[x.rows - 1], .{ .grid = .{ .x = @intCast((n + 3) / 4) }, .block = .{ .x = 128 } }, &args);
                return true;
            }
            return false;
        }
        pub fn denseGateUpSwiglu(g: *Self, gate: Model.Matrix, up: Model.Matrix, x: Tensor, out: Tensor) !bool {
            if (!g.fast_bf16 or g.trace != null) return false;
            const f = g.dense_gate_up_swiglu_fn orelse return false;
            if (gate.params.format != .bf16 or up.params.format != .bf16) return false;
            if (gate.params.n != up.params.n or gate.params.k != up.params.k) return false;
            const n: usize = @intCast(gate.params.n);
            const k: usize = @intCast(gate.params.k);
            if ((k & 7) != 0 or x.width != k or x.rows == 0 or x.rows > 7 or n > 1024) return false;
            var args: C.Args = .{};
            args.add(try x.buffer.at(x.offset));
            args.add(gate.weight.ptr);
            args.add(up.weight.ptr);
            args.add(try out.buffer.at(out.offset));
            args.add(@as(i32, @intCast(n)));
            args.add(@as(i32, @intCast(k)));
            try g.launchPdl(f, .{ .grid = .{ .x = @intCast(n), .y = @intCast(x.rows) }, .block = .{ .x = 256 } }, &args);
            return true;
        }
        pub fn project(g: *Self, w: Model.Matrix, x: Tensor, y: Tensor) !void {
            var p = w.params;
            p.rows = @intCast(x.rows);
            if (y.rows != x.rows or y.width != w.params.n) return error.Qwen4ProjectionShape;
            if (g.fast_bf16 and w.params.format == .bf16 and (w.params.k & 7) == 0) {
                const n: usize = @intCast(w.params.n);
                const k: usize = @intCast(w.params.k);
                const x_addr = try x.buffer.at(x.offset);
                const y_addr = try y.buffer.at(y.offset);
                if (Gemms != void and ((x.rows >= 8 and n >= 8) or n >= g.cublaslt_min_n)) {
                    if (g.gemms) |*gm| {
                        if (try g.tryProjectFp8(gm, x_addr, w.weight.ptr, y_addr, x.rows, n, k)) return;
                        try gm.run(g.backend.stream, x_addr, w.weight.ptr, y_addr, x.rows, n, k, .bf16);
                        return;
                    }
                }
                if (g.bf16_gemv_small) |sf| {
                    if (n < 8 or (x.rows <= 7 and n <= 512)) {
                        var args: C.Args = .{};
                        args.add(x_addr);
                        args.add(w.weight.ptr);
                        args.add(y_addr);
                        args.add(@as(i32, @intCast(n)));
                        args.add(@as(i32, @intCast(k)));
                        args.add(@as(i32, @intCast(n)));
                        try g.launchPdl(sf, .{ .grid = .{ .x = @intCast(n), .y = @intCast(x.rows) }, .block = .{ .x = 256 } }, &args);
                        return;
                    }
                }
                if (g.bf16_gemv) |fns| {
                    var r: usize = 0;
                    while (r < x.rows) {
                        const chunk = @min(@as(usize, 7), x.rows - r);
                        var args: C.Args = .{};
                        args.add(x_addr + r * k * 2);
                        args.add(w.weight.ptr);
                        args.add(y_addr + r * n * 2);
                        args.add(@as(i32, @intCast(n)));
                        args.add(@as(i32, @intCast(k)));
                        args.add(@as(i32, @intCast(n)));
                        try g.launchPdl(fns[chunk - 1], .{ .grid = .{ .x = @intCast((n + 3) / 4) }, .block = .{ .x = 128 } }, &args);
                        r += chunk;
                    }
                    return;
                }
            }
            try g.projection.?.encode(g.backend.stream, p, try view(Projection.View, &x), raw(Projection.View, &w.weight), raw(Projection.View, &w.scales), raw(Projection.View, &w.biases), try view(Projection.View, &y));
        }
        pub fn projectHcDown(g: *Self, w: Model.Matrix, x: Tensor, y: Tensor, streams: usize) !bool {
            if (!g.fast_bf16 or g.trace != null) return false;
            const sf = g.bf16_gemv_small_hc orelse return false;
            if (w.params.format != .bf16 or (w.params.k & 7) != 0) return false;
            const n: usize = @intCast(w.params.n);
            const k: usize = @intCast(w.params.k);
            if (!(x.rows <= 7 and n <= 512)) return false;
            var args: C.Args = .{};
            args.add(try x.buffer.at(x.offset));
            args.add(w.weight.ptr);
            args.add(try y.buffer.at(y.offset));
            args.add(@as(i32, @intCast(n)));
            args.add(@as(i32, @intCast(k)));
            args.add(@as(i32, @intCast(streams)));
            try g.launchPdl(sf, .{ .grid = .{ .x = @intCast(n), .y = @intCast(x.rows) }, .block = .{ .x = 256 } }, &args);
            return true;
        }
        pub fn projectHcDownInject(g: *Self, w_down: Model.Matrix, w_inj: Model.Matrix, x: Tensor, y_down: Tensor, y_inj: Tensor, streams: usize) !bool {
            if (!g.fast_bf16 or g.trace != null) return false;
            const f = g.hc_down_inject_fn orelse return false;
            if (w_down.params.format != .bf16 or w_inj.params.format != .bf16) return false;
            if (w_down.params.k != w_inj.params.k or (w_down.params.k & 7) != 0) return false;
            const n_down: usize = @intCast(w_down.params.n);
            const n_inj: usize = @intCast(w_inj.params.n);
            const k: usize = @intCast(w_down.params.k);
            if (x.rows == 0 or x.rows > 7 or n_down > 512 or n_inj > 64) return false;
            var args: C.Args = .{};
            args.add(try x.buffer.at(x.offset));
            args.add(w_down.weight.ptr);
            args.add(w_inj.weight.ptr);
            args.add(try y_down.buffer.at(y_down.offset));
            args.add(try y_inj.buffer.at(y_inj.offset));
            args.add(@as(i32, @intCast(n_down)));
            args.add(@as(i32, @intCast(n_inj)));
            args.add(@as(i32, @intCast(k)));
            args.add(@as(i32, @intCast(streams)));
            try g.launchPdl(f, .{ .grid = .{ .x = @intCast(n_down + n_inj), .y = @intCast(x.rows) }, .block = .{ .x = 256 } }, &args);
            return true;
        }
        pub fn hcNorm(g: *Self, n: Model.Norm, x: Tensor, sums: Tensor, y: Tensor, eps: f32) !void {
            if (!n.prepared) return error.Qwen4NormNotPrepared;
            if (g.fast_bf16 and g.trace == null and g.hc_norm_fused != null and (g.c.hidden % 256) == 0 and g.c.hidden <= 4096) {
                var args: C.Args = .{};
                args.add(try x.buffer.at(x.offset));
                args.add(n.buffer.ptr);
                args.add(try y.buffer.at(y.offset));
                args.add(eps);
                args.add(@as(i32, @intCast(g.c.hidden)));
                args.add(@as(i32, @intCast(g.c.streams)));
                try g.launchPdl(g.hc_norm_fused.?, .{ .grid = .{ .x = @intCast(x.rows), .y = @intCast(g.c.streams) }, .block = .{ .x = 256 } }, &args);
                return;
            }
            const p: @import("hc_layout.zig").Call = .{ .rows = x.rows, .eps = eps };
            try g.hc.?.encode(g.backend.stream, .sum, p, &.{ try view(Hc.View, &x), try view(Hc.View, &sums) });
            try g.hc.?.encode(g.backend.stream, .norm, p, &.{ try view(Hc.View, &x), try view(Hc.View, &sums), raw(Hc.View, &n.buffer), try view(Hc.View, &y) });
        }
        pub fn hcActivation(g: *Self, x: Tensor, y: Tensor, streams: usize, injection: bool) !void {
            try g.activation.?.encode(g.backend.stream, .{ .rows = @intCast(x.rows), .cols = @intCast(x.width), .streams = @intCast(streams), .injection = @intFromBool(injection) }, try view(Activation.View, &x), try view(Activation.View, &y));
        }
        pub fn hcMix(g: *Self, up: Tensor, x: Tensor, y: Tensor, sums: Tensor) !void {
            if (g.fast_bf16 and g.trace == null and g.hc_dense_mix_fast != null and (g.c.hidden & 7) == 0) {
                const n8 = g.c.hidden >> 3;
                var args: C.Args = .{};
                args.add(try up.buffer.at(up.offset));
                args.add(try x.buffer.at(x.offset));
                args.add(try y.buffer.at(y.offset));
                args.add(@as(i32, @intCast(g.c.hidden)));
                args.add(@as(i32, @intCast(g.c.streams)));
                try g.launchPdl(g.hc_dense_mix_fast.?, .{ .grid = .{ .x = @intCast(x.rows), .y = @intCast((n8 + 31) / 32) }, .block = .{ .x = 32 } }, &args);
                return;
            }
            try g.hc.?.encode(g.backend.stream, .mix, .{ .rows = x.rows }, &.{ try view(Hc.View, &up), try view(Hc.View, &x), try view(Hc.View, &y), try view(Hc.View, &sums) });
        }
        pub fn canFuseWriteback(g: *const Self) bool {
            return g.fast_bf16 and g.trace == null and g.hc_writeback_fused != null;
        }
        pub fn writebackFused(g: *Self, x: Tensor, branch: Tensor, raw_inj: Tensor, y: Tensor) !void {
            const f = g.hc_writeback_fused orelse return error.Qwen4HcBuffer;
            const total = if ((g.c.hidden & 7) == 0) x.rows * (g.c.hidden >> 3) * g.c.streams else x.rows * g.c.hidden * g.c.streams;
            var args: C.Args = .{};
            args.add(try x.buffer.at(x.offset));
            args.add(try branch.buffer.at(branch.offset));
            args.add(try raw_inj.buffer.at(raw_inj.offset));
            args.add(try y.buffer.at(y.offset));
            args.add(@as(i32, @intCast(x.rows)));
            args.add(@as(i32, @intCast(g.c.hidden)));
            args.add(@as(i32, @intCast(g.c.streams)));
            args.add(@as(i32, @intFromEnum(g.rounding)));
            try g.launchPdl(f, .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } }, &args);
        }
        pub fn writeback(g: *Self, x: Tensor, branch: Tensor, injection: Tensor, y: Tensor) !void {
            try g.pointwise.?.encode(g.backend.stream, .{ .rows = @intCast(x.rows), .hidden = @intCast(g.c.hidden), .streams = @intCast(g.c.streams), .op = .branch, .round_mid = g.rounding }, .{ try view(Pointwise.View, &x), try view(Pointwise.View, &branch), try view(Pointwise.View, &injection), try view(Pointwise.View, &y) });
        }
        pub fn swiglu(g: *Self, gate: Tensor, up: Tensor, y: Tensor) !void {
            try g.hc.?.encode(g.backend.stream, .act, .{ .rows = gate.rows, .width = gate.width }, &.{ try view(Hc.View, &gate), try view(Hc.View, &up), try view(Hc.View, &y) });
        }
        fn range(g: *Self, b: C.DeviceBuffer, offset: usize, len: usize) !core.weight_only.Range {
            if (b.d != g.backend.driver) return error.Qwen4DeviceContext;
            if (offset > b.len or len > b.len - offset) return error.Qwen4StateRange;
            return .{ .address = try std.math.add(usize, @intCast(b.ptr), offset), .len = len };
        }
        fn note(g: *Self, layer: usize, scope: []const u8, node: []const u8, v: anytype, rows: usize, width: usize, element: @import("node_trace.zig").Kind, first: usize) !void {
            const sink = g.trace orelse return;
            var key: [192]u8 = undefined;
            const buffer = if (@TypeOf(v.buffer) == C.DeviceBuffer) v.buffer else v.buffer.*;
            try sink.view(try @import("node_trace.zig").label(&key, layer, scope, node), .{ .buffer = buffer, .offset = v.offset }, rows, width, element, first);
        }
        pub fn delta(g: *Self, w: Model.Linear, state: anytype, layer: usize, x: Tensor, y: Tensor, sums: Tensor) !void {
            const l = state.layout.layers[layer];
            const cs = try state.current(l.conv);
            const input = try state.current(l.recurrent);
            const out = try state.rowSpan(l.recurrent);
            const p: @import("cuda_gdn.zig").Params = .{ .rows = x.rows, .keys = g.c.key_heads, .values = g.c.value_heads, .eps = g.c.eps, .gate = if (g.c.gate == .silu) .silu else .sigmoid, .row_stride = state.layout.state_bytes, .weight_flags = @import("cuda_gdn.zig").weightFlags(w.conv_bf16, w.norm.mid_bf16), .final_only = state.final_only };
            const ranges = [10]core.weight_only.Range{
                try g.range(x.buffer, x.offset, try x.bytes()),          try g.range(cs.buffer, cs.offset, cs.len),    try g.range(w.conv, 0, w.conv.len),               try g.range(input.buffer, input.offset, input.len),
                try g.range(w.alog, 0, w.alog.len),                      try g.range(w.dt, 0, w.dt.len),               try g.range(w.norm.buffer, 0, w.norm.buffer.len), try g.range(y.buffer, y.offset, try y.bytes()),
                try g.range(sums.buffer, sums.offset, try sums.bytes()), try g.range(out.buffer, out.offset, out.len),
            };
            if (state.final_only and x.rows >= 16 and g.gdn_prep_chunk_fn != null and g.gdn_recur_chunk_fn != null and g.gdn_post_chunk_fn != null) {
                const use_wy = g.wy_gdn_enabled and x.rows >= 32 and g.gdn_wy_prep_fn != null and g.gdn_wy_recur_fn != null;
                const need = if (use_wy) Gdn.wyWorkBytes(@max(x.rows, 128), g.c.value_heads) else Gdn.chunkWorkBytes(@max(x.rows, 128), g.c.value_heads);
                if (g.gdn_chunk_work == null or g.gdn_chunk_work.?.len < need) {
                    if (g.gdn_chunk_work) |old| g.backend.release(old);
                    g.gdn_chunk_work = try g.backend.allocate(need);
                }
                try @import("cuda_gdn.zig").validate(p, ranges);
                const work_ptr = g.gdn_chunk_work.?.ptr;
                const prep_bytes = p.rows * p.values * 388 * 4;
                const ys_ptr = work_ptr + prep_bytes;
                {
                    var a: C.Args = .{};
                    a.add(@as(u64, @intCast(ranges[0].address)));
                    a.add(@as(u64, @intCast(ranges[1].address)));
                    a.add(@as(u64, @intCast(ranges[2].address)));
                    a.add(@as(u64, @intCast(ranges[4].address)));
                    a.add(@as(u64, @intCast(ranges[5].address)));
                    a.add(work_ptr);
                    a.add(@as(c_int, @intCast(p.rows)));
                    a.add(@as(c_int, @intCast(p.keys)));
                    a.add(@as(c_int, @intCast(p.values)));
                    a.add(@as(c_int, p.weight_flags));
                    try C.launch.launch(g.gdn_prep_chunk_fn.?, .{ .grid = .{ .x = @intCast(p.values), .y = @intCast(p.rows) }, .block = .{ .x = 128 } }, g.backend.stream, &a);
                }
                if (use_wy) {
                    const chunks = (p.rows + 63) / 64;
                    const mat_bytes = chunks * p.values * 64 * 128 * 4;
                    const m_bytes = chunks * p.values * 64 * 64 * 4;
                    const wy_w_ptr = ys_ptr + p.rows * p.values * 128 * 4;
                    const wy_u0_ptr = wy_w_ptr + mat_bytes;
                    const wy_kt_ptr = wy_u0_ptr + mat_bytes;
                    const wy_qt_ptr = wy_kt_ptr + mat_bytes;
                    const wy_m_ptr = wy_qt_ptr + mat_bytes;
                    const wy_gend_ptr = wy_m_ptr + m_bytes;
                    {
                        var a: C.Args = .{};
                        a.add(work_ptr);
                        a.add(wy_w_ptr);
                        a.add(wy_u0_ptr);
                        a.add(wy_kt_ptr);
                        a.add(wy_qt_ptr);
                        a.add(wy_m_ptr);
                        a.add(wy_gend_ptr);
                        a.add(@as(c_int, @intCast(p.rows)));
                        a.add(@as(c_int, @intCast(p.values)));
                        try C.launch.launch(g.gdn_wy_prep_fn.?, .{ .grid = .{ .x = @intCast(p.values), .y = @intCast(chunks) }, .block = .{ .x = 256 } }, g.backend.stream, &a);
                    }
                    {
                        var a: C.Args = .{};
                        a.add(wy_w_ptr);
                        a.add(wy_u0_ptr);
                        a.add(wy_kt_ptr);
                        a.add(wy_qt_ptr);
                        a.add(wy_m_ptr);
                        a.add(wy_gend_ptr);
                        a.add(@as(u64, @intCast(ranges[3].address)));
                        a.add(ys_ptr);
                        a.add(@as(u64, @intCast(ranges[9].address)));
                        a.add(@as(c_int, @intCast(p.rows)));
                        a.add(@as(c_int, @intCast(p.values)));
                        try C.launch.launch(g.gdn_wy_recur_fn.?, .{ .grid = .{ .x = @intCast(p.values), .y = 8 }, .block = .{ .x = 128 } }, g.backend.stream, &a);
                    }
                } else {
                    var a: C.Args = .{};
                    a.add(work_ptr);
                    a.add(@as(u64, @intCast(ranges[3].address)));
                    a.add(ys_ptr);
                    a.add(@as(u64, @intCast(ranges[9].address)));
                    a.add(@as(c_int, @intCast(p.rows)));
                    a.add(@as(c_int, @intCast(p.values)));
                    try C.launch.launch(g.gdn_recur_chunk_fn.?, .{ .grid = .{ .x = @intCast(p.values), .y = 8 }, .block = .{ .x = 128 } }, g.backend.stream, &a);
                }
                {
                    var a: C.Args = .{};
                    a.add(@as(u64, @intCast(ranges[0].address)));
                    a.add(ys_ptr);
                    a.add(@as(u64, @intCast(ranges[6].address)));
                    a.add(p.eps);
                    a.add(@as(u64, @intCast(ranges[7].address)));
                    a.add(@as(u64, @intCast(ranges[8].address)));
                    a.add(@as(c_int, @intCast(p.rows)));
                    a.add(@as(c_int, @intCast(p.keys)));
                    a.add(@as(c_int, @intCast(p.values)));
                    a.add(@as(c_int, @backingInt(p.gate)));
                    a.add(@as(c_int, p.weight_flags));
                    try C.launch.launch(g.gdn_post_chunk_fn.?, .{ .grid = .{ .x = @intCast(p.values), .y = @intCast(p.rows) }, .block = .{ .x = 128 } }, g.backend.stream, &a);
                }
            } else {
                try g.gdn.?.encode(g.backend.stream, p, ranges);
            }
            const dest = try state.rowSpan(l.conv);
            if (state.final_only) {
                try @import("cuda_gdn.zig").saveConvFinal(g.backend, p, dest, .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() }, cs);
            } else if (g.save_conv_fn) |sc_fn| {
                const z = try @import("cuda_gdn.zig").sizes(p);
                const width_bytes = z.conv_state / 3;
                if (width_bytes % 16 == 0) {
                    const proj_stride = z.projection / p.rows;
                    const dst_stride = if (p.row_stride == 0) z.conv_state else p.row_stride;
                    const total = p.rows * 3 * (width_bytes / 16);
                    var args: C.Args = .{};
                    args.add(try dest.buffer.at(dest.offset));
                    args.add(@as(u64, @intCast(dst_stride)));
                    args.add(try x.buffer.at(x.offset));
                    args.add(@as(u64, @intCast(proj_stride)));
                    args.add(try cs.buffer.at(cs.offset));
                    args.add(@as(i32, @intCast(width_bytes)));
                    args.add(@as(i32, @intCast(p.rows)));
                    try g.launchPdl(sc_fn, .{ .grid = .{ .x = @intCast((total + 255) / 256) }, .block = .{ .x = 256 } }, &args);
                } else {
                    try @import("cuda_gdn.zig").saveConv(g.backend, p, dest, .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() }, cs);
                }
            } else {
                try @import("cuda_gdn.zig").saveConv(g.backend, p, dest, .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() }, cs);
            }
            if (g.trace != null) for (0..x.rows) |r| {
                const conv = try state.row(r, l.conv);
                const recurrent = try state.row(r, l.recurrent);
                try g.note(layer, "linear_attn", "conv_tail", conv, 1, conv.len / 2, .bf16, r);
                try g.note(layer, "linear_attn", "recurrent", recurrent, 1, recurrent.len / 4, .f32, r);
            };
        }
        pub fn deltaBatch(g: *Self, w: Model.Linear, segments: anytype, layer: usize, x: Tensor, y: Tensor, sums: Tensor) !bool {
            if (g.trace != null) return false;
            const f = g.gdn_batch_fn orelse return false;
            if (segments.len == 0 or segments.len > 16) return false;
            for (segments) |seg| if (seg.tokens.len != 1) return false;
            const BatchPtrs = extern struct {
                cs_in: [16]u64 = @splat(0),
                cs_out: [16]u64 = @splat(0),
                s_in: [16]u64 = @splat(0),
                s_out: [16]u64 = @splat(0),
            };
            var ptrs: BatchPtrs = .{};
            for (segments, 0..) |seg, i| {
                const l = seg.state.layout.layers[layer];
                const cs_i = try seg.state.current(l.conv);
                const cs_o = try seg.state.row(0, l.conv);
                const s_i = try seg.state.current(l.recurrent);
                const s_o = try seg.state.row(0, l.recurrent);
                ptrs.cs_in[i] = try cs_i.buffer.at(cs_i.offset);
                ptrs.cs_out[i] = try cs_o.buffer.at(cs_o.offset);
                ptrs.s_in[i] = try s_i.buffer.at(s_i.offset);
                ptrs.s_out[i] = try s_o.buffer.at(s_o.offset);
            }
            const wf = @import("cuda_gdn.zig").weightFlags(w.conv_bf16, w.norm.mid_bf16);
            var args: C.Args = .{};
            args.add(try x.buffer.at(x.offset));
            args.add(w.conv.ptr);
            args.add(w.alog.ptr);
            args.add(w.dt.ptr);
            args.add(w.norm.buffer.ptr);
            args.add(g.c.eps);
            args.add(try y.buffer.at(y.offset));
            args.add(try sums.buffer.at(sums.offset));
            args.add(@as(c_int, @intCast(g.c.key_heads)));
            args.add(@as(c_int, @intCast(g.c.value_heads)));
            args.add(@as(c_int, @intFromBool(g.c.gate == .sigmoid)));
            args.add(@as(c_int, wf));
            args.add(ptrs);
            const use_1024 = segments.len <= 4 and g.gdn_batch_1024_fn != null;
            const fn_use = if (use_1024) g.gdn_batch_1024_fn.? else f;
            const blk_x: u32 = if (use_1024) 1024 else 256;
            try g.launchPdl(fn_use, .{ .grid = .{ .x = @intCast(g.c.value_heads), .y = @intCast(segments.len) }, .block = .{ .x = blk_x } }, &args);
            return true;
        }
        fn stateView(v: anytype) Tensor {
            return .{ .buffer = v.buffer, .offset = v.offset, .rows = 1, .width = (v.len + 3) / 4, .kind = .f32 };
        }
        pub fn indexedBatch(g: *Self, scratch: *Scratch, w: Model.Indexed, segments: anytype, layer: usize, x: Tensor, y: Tensor) !bool {
            if (!g.fast_bf16 or g.trace != null) return false;
            const attn = g.attention orelse return false;
            if (attn.fl == null) return false;
            if (segments.len < 2 or segments.len > lanes_max or x.rows > 128) return false;
            if (g.c.index_heads != 4 or g.c.index_dim != 128) return false;
            var problem: cfg.Problem = .{};
            const geometry = try @import("cuda_attention.zig").Geometry.of(g.c, &problem);
            var max_rows: usize = 0;
            const cap = segments[0].state.layout.capacity;
            for (segments) |seg| {
                if (seg.state.layout.capacity != cap) return false;
                if (seg.tokens.len == 0 or seg.tokens.len > 16) return false;
                max_rows = @max(max_rows, seg.tokens.len);
            }
            if (!g.graph_capturing) {
                try g.stageLanesTab(segments);
            }
            const tab_buf = g.lanes_tab orelse return false;
            const ai = g.qsa_index[layer];
            const lp_ptr = tab_buf.ptr + ai * lanes_max * 4 * 8;
            const li_ptr = tab_buf.ptr + g.qsa_count * lanes_max * 4 * 8;
            const p: @import("cuda_attention.zig").Call = .{ .rows = x.rows, .start = 0, .capacity = cap, .eps = g.c.eps, .gate = false };
            const z = try @import("cuda_attention.zig").sizes(geometry, p);
            const mark = scratch.used;
            defer scratch.rewind(mark) catch unreachable;
            const q_span = try scratch.take(1, (z.bytes[7] + 3) / 4, .f32);
            const iq_span = try scratch.take(1, (z.bytes[10] + 3) / 4, .f32);
            const sc_span = try scratch.take(1, (z.bytes[13] + 3) / 4, .f32);
            const ids_span = try scratch.take(1, (z.bytes[14] + 3) / 4, .f32);
            const nkr_span = try scratch.take(1, (z.bytes[15] + 3) / 4, .f32);
            const spr_span = try scratch.take(1, (z.bytes[16] + 3) / 4, .f32);
            const po_span = try scratch.take(1, (z.bytes[17] + 3) / 4, .f32);
            const pm_span = try scratch.take(1, (z.bytes[18] + 3) / 4, .f32);
            const pl_span = try scratch.take(1, (z.bytes[19] + 3) / 4, .f32);
            const ao_span = try scratch.take(1, (z.bytes[20] + 3) / 4, .f32);
            try attn.encodeLanes(
                g.backend.stream,
                geometry,
                x.rows,
                segments.len,
                max_rows,
                cap,
                g.c.eps,
                lp_ptr,
                li_ptr,
                try x.buffer.at(x.offset),
                w.qn.buffer.ptr,
                w.kn.buffer.ptr,
                w.iqn.buffer.ptr,
                w.ikn.buffer.ptr,
                g.rope.?.ptr,
                try q_span.buffer.at(q_span.offset),
                try iq_span.buffer.at(iq_span.offset),
                try sc_span.buffer.at(sc_span.offset),
                try ids_span.buffer.at(ids_span.offset),
                try nkr_span.buffer.at(nkr_span.offset),
                try spr_span.buffer.at(spr_span.offset),
                try po_span.buffer.at(po_span.offset),
                try pm_span.buffer.at(pm_span.offset),
                try pl_span.buffer.at(pl_span.offset),
                try ao_span.buffer.at(ao_span.offset),
            );
            try g.pointwise.?.encode(
                g.backend.stream,
                .{ .rows = @intCast(x.rows), .hidden = @intCast(y.width), .streams = 1, .op = .output_gate, .round_mid = g.rounding, .gate_stride = @intCast(x.width), .gate_dim = 256 },
                .{ .{ .buffer = &ao_span.buffer, .offset = ao_span.offset, .len = try ao_span.bytes() }, try view(Pointwise.View, &x), raw(Pointwise.View, &w.qn.buffer), try view(Pointwise.View, &y) },
            );
            return true;
        }
        pub fn indexed(g: *Self, scratch: *Scratch, w: Model.Indexed, state: anytype, layer: usize, x: Tensor, y: Tensor) !void {
            return g.indexedImpl(scratch, w, state, layer, x, y, null);
        }
        pub fn indexedAt(g: *Self, scratch: *Scratch, w: Model.Indexed, state: anytype, layer: usize, x: Tensor, y: Tensor, seg_idx: usize) !void {
            return g.indexedImpl(scratch, w, state, layer, x, y, seg_idx);
        }
        fn indexedImpl(g: *Self, scratch: *Scratch, w: Model.Indexed, state: anytype, layer: usize, x: Tensor, y: Tensor, seg_idx: ?usize) !void {
            var problem: cfg.Problem = .{};
            const geometry = try @import("cuda_attention.zig").Geometry.of(g.c, &problem);
            const p: @import("cuda_attention.zig").Call = .{ .rows = x.rows, .start = state.base_pos, .capacity = state.layout.capacity, .eps = g.c.eps, .gate = false };
            const z = try @import("cuda_attention.zig").sizes(geometry, p);
            const l = state.layout.layers[layer];
            const mark = scratch.used;
            defer scratch.rewind(mark) catch unreachable;
            var buffers: [23]C.DeviceBuffer = undefined;
            var views: [23]Attention.View = undefined;
            const use_graph_pos = g.graph_capturing and seg_idx != null and seg_idx.? < 16 and g.graph_pos != null;
            for ([_]usize{ 1, 7, 10, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22 }) |i| {
                if (i == 1 and use_graph_pos) {
                    buffers[1] = g.graph_pos.?;
                    views[1] = .{ .buffer = &buffers[1], .offset = seg_idx.? * 16, .len = 4 };
                    continue;
                }
                const span = try scratch.take(1, (z.bytes[i] + 3) / 4, .f32);
                buffers[i] = span.buffer;
                views[i] = .{ .buffer = &buffers[i], .offset = span.offset, .len = try span.bytes() };
            }
            buffers[0] = x.buffer;
            views[0] = try view(Attention.View, &x);
            buffers[2] = w.qn.buffer;
            buffers[3] = w.kn.buffer;
            buffers[4] = w.iqn.buffer;
            buffers[5] = w.ikn.buffer;
            buffers[6] = g.rope.?;
            for (2..7) |i| views[i] = raw(Attention.View, &buffers[i]);
            const kv = [_]@import("state.zig").State(B).View{ try state.kv(l.key), try state.kv(l.value), try state.kv(l.index), try state.kv(l.pooled) };
            for (kv, [_]usize{ 8, 9, 11, 12 }) |span, i| {
                buffers[i] = span.buffer;
                views[i] = .{ .buffer = &buffers[i], .offset = span.offset, .len = span.len };
            }
            if (!use_graph_pos) {
                const start: i32 = @intCast(state.base_pos);
                try g.backend.driver.check(g.backend.driver.api.cuMemsetD32Async(try buffers[1].at(views[1].offset), @bitCast(start), 1, g.backend.stream.handle), "qwen4 attn pos");
            }
            try g.attention.?.encode(g.backend.stream, geometry, p, views);
            if (g.trace != null) {
                try g.note(layer, "self_attn", "rotary_frequencies", views[6], 1, @max(@as(usize, 1), g.c.rotary / 2), .f32, 0);
                try g.note(layer, "self_attn", "position_base", views[1], 1, 1, .i32, 0);
                try g.note(layer, "self_attn", "query", views[7], x.rows, g.c.heads * 256, .bf16, 0);
                var key = views[8];
                key.offset += state.base_pos * g.c.kv_heads * 256 * 2;
                try g.note(layer, "self_attn", "key", key, x.rows, g.c.kv_heads * 256, .bf16, 0);
                var value = views[9];
                value.offset += state.base_pos * g.c.kv_heads * 256 * 2;
                try g.note(layer, "self_attn", "value", value, x.rows, g.c.kv_heads * 256, .bf16, 0);
                try g.note(layer, "self_attn", "index_query", views[10], x.rows, g.c.index_heads * g.c.index_dim, .bf16, 0);
                const plan = try @import("attention_plan.zig").Plan.init(geometry, p);
                for (0..plan.pool_count) |i| {
                    var pooled = views[12];
                    pooled.offset += (plan.first_pool + i) * g.c.index_dim * 2;
                    try g.note(layer, "self_attn", "pooled", pooled, 1, g.c.index_dim, .bf16, (plan.first_pool + i + 1) * g.c.index_ratio - 1);
                }
                for (0..x.rows) |r| if (plan.complete[r] > 0) {
                    var scores = views[13];
                    scores.offset += r * z.score_stride * 4;
                    try g.note(layer, "self_attn", "scores", scores, 1, @intCast(plan.complete[r]), .f32, r);
                };
                try g.note(layer, "self_attn", "parts_output", views[17], x.rows, g.c.heads * z.chunks * 256, .f32, 0);
                try g.note(layer, "self_attn", "parts_max", views[18], x.rows, g.c.heads * z.chunks, .f32, 0);
                try g.note(layer, "self_attn", "parts_denominator", views[19], x.rows, g.c.heads * z.chunks, .f32, 0);
                try g.note(layer, "self_attn", "attention", views[20], x.rows, y.width, .bf16, 0);
            }
            try g.pointwise.?.encode(g.backend.stream, .{ .rows = @intCast(x.rows), .hidden = @intCast(y.width), .streams = 1, .op = .output_gate, .round_mid = g.rounding, .gate_stride = @intCast(x.width), .gate_dim = 256 }, .{ .{ .buffer = views[20].buffer, .offset = views[20].offset, .len = views[20].len }, try view(Pointwise.View, &x), raw(Pointwise.View, &w.qn.buffer), try view(Pointwise.View, &y) });
        }
        pub fn ple(g: *Self, scratch: *Scratch, w: Model.Ple, state: anytype, layer: usize, projections: Tensor, h: Tensor, gated: Tensor, normed: Tensor, cin: Tensor) !void {
            const l = state.layout.layers[layer];
            const tail = try state.current(l.ple);
            const kept = try state.rowSpan(l.ple);
            const sums = try scratch.take(h.rows, g.c.streams, .f32);
            const buffers = [_]C.DeviceBuffer{ projections.buffer, h.buffer, w.key_norm.buffer, w.query_norm.buffer, w.conv_norm.buffer, gated.buffer, normed.buffer, sums.buffer, w.conv, tail.buffer, cin.buffer, kept.buffer };
            var views: [12]Ple.View = undefined;
            for (&views, &buffers) |*v, *b| v.* = raw(Ple.View, b);
            views[0] = try view(Ple.View, &projections);
            views[1] = try view(Ple.View, &h);
            views[5] = try view(Ple.View, &gated);
            views[6] = try view(Ple.View, &normed);
            views[7] = try view(Ple.View, &sums);
            views[10] = try view(Ple.View, &cin);
            views[9] = .{ .buffer = &buffers[9], .offset = tail.offset, .len = tail.len };
            views[11] = .{ .buffer = &buffers[11], .offset = kept.offset, .len = kept.len };
            try g.lexical.?.encode(g.backend, h.rows, views, if (state.final_only) 0 else state.layout.state_bytes);
        }
    };
}
