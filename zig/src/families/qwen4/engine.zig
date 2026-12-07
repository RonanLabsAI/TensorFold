//! The native forward owner borrows one backend; the shared lane core decides scheduling and accepted prefixes.
const std = @import("std");
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const graph = @import("graph.zig");
pub fn Engine(comptime G: type) type {
    const B = G.Storage;
    const Placed = @import("device_weights.zig").Placed(B);
    const Model = @import("model.zig").Model(B);
    const Scratch = @import("arena.zig").Arena(B);
    const State = @import("state.zig").State(B);
    const Batch = @import("batch_state.zig").Batch(State);
    return struct {
        const Self = @This();
        pub const Storage = B;
        pub const Gpu = G;
        pub const Segment = Batch.Segment;
        pub const Tensor = Scratch.Tensor;
        pub const MtpLayout = struct {
            key_off: usize,
            key_len: usize,
            val_off: usize,
            val_len: usize,
            idx_off: usize,
            idx_len: usize,
            pool_off: usize,
            pool_len: usize,
            hid_off: usize,
            hid_len: usize,
            last_off: usize,
            last_len: usize,
            out_off: usize,
            out_len: usize,
            total: usize,
            fn a16(v: usize) usize {
                return std.mem.alignForward(usize, v, 16);
            }
            pub fn of(c: *const cfg.Config, capacity: usize, window: usize) MtpLayout {
                const key_len = capacity * c.kv_heads * c.head_dim * 2;
                const val_len = key_len;
                const idx_len = capacity * c.index_dim * 2;
                const pool_len = @max(@as(usize, 16), (capacity / c.index_ratio) * c.index_dim * 2);
                const hid_len = window * c.wide() * 2;
                const last_len = c.wide() * 2;
                const out_len = c.wide() * 2;
                const key_off: usize = 0;
                const val_off = a16(key_off + key_len);
                const idx_off = a16(val_off + val_len);
                const pool_off = a16(idx_off + idx_len);
                const hid_off = a16(pool_off + pool_len);
                const last_off = a16(hid_off + hid_len);
                const out_off = a16(last_off + last_len);
                return .{
                    .key_off = key_off,
                    .key_len = key_len,
                    .val_off = val_off,
                    .val_len = val_len,
                    .idx_off = idx_off,
                    .idx_len = idx_len,
                    .pool_off = pool_off,
                    .pool_len = pool_len,
                    .hid_off = hid_off,
                    .hid_len = hid_len,
                    .last_off = last_off,
                    .last_len = last_len,
                    .out_off = out_off,
                    .out_len = out_len,
                    .total = a16(out_off + out_len),
                };
            }
        };
        pub const Slot = struct {
            state: State,
            last: B.Buffer,
            mtp_kv: ?B.Buffer = null,
            mtp_len: usize = 0,
            mtp_drafted: usize = 0,
            mtp_ready: bool = false,
            held_drafts: [16]u32 = @splat(0),
            held_count: usize = 0,
            leased: bool = false,
            has_logits: bool = false,
        };
        const Stage = enum { empty, text, config, reader, weights, model, gpu, scratch, slots };
        a: std.mem.Allocator,
        backend: *B,
        o: admission.Options,
        stage: Stage = .empty,
        config_text: []u8 = undefined,
        c: cfg.Config = undefined,
        reader: @import("reader.zig").Reader = undefined,
        weights: Placed = undefined,
        model: Model = undefined,
        gpu: G = undefined,
        trace: ?@import("node_trace.zig").Sink(B) = null,
        scratch: Scratch = undefined,
        plan: admission.Plan = undefined,
        mtp_layout: ?MtpLayout = null,
        slots: []Slot = undefined,
        created: usize = 0,
        failed: std.atomic.Value(bool) = .init(false),
        pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, b: *B, o: admission.Options, p: *cfg.Problem, loader: anytype) !*Self {
            // A supplied backend may not transfer pending work into a new engine's cold teardown path.
            try b.drain();
            const e = try a.create(Self);
            e.* = .{ .a = a, .backend = b, .o = o };
            errdefer {
                e.drop();
                a.destroy(e);
            }
            const path = try std.fs.path.join(a, &.{ dir, "config.json" });
            defer a.free(path);
            e.config_text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 24));
            e.stage = .text;
            if (o.config_digest) |expected| {
                var actual: [32]u8 = undefined;
                std.crypto.hash.sha2.Sha256.hash(e.config_text, &actual, .{});
                if (!std.mem.eql(u8, &expected, &actual)) return p.reject("config.json changed during admission");
            }
            e.c = try cfg.parse(a, e.config_text, p);
            e.stage = .config;
            _ = try admission.check(&e.c, G.kind, p);
            const use_tfp6 = if (@hasDecl(G, "usesTfp6")) e.c.experts > 0 and G.usesTfp6(a, io, dir) else false;
            // A named packed shard must fail before opening the dense checkpoint.
            const packed_expert_bytes: ?usize = if (use_tfp6) blk: {
                if (!@hasDecl(G, "tfp6Bytes")) return error.Qwen4RoutedLayer;
                break :blk try G.tfp6Bytes(a, io, dir, &e.c, try admission.maxBatchRows(o), p);
            } else null;
            e.reader = try @import("reader.zig").Reader.openLayout(a, io, dir, &e.c, if (use_tfp6) .tfp6 else .safetensors, p);
            e.stage = .reader;
            const bytes = try Placed.measure(a, &e.reader, &e.c, p);
            const use_st_experts = e.c.experts > 0 and !use_tfp6 and e.reader.stats.routed != .external;
            const expert_bytes = packed_expert_bytes orelse if (use_st_experts) blk: {
                if (!@hasDecl(G, "safetensorsExpertsBytes")) return error.Qwen4RoutedLayer;
                break :blk try G.safetensorsExpertsBytes(&e.c, e.reader.stats.routed, try admission.maxBatchRowsFor(G.kind, o), e.reader.stats.has_mtp);
            } else try @import("moe_quant.zig").bytes(a, io, dir, &e.c, p);
            const total = try std.math.add(usize, bytes, expert_bytes);
            e.plan = if (@hasDecl(G, "planFor"))
                try G.planFor(b, &e.c, total, o, p)
            else
                try admission.Plan.make(&e.c, G.kind, total, o, p);
            e.weights = try Placed.open(a, b, &e.reader, &e.c, e.plan.weights, p);
            e.stage = .weights;
            e.model = try Model.init(a, &e.weights, p);
            e.stage = .model;
            if (G.kind == .cuda and !use_st_experts) @import("load_cache.zig").release(&e.reader.checkpoint, &e.model);
            e.gpu = try loader.load(a, b, &e.c, p);
            e.stage = .gpu;
            if (comptime @hasDecl(G, "loadGpuEmbed")) e.gpu.loadGpuEmbed(&e.weights, &e.model, p);
            if (comptime @hasDecl(G, "loadFusedWeights")) e.gpu.loadFusedWeights(&e.model);
            if (e.c.experts > 0) {
                if (use_st_experts) {
                    if (!@hasDecl(G, "loadSafetensorsExperts")) return error.Qwen4RoutedLayer;
                    try e.gpu.loadSafetensorsExperts(a, &e.reader, e.plan.rows, p);
                    if (G.kind == .cuda) @import("load_cache.zig").release(&e.reader.checkpoint, &e.model);
                } else if (use_tfp6) {
                    if (!@hasDecl(G, "loadTfp6")) return error.Qwen4RoutedLayer;
                    try e.gpu.loadTfp6(a, io, dir, e.plan.rows, expert_bytes, p);
                } else if (@hasDecl(G, "loadExperts")) {
                    try e.gpu.loadExperts(a, io, dir, e.plan.rows, p);
                } else return error.Qwen4RoutedLayer;
            }
            // A backend may round an allocation up to its word (Vulkan: 4 bytes); the budget allows that, nothing more.
            e.scratch = try Scratch.open(b, e.plan.scratch, std.mem.alignForward(u64, e.plan.scratch, 16));
            e.stage = .scratch;
            if (e.model.mtp != null) e.mtp_layout = MtpLayout.of(&e.c, o.capacity, @max(o.window, e.plan.rows));
            e.slots = try a.alloc(Slot, o.streams);
            e.stage = .slots;
            for (e.slots) |*slot| {
                var state = try State.open(a, b, &e.c, o.capacity, o.window, e.plan.state);
                const last = b.allocate(e.plan.last_logits) catch |err| {
                    state.deinitDrained();
                    return err;
                };
                const mtp_kv: ?B.Buffer = if (e.mtp_layout) |ml| b.allocate(ml.total) catch |err| {
                    b.release(last);
                    state.deinitDrained();
                    return err;
                } else null;
                slot.* = .{ .state = state, .last = last, .mtp_kv = mtp_kv };
                e.created += 1;
            }
            return e;
        }
        fn atLeast(e: *const Self, stage: Stage) bool {
            return @backingInt(e.stage) >= @backingInt(stage);
        }
        /// Cold construction queues no inference; normal teardown proves completion before entering here.
        fn drop(e: *Self) void {
            if (e.stage == .slots) {
                for (e.slots[0..e.created]) |*slot| {
                    if (slot.mtp_kv) |mkv| e.backend.release(mkv);
                    e.backend.release(slot.last);
                    slot.state.deinitDrained();
                }
                e.a.free(e.slots);
            }
            if (e.atLeast(.scratch)) e.backend.release(e.scratch.buffer);
            if (e.atLeast(.gpu)) e.gpu.deinitDrained();
            if (e.atLeast(.model)) e.model.deinit();
            if (e.atLeast(.weights)) e.weights.deinitDrained();
            if (e.atLeast(.reader)) e.reader.close();
            if (e.atLeast(.config)) e.c.deinit();
            if (e.atLeast(.text)) e.a.free(e.config_text);
        }
        pub fn healthy(e: *const Self) bool {
            return !e.failed.load(.acquire);
        }
        pub fn fail(e: *Self) void {
            e.failed.store(true, .release);
        }
        pub fn close(e: *Self) !void {
            try e.backend.drain();
            const a = e.a;
            e.drop();
            a.destroy(e);
        }
        pub fn lease(e: *Self) !*Slot {
            if (!e.healthy()) return error.Qwen4EngineFailed;
            for (e.slots) |*slot| if (!slot.leased) {
                slot.leased = true;
                slot.has_logits = false;
                slot.mtp_len = 0;
                slot.mtp_drafted = 0;
                slot.mtp_ready = false;
                slot.held_count = 0;
                slot.state.reset() catch |err| {
                    e.fail();
                    return err;
                };
                return slot;
            };
            return error.Qwen4NoStreamSlot;
        }
        pub const slotOf = own;
        fn own(e: *Self, state: *State) !*Slot {
            for (e.slots) |*slot| if (&slot.state == state and slot.leased) return slot;
            return error.Qwen4ForeignStream;
        }
        fn slotIndex(e: *Self, state: *State) !usize {
            for (e.slots, 0..) |*slot, i| if (&slot.state == state and slot.leased) return i;
            return error.Qwen4ForeignStream;
        }
        fn preloadDecode(
            e: *Self,
            ops: *@import("gpu_ops.zig").Ops(G),
            items: []const Segment,
            tokens: []const u32,
        ) !struct { h: Tensor, ple: ?Tensor } {
            try e.gpu.decodeGraphEnsureBuffers(&e.c);
            try e.scratch.rewind(0);
            const h = try e.scratch.take(tokens.len, e.c.wide(), .bf16);
            if (comptime @hasDecl(G, "hasGpuEmbed")) {
                if (e.gpu.hasGpuEmbed()) {
                    try e.gpu.embedTokens(tokens, h, e.c.streams);
                } else {
                    const buf = try e.a.alloc(u16, tokens.len * e.c.wide());
                    defer e.a.free(buf);
                    for (tokens, 0..) |token, r| {
                        const dst0 = buf[r * e.c.wide() ..][0..e.c.hidden];
                        try e.model.weights.lookup(e.model.embedding, token, dst0, ops.problem);
                        for (1..e.c.streams) |s| @memcpy(buf[r * e.c.wide() + s * e.c.hidden ..][0..e.c.hidden], dst0);
                    }
                    try e.backend.write(h.buffer, h.offset, std.mem.sliceAsBytes(buf));
                }
            } else {
                const buf = try e.a.alloc(u16, tokens.len * e.c.wide());
                defer e.a.free(buf);
                for (tokens, 0..) |token, r| {
                    const dst0 = buf[r * e.c.wide() ..][0..e.c.hidden];
                    try e.model.weights.lookup(e.model.embedding, token, dst0, ops.problem);
                    for (1..e.c.streams) |s| @memcpy(buf[r * e.c.wide() + s * e.c.hidden ..][0..e.c.hidden], dst0);
                }
                try e.backend.write(h.buffer, h.offset, std.mem.sliceAsBytes(buf));
            }
            var ple_tensor: ?Tensor = null;
            if (e.c.ple_count == 1) {
                var ple_layer: ?usize = null;
                for (0..e.c.layers) |li| if (e.c.ple[li]) {
                    ple_layer = li;
                    break;
                };
                if (ple_layer) |li| {
                    const w = e.model.layers[li].ple orelse return error.Qwen4PleMissing;
                    const pt = e.gpu.decodeGraphPleTensor(tokens.len, e.c.ple_dim) orelse return error.Qwen4StateRange;
                    const pbuf = try e.a.alloc(u16, tokens.len * e.c.ple_dim);
                    defer e.a.free(pbuf);
                    var p_off: usize = 0;
                    for (items) |item| {
                        try ops.fillLexicalRows(w, item.state.history(), item.tokens, pbuf[p_off * e.c.ple_dim ..][0 .. item.tokens.len * e.c.ple_dim]);
                        p_off += item.tokens.len;
                    }
                    try e.backend.write(pt.buffer, 0, std.mem.sliceAsBytes(pbuf));
                    ple_tensor = pt;
                }
            }
            var positions: [16]i32 = undefined;
            for (items, 0..) |item, i| positions[i] = @intCast(item.state.pos);
            try e.gpu.decodeGraphWritePos(positions[0..items.len]);
            if (comptime @hasDecl(G, "stageLanesTab")) {
                if (items.len >= 2) try e.gpu.stageLanesTab(items);
            }
            return .{ .h = h, .ple = ple_tensor };
        }
        fn saveSlotOutputs(e: *Self, items: []const Segment, logits: Tensor, pre_readout: ?Tensor) !void {
            var row_off: usize = 0;
            for (items) |item| {
                const slot = try e.own(item.state);
                const n = item.tokens.len;
                const last_row = row_off + n - 1;
                try e.backend.copy(slot.last, 0, logits.buffer, logits.offset + last_row * e.c.vocab * 2, e.plan.last_logits);
                if (items.len == 1) {
                    if (e.mtp_layout) |ml| {
                        if (slot.mtp_kv) |mkv| {
                            if (pre_readout) |pr| {
                                try e.backend.copy(mkv, ml.hid_off, pr.buffer, pr.offset + row_off * e.c.wide() * 2, n * e.c.wide() * 2);
                            }
                        }
                    }
                }
                row_off += n;
            }
        }
        /// The callback queues draws of all verification rows before scratch can serve another shared round.
        pub fn forward(e: *Self, items: []const Segment, after: anytype, p: *cfg.Problem) !void {
            if (!e.healthy()) return error.Qwen4EngineFailed;
            var batch: Batch = .{ .items = items };
            const count = try batch.count();
            if (count > e.plan.rows) return error.Qwen4BatchRows;
            for (items) |item| {
                _ = try e.own(item.state);
                try item.state.canBegin(item.tokens.len);
                for (item.tokens) |token| if (token >= e.c.vocab) return error.TokenOutOfRange;
            }
            const tokens = try e.a.alloc(u32, count);
            defer e.a.free(tokens);
            var off: usize = 0;
            for (items) |item| {
                @memcpy(tokens[off..][0..item.tokens.len], item.tokens);
                off += item.tokens.len;
            }
            var ls: [cfg.max_layers]graph.Layer = undefined;
            const geometry = try graph.geometry(&e.c, try graph.layers(&e.c, &ls));
            e.gpu.begin() catch |err| {
                e.fail();
                return err;
            };
            errdefer {
                if (comptime @hasDecl(G, "decodeGraphAbortCapture")) e.gpu.decodeGraphAbortCapture();
                e.fail();
                batch.poison();
                for (items) |item| item.state.base_valid = false;
                e.gpu.discard();
            }
            var ops: @import("gpu_ops.zig").Ops(G) = .{ .gpu = &e.gpu, .model = &e.model, .scratch = &e.scratch, .host = e.a, .problem = p, .trace = e.trace };
            if (comptime @hasDecl(G, "decodeGraphReady")) {
                const graph_eligible = e.trace == null and items.len >= 1 and items.len <= 16 and count <= 16 and (count == items.len or items.len == 1) and e.slots.len <= 256 and e.gpu.decodeGraphReady(&e.c);
                if (graph_eligible) {
                    var key: G.GraphKey = .{ .count = @intCast(items.len) };
                    for (items, 0..) |item, i| {
                        key.slots[i] = @intCast(try e.slotIndex(item.state));
                        key.cur_slots[i] = @intCast(item.state.current_slot);
                        key.rows[i] = @intCast(item.tokens.len);
                    }
                    const cached = e.gpu.decodeGraphHas(key);
                    const do_capture = !cached and e.gpu.decodeGraphShouldCapture(key);
                    if (cached or do_capture) {
                        const pre = try e.preloadDecode(&ops, items, tokens);
                        try batch.begin();
                        if (cached) {
                            const hit = (try e.gpu.decodeGraphReplay(key)).?;
                            for (items) |item| {
                                for (0..e.c.layers) |li| try item.state.captured(li);
                                try item.state.advanced(item.tokens);
                            }
                            e.scratch.used = hit.scratch_used;
                            try after.encode(&e.gpu, hit.logits, items);
                            try e.gpu.submit();
                            for (items) |item| (try e.own(item.state)).has_logits = true;
                            return;
                        }
                        if (e.gpu.decodeGraphBeginCapture()) |_| {
                            ops.preloaded_embed = pre.h;
                            ops.preloaded_ple = pre.ple;
                            const logits = try graph.forward(&ops, geometry, &batch, tokens);
                            try e.saveSlotOutputs(items, logits, ops.pre_readout);
                            if (try e.gpu.decodeGraphEndCaptureAndLaunch(key, logits, e.scratch.used)) {
                                try after.encode(&e.gpu, logits, items);
                                try e.gpu.submit();
                                for (items) |item| (try e.own(item.state)).has_logits = true;
                                return;
                            }
                            // Capture failed before execution; restore working phase and run eager below.
                            for (items) |item| {
                                item.state.pos = item.state.base_pos;
                                item.state.recorded = @splat(false);
                                item.state.phase = .working;
                            }
                            ops.preloaded_embed = null;
                            ops.preloaded_ple = null;
                            ops.pre_readout = null;
                            try e.scratch.rewind(0);
                            const eager_logits = try graph.forward(&ops, geometry, &batch, tokens);
                            try e.saveSlotOutputs(items, eager_logits, ops.pre_readout);
                            try after.encode(&e.gpu, eager_logits, items);
                            try e.gpu.submit();
                            for (items) |item| (try e.own(item.state)).has_logits = true;
                            return;
                        } else |_| {
                            // Capture not permitted; run eager reusing already-begun batch.
                            try e.scratch.rewind(0);
                            const eager_logits = try graph.forward(&ops, geometry, &batch, tokens);
                            try e.saveSlotOutputs(items, eager_logits, ops.pre_readout);
                            try after.encode(&e.gpu, eager_logits, items);
                            try e.gpu.submit();
                            for (items) |item| (try e.own(item.state)).has_logits = true;
                            return;
                        }
                    }
                }
            }
            try e.scratch.rewind(0);
            try batch.begin();
            const logits = try graph.forward(&ops, geometry, &batch, tokens);
            try e.saveSlotOutputs(items, logits, ops.pre_readout);
            try after.encode(&e.gpu, logits, items);
            try e.gpu.submit();
            for (items) |item| (try e.own(item.state)).has_logits = true;
        }
        pub fn hasMtp(e: *const Self) bool {
            return e.model.mtp != null and e.mtp_layout != null and @hasDecl(G, "indexedMtp");
        }
        pub fn mtpPrefillChunk(e: *Self, slot: *Slot, prompt: []const u32, start: usize, end: usize, p: *cfg.Problem) !void {
            if (!e.hasMtp()) return;
            const ml = e.mtp_layout.?;
            const mkv = slot.mtp_kv orelse return;
            if (start > 0 and slot.mtp_len + 1 == start) {
                _ = try e.mtpRunRows(slot, mkv, ml.last_off, prompt[start..][0..1], true, false, false, p);
            }
            const head_to = @min(end, prompt.len - 1);
            if (head_to > start) {
                const m = head_to - start;
                _ = try e.mtpRunRows(slot, mkv, ml.hid_off, prompt[start + 1 ..][0..m], true, false, false, p);
            }
            const last_row = end - start - 1;
            try e.backend.copy(mkv, ml.last_off, mkv, ml.hid_off + last_row * e.c.wide() * 2, ml.last_len);
            if (end == prompt.len) slot.mtp_ready = true;
        }
        pub fn mtpRunRows(
            e: *Self,
            slot: *Slot,
            h_buf: B.Buffer,
            h_off: usize,
            tokens: []const u32,
            kv_only: bool,
            score: bool,
            from_out: bool,
            p: *cfg.Problem,
        ) !?Tensor {
            if (comptime !@hasDecl(G, "indexedMtp")) return null;
            const mtp = e.model.mtp orelse return null;
            const ml = e.mtp_layout orelse return null;
            const mkv = slot.mtp_kv orelse return null;
            const m = tokens.len;
            if (m == 0) return null;
            if (slot.mtp_len + m > e.o.capacity) return error.Qwen4StateCapacity;
            try e.gpu.begin();
            const slot_idx = try e.slotIndex(&slot.state);
            const src_kind: u8 = if (from_out) 2 else if (h_off == ml.last_off) 1 else 0;
            const can_graph = m >= 1 and m <= 8 and !kv_only and score and e.trace == null and slot_idx < 16 and e.gpu.decodeGraphReady(&e.c);
            if (can_graph) {
                const key: G.MtpGraphKey = .{ .slot = @intCast(slot_idx), .rows = @intCast(m), .src_kind = src_kind };
                const cached = e.gpu.mtpGraphHas(key);
                const do_capture = !cached and e.gpu.mtpGraphShouldCapture(key);
                if (cached or do_capture) {
                    try e.gpu.mtpGraphEnsureBuffers(&e.c);
                    const emb_t = e.gpu.mtpGraphEmbedTensor(m, e.c.hidden).?;
                    const ebuf = try e.a.alloc(u16, m * e.c.hidden);
                    defer e.a.free(ebuf);
                    for (tokens, 0..) |tok, r| {
                        try e.model.weights.lookup(e.model.embedding, tok, ebuf[r * e.c.hidden ..][0..e.c.hidden], p);
                    }
                    try e.backend.write(emb_t.buffer, 0, std.mem.sliceAsBytes(ebuf));
                    try e.gpu.mtpGraphWritePos(@intCast(slot.mtp_len));
                    if (cached) {
                        const hit = (try e.gpu.mtpGraphReplay(key)).?;
                        e.scratch.used = hit.scratch_used;
                        slot.mtp_len += m;
                        return hit.logits;
                    }
                    if (e.gpu.decodeGraphBeginCapture()) |_| {
                        try e.scratch.rewind(0);
                        const logits = (try e.mtpBodyAtPos(slot, mtp, ml, mkv, h_buf, h_off, emb_t, m, false, true, e.gpu.mtp_graph_pos, 0, p)).?;
                        if (try e.gpu.mtpGraphEndCaptureAndLaunch(key, logits, e.scratch.used)) {
                            slot.mtp_len += m;
                            return logits;
                        }
                    } else |_| {}
                }
            }
            try e.scratch.rewind(0);
            const emb = try e.scratch.take(m, e.c.hidden, .bf16);
            if (comptime @hasDecl(G, "hasGpuEmbed")) {
                if (e.gpu.hasGpuEmbed()) {
                    try e.gpu.embedTokens(tokens, emb, 1);
                } else {
                    const ebuf = try e.a.alloc(u16, m * e.c.hidden);
                    defer e.a.free(ebuf);
                    for (tokens, 0..) |tok, r| {
                        try e.model.weights.lookup(e.model.embedding, tok, ebuf[r * e.c.hidden ..][0..e.c.hidden], p);
                    }
                    try e.backend.write(emb.buffer, emb.offset, std.mem.sliceAsBytes(ebuf));
                }
            } else {
                const ebuf = try e.a.alloc(u16, m * e.c.hidden);
                defer e.a.free(ebuf);
                for (tokens, 0..) |tok, r| {
                    try e.model.weights.lookup(e.model.embedding, tok, ebuf[r * e.c.hidden ..][0..e.c.hidden], p);
                }
                try e.backend.write(emb.buffer, emb.offset, std.mem.sliceAsBytes(ebuf));
            }
            const out = try e.mtpBodyAtPos(slot, mtp, ml, mkv, h_buf, h_off, emb, m, kv_only, score, null, 0, p);
            slot.mtp_len += m;
            return out;
        }
        pub fn mtpDraftChainGpu(
            e: *Self,
            slot: *Slot,
            from_prompt: bool,
            follow: []const u32,
            depth: usize,
            out: []u32,
            p: *cfg.Problem,
        ) !bool {
            if (comptime !@hasDecl(G, "hasGpuMtpChain")) return false;
            if (!e.gpu.hasGpuMtpChain()) return false;
            const mtp = e.model.mtp orelse return false;
            const ml = e.mtp_layout orelse return false;
            const mkv = slot.mtp_kv orelse return false;
            const m = follow.len;
            if (m == 0 or m > 8 or depth == 0 or depth > 8 or out.len < depth) return false;
            if (slot.mtp_len + m + depth - 1 > e.o.capacity) return error.Qwen4StateCapacity;
            const slot_idx = try e.slotIndex(&slot.state);
            if (slot_idx >= 16) return false;
            try e.gpu.begin();
            try e.gpu.mtpChainEnsureBuffers();
            var pos_arr: [8]i32 = undefined;
            pos_arr[0] = @intCast(slot.mtp_len);
            for (1..depth) |j| pos_arr[j] = @intCast(slot.mtp_len + m + j - 1);
            try e.gpu.mtpChainWriteInputs(follow, pos_arr[0..depth]);

            const tbuf = e.gpu.mtp_chain_toks.?;
            const pbuf = e.gpu.mtp_chain_pos.?;
            const h_off0 = if (from_prompt) ml.last_off else ml.hid_off;
            const can_graph = e.trace == null and e.gpu.decodeGraphReady(&e.c);
            const key: G.MtpChainGraphKey = .{
                .slot = @intCast(slot_idx),
                .absorb_rows = @intCast(m),
                .depth = @intCast(depth),
                .from_prompt = from_prompt,
            };
            var executed = false;
            if (can_graph) {
                if (try e.gpu.mtpChainGraphReplay(key)) |su| {
                    e.scratch.used = su;
                    executed = true;
                } else if (e.gpu.mtpChainGraphShouldCapture(key)) {
                    if (e.gpu.decodeGraphBeginCapture()) |_| {
                        try e.mtpChainSteps(slot, mtp, ml, mkv, h_off0, m, depth, tbuf, pbuf, p);
                        if (try e.gpu.mtpChainGraphEndCaptureAndLaunch(key, e.scratch.used)) {
                            executed = true;
                        }
                    } else |_| {}
                }
            }
            if (!executed) {
                try e.mtpChainSteps(slot, mtp, ml, mkv, h_off0, m, depth, tbuf, pbuf, p);
            }
            try e.gpu.mtpChainReadDrafts(out[0..depth]);
            slot.mtp_len += m + depth - 1;
            return true;
        }
        fn mtpChainSteps(
            e: *Self,
            slot: *Slot,
            mtp: Model.Mtp,
            ml: MtpLayout,
            mkv: B.Buffer,
            h_off0: usize,
            m: usize,
            depth: usize,
            tbuf: B.Buffer,
            pbuf: B.Buffer,
            p: *cfg.Problem,
        ) !void {
            // Step 0: absorb follow[0..m] -> draft[0] at tbuf[8]
            try e.scratch.rewind(0);
            const emb0 = try e.scratch.take(m, e.c.hidden, .bf16);
            try e.gpu.embedFromDevIds(tbuf, 0, emb0, m, 1);
            const logits0 = (try e.mtpBodyAtPos(slot, mtp, ml, mkv, mkv, h_off0, emb0, m, false, true, pbuf, 0, p)).?;
            try e.gpu.argmaxBf16(logits0, tbuf, 8 * 4);
            // Steps 1..depth-1: chain draft[j-1] from tbuf[8+j-1] -> draft[j] at tbuf[8+j]
            var j: usize = 1;
            while (j < depth) : (j += 1) {
                try e.scratch.rewind(0);
                const emb_j = try e.scratch.take(1, e.c.hidden, .bf16);
                try e.gpu.embedFromDevIds(tbuf, (8 + j - 1) * 4, emb_j, 1, 1);
                const logits_j = (try e.mtpBodyAtPos(slot, mtp, ml, mkv, mkv, ml.out_off, emb_j, 1, false, true, pbuf, j * 4, p)).?;
                try e.gpu.argmaxBf16(logits_j, tbuf, (8 + j) * 4);
            }
        }
        fn mtpBodyAtPos(
            e: *Self,
            slot: *Slot,
            mtp: Model.Mtp,
            ml: MtpLayout,
            mkv: B.Buffer,
            h_buf: B.Buffer,
            h_off: usize,
            emb: Tensor,
            m: usize,
            kv_only: bool,
            score: bool,
            pos_buf: ?B.Buffer,
            pos_off: usize,
            p: *cfg.Problem,
        ) !?Tensor {
            var ops: @import("gpu_ops.zig").Ops(G) = .{ .gpu = &e.gpu, .model = &e.model, .scratch = &e.scratch, .host = e.a, .problem = p, .trace = null };
            const c = &e.c;
            // 1. Embedding branch: rmsnorm(norm_e) -> fc_e
            const ne = try e.scratch.take(m, c.hidden, .bf16);
            try e.gpu.rmsnorm(mtp.norm_e, emb, ne, c.eps);
            const branch = try ops.project(mtp.fc_e, ne);
            // 2. Hidden branch: rmsnorm_wide(norm_h) -> reshape [m*streams, hidden] -> fc_h
            const h_in: Tensor = .{ .buffer = h_buf, .offset = h_off, .rows = m, .width = c.wide(), .kind = .bf16, .allocation_bytes = m * c.wide() * 2 };
            const nh = try e.scratch.take(m, c.wide(), .bf16);
            try e.gpu.rmsnorm(mtp.norm_h, h_in, nh, c.eps);
            const nh_streams: Tensor = .{ .buffer = nh.buffer, .offset = nh.offset, .rows = m * c.streams, .width = c.hidden, .kind = .bf16, .allocation_bytes = m * c.wide() * 2 };
            const h_fc = try ops.project(mtp.fc_h, nh_streams);
            const h = try e.scratch.take(m, c.wide(), .bf16);
            try e.gpu.mtpAddStreams(branch, h_fc, h);
            // 3. Attention HC + QSA over mtp_kv
            const attn_hc = try mtpHyper(&ops, c, mtp.layer.attention, h, true);
            const w_idx = mtp.layer.mixer.indexed;
            const qkv_in = if (@hasDecl(G, "fusedMtpIndexedMatrix")) blk: {
                if (e.gpu.fusedMtpIndexedMatrix()) |fm| break :blk try ops.project(fm, attn_hc.mixed);
                break :blk try ops.pack(attn_hc.mixed, &.{ w_idx.q, w_idx.k, w_idx.v, w_idx.index });
            } else try ops.pack(attn_hc.mixed, &.{ w_idx.q, w_idx.k, w_idx.v, w_idx.index });
            const attn_out = try e.scratch.take(m, c.heads * c.head_dim, .bf16);
            try e.gpu.indexedMtpAtPos(
                &e.scratch,
                w_idx,
                mkv,
                .{ ml.key_off, ml.val_off, ml.idx_off, ml.pool_off },
                .{ ml.key_len, ml.val_len, ml.idx_len, ml.pool_len },
                e.o.capacity,
                slot.mtp_len,
                qkv_in,
                attn_out,
                pos_buf,
                pos_off,
            );
            const attn_proj = try ops.project(w_idx.out, attn_out);
            _ = try ops.writeback(h, attn_proj, attn_hc.injection.?);
            if (kv_only) return null;
            // 4. Only the last row enters MoE -> mtp_out -> readout -> lm_head
            const h_last = if (m > 1) try h.subRows(m - 1, 1) else h;
            const mlp_hc = try mtpHyper(&ops, c, mtp.layer.mlp, h_last, true);
            const mlp_out = try mtpRouted(&ops, c, mtp.layer, mlp_hc.mixed);
            _ = try ops.writeback(h_last, mlp_out, mlp_hc.injection.?);
            try e.backend.copy(mkv, ml.out_off, h_last.buffer, h_last.offset, ml.out_len);
            if (!score) return null;
            const rd = try mtpHyper(&ops, c, mtp.mixer, h_last, false);
            return try ops.head(rd.mixed);
        }
        fn mtpHyper(ops: *@import("gpu_ops.zig").Ops(G), c: *const cfg.Config, hcw: Model.Hc, h: Tensor, inject: bool) !struct { mixed: Tensor, injection: ?Tensor } {
            const sums = try ops.scratch.take(h.rows, h.width / 256, .f32);
            const normed = try ops.scratch.take(h.rows, h.width, .bf16);
            try ops.gpu.hcNorm(hcw.norm, h, sums, normed, c.eps);
            var pre_inj: ?Tensor = null;
            const low = blk: {
                if (inject and @hasDecl(G, "projectHcDownInject")) {
                    if (hcw.inject) |inj| {
                        const y_down = try ops.scratch.take(normed.rows, @intCast(hcw.down.params.n), .bf16);
                        const y_inj = try ops.scratch.take(normed.rows, @intCast(inj.params.n), .bf16);
                        if (try ops.gpu.projectHcDownInject(hcw.down, inj, normed, y_down, y_inj, c.streams)) {
                            pre_inj = y_inj;
                            break :blk y_down;
                        }
                    }
                }
                if (@hasDecl(G, "projectHcDown")) {
                    const y = try ops.scratch.take(normed.rows, @intCast(hcw.down.params.n), .bf16);
                    if (try ops.gpu.projectHcDown(hcw.down, normed, y, c.streams)) break :blk y;
                }
                const down = try ops.project(hcw.down, normed);
                break :blk try ops.hcActivate(down, c.streams);
            };
            const up = try ops.project(hcw.up, low);
            const mixed = try ops.hcMix(up, normed, c.streams);
            const injection = if (inject) blk: {
                const raw = pre_inj orelse try ops.project(hcw.inject orelse return error.Qwen4InjectionMissing, normed);
                break :blk try ops.hcInjection(raw, c.streams);
            } else null;
            return .{ .mixed = mixed, .injection = injection };
        }
        fn mtpRouted(ops: *@import("gpu_ops.zig").Ops(G), c: *const cfg.Config, l: Model.Layer, x: Tensor) !Tensor {
            const logits = try ops.project(l.router orelse return error.Qwen4RoutedLayer, x);
            const shared_gate = try ops.project(l.shared_router orelse return error.Qwen4RoutedLayer, x);
            const dense = l.dense orelse return error.Qwen4RoutedLayer;
            const gu = blk: {
                if (comptime @hasDecl(G, "denseGateUpSwiglu")) {
                    const dst = try ops.scratch.take(x.rows, @intCast(dense.gate.params.n), .bf16);
                    if (try ops.gpu.denseGateUpSwiglu(dense.gate, dense.up, x, dst)) break :blk dst;
                }
                if (@hasDecl(G, "fusedMtpDenseGuMatrix")) {
                    if (ops.gpu.fusedMtpDenseGuMatrix()) |fgu| {
                        const gu_cat = try ops.project(fgu, x);
                        const dst = try ops.scratch.take(x.rows, @intCast(dense.gate.params.n), .bf16);
                        try ops.gpu.denseActSplit(gu_cat, dst);
                        break :blk dst;
                    }
                }
                break :blk try ops.swiglu(try ops.project(dense.gate, x), try ops.project(dense.up, x));
            };
            const shared = try ops.project(dense.down, gu);
            const y = try ops.scratch.take(x.rows, x.width, .bf16);
            const top = c.top_k;
            const picks = try ops.scratch.take(x.rows, top, .i32);
            const weights = try ops.scratch.take(x.rows, top, .bf16);
            const expert_out = try ops.scratch.take(x.rows, top * x.width, .bf16);
            const acts = try ops.scratch.take(x.rows, top * c.intermediate, .bf16);
            try ops.gpu.expertsForward(c.layers, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
            return y;
        }
        pub fn keep(e: *Self, slot: *Slot, count: usize) !void {
            if (!e.healthy()) return error.Qwen4EngineFailed;
            _ = try e.own(&slot.state);
            const all = count == slot.state.rows;
            slot.state.keep(count) catch |err| {
                e.fail();
                return err;
            };
            if (!all) slot.has_logits = false;
        }
        /// Releasing a stream retains its stable allocation for another request; teardown alone frees device storage.
        pub fn release(e: *Self, slot: *Slot) !void {
            _ = try e.own(&slot.state);
            if (slot.state.rows != 0) try e.keep(slot, 0);
            slot.leased = false;
            slot.has_logits = false;
            slot.mtp_ready = false;
        }
        pub const NoDraw = struct {
            pub fn encode(_: @This(), _: *G, _: Tensor, _: []const Segment) !void {}
        };
    };
}
