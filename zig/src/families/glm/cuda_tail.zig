//! Two-stage heterogeneous GPU layer pipeline (Stage 3c): runs tail backbone layers on a secondary GPU
//! (e.g., RTX PRO 6000 sm_120) while the primary GPU (e.g., GB300 sm_103) holds embedding, head layers,
//! final norm, lm_head, and the MTP head. Zero Grace spillover, 100% bit-exact share summation order.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("config.zig");
const shard = @import("cuda_shard.zig");
const weights = @import("cuda_weights.zig");
const fw = @import("cuda_forward.zig");
const tile = @import("cuda_tile.zig");
const mm_mod = @import("cuda_mm.zig");
const held_shares = @import("cuda_engine_shares.zig");
const host_experts_mod = @import("cuda_host_experts.zig");

pub const env_device = "TF_GLM_TAIL_DEVICE";
pub const env_from = "TF_GLM_TAIL_FROM";

pub const Spec = struct {
    device: u32,
    from: u32,
};

pub const Error = error{
    BadTailConfig,
    BadTailDevice,
    TailSameDevice,
    BadTailLayer,
    TailIncompatible,
};

/// Parses TF_GLM_TAIL_DEVICE and TF_GLM_TAIL_FROM (both set or neither).
pub fn parseSpec(dev_raw: ?[]const u8, from_raw: ?[]const u8) (Error || error{InvalidEnvironment})!?Spec {
    const dev = try @import("sys").environment.value(?u32, env_device, dev_raw, null);
    const from = try @import("sys").environment.value(?u32, env_from, from_raw, null);
    if (dev == null and from == null) return null;
    if (dev == null or from == null) return error.BadTailConfig;
    return .{ .device = dev.?, .from = from.? };
}

/// Validates that `spec` is a legal 2-stage pipeline cut on `c` at `world` ranks.
/// Full GLM-5.3 shares sparse-attention indexers in 4-layer blocks, so `spec.from` must
/// compute its own indexer (`!c.shared.isSet(spec.from)` — e.g. layers 58, 62, 66, 70, 74).
pub fn validateSpec(c: *const config.Config, loaded_layers: u32, world: usize, spec: Spec) Error!void {
    if (world != 1 or !c.dsa or c.hc != 1) return error.TailIncompatible;
    const limit = @min(loaded_layers, c.layers);
    if (spec.from < c.dense_layers or spec.from >= limit) return error.BadTailLayer;
    if (c.shared.isSet(spec.from)) return error.BadTailLayer;
}

/// Exact stored checkpoint bytes of backbone layers `[from, limit)` moved to the tail GPU.
pub fn tailLayerBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const config.Config, from: u32, limit: u32) !u64 {
    if (from >= limit) return 0;
    const prefix = weights.prefixOf(c);
    var ck = try core.Checkpoint.openModelPrefix(a, io, dir, prefix);
    defer ck.close();
    var buf: [64]u8 = undefined;
    const layer_prefix = std.fmt.bufPrint(&buf, "{s}layers.", .{prefix}) catch unreachable;
    var total: u64 = 0;
    for (ck.files.items) |*f| for (f.names.keys()) |name| {
        if (matchesLayerRange(name, layer_prefix, from, limit)) {
            total += f.get(name).?.bytes.len;
        }
    };
    return total;
}

fn matchesLayerRange(name: []const u8, layer_prefix: []const u8, from: u32, limit: u32) bool {
    if (!std.mem.startsWith(u8, name, layer_prefix)) return false;
    const rest = name[layer_prefix.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
    const idx = std.fmt.parseInt(u32, rest[0..dot], 10) catch return false;
    return idx >= from and idx < limit;
}

pub const Share = struct {
    w: weights.Weights,
    bp: fw.Buffers,
    bd: fw.Buffers,
};

pub const Tail = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    primary_ctx: *const cuda.Context,
    ctx: cuda.Context,
    stream: cuda.Stream,
    m: fw.Modules,
    shares: []Share,
    packs: mm_mod.Packed = .{},
    hop: cuda.HostBuffer,
    device_ordinal: u32,
    from: u32,
    last: u32,
    hidden: u32,
    max_rows: usize,

    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        d: *const cuda.Driver,
        primary_ctx: *const cuda.Context,
        checkpoint: []const u8,
        c: config.Config,
        held: held_shares.Held,
        tail_layers: []const u32,
        capacity: usize,
        prompt_rows: usize,
        tiled: bool,
        prompt_fixed_k: bool,
        moe_direct: bool,
        spec: Spec,
    ) !*Tail {
        const count = try d.deviceCount();
        if (spec.device >= @as(u32, @intCast(@max(count, 0)))) return error.BadTailDevice;
        var tail_dev: cuda.abi.Device = 0;
        try d.check(d.api.cuDeviceGet(&tail_dev, @intCast(spec.device)), "cuDeviceGet");
        if (tail_dev == primary_ctx.device) return error.TailSameDevice;

        // Allocate portable pinned hop buffer while primary context is current (accessible from both contexts).
        const hop_bytes = prompt_rows * @as(usize, c.hidden) * 2;
        var hop = try cuda.HostBuffer.alloc(d, hop_bytes);
        errdefer hop.free();

        const prev_slot = cuda.memory.setDeviceSlot(1);
        defer _ = cuda.memory.setDeviceSlot(prev_slot);
        defer primary_ctx.makeCurrent() catch {};

        var ctx = try cuda.Context.init(d, @intCast(spec.device));
        errdefer ctx.deinit();

        const tail_sm = try ctx.capability();
        var name_buf: [256]u8 = undefined;
        const tail_name = ctx.name(&name_buf) catch "GPU";
        const mem0 = try ctx.memInfo();
        const gib: f64 = 1 << 30;
        std.log.info(
            "glm: opening tail pipeline stage on device {d} ({s}, sm_{d}, {d:.1}/{d:.1} GiB free) for layers {d}..{d}",
            .{ spec.device, tail_name, tail_sm, @as(f64, @floatFromInt(mem0.free)) / gib, @as(f64, @floatFromInt(mem0.total)) / gib, tail_layers[0], tail_layers[tail_layers.len - 1] },
        );

        var stream = try cuda.Stream.init(d, false);
        errdefer stream.deinit();

        var m = try fw.Modules.load(d, &ctx, null, c.rope != 0, false);
        errdefer m.deinit();
        m.tiled = tiled;
        m.mm.prompt_fixed_k = prompt_fixed_k;
        m.moe_direct = moe_direct;

        const shares = try gpa.alloc(Share, held.count);
        var loaded: usize = 0;
        errdefer {
            for (shares[0..loaded]) |*s| deinitShare(s);
            gpa.free(shares);
        }
        var packs: mm_mod.Packed = .{};
        errdefer {
            gpa.free(packs.ptrs);
            gpa.free(packs.bits);
        }
        const no_spill: host_experts_mod.Plan = .{};
        const tiler: tile.Tiler = .{ .gpa = gpa, .mk = &m.mm, .s = stream, .d = d, .enabled = tiled, .dense = 16, .head = 16, .packs = &packs };

        for (shares, 0..) |*s, j| {
            const sh = try shard.Share.of(&c, held.first + j, held.total);
            const raw_w = try weights.load(gpa, io, d, stream, m.tools(), checkpoint, c, sh, tail_layers, false, &no_spill, .tail);
            s.w = try @import("cuda_load_owner.zig").finish(raw_w, tiler, tile.Tiler.apply);
            errdefer s.w.deinit();
            s.bp = try fw.Buffers.init(d, &s.w, prompt_rows, true, capacity);
            errdefer s.bp.deinit();
            s.bd = try fw.Buffers.init(d, &s.w, fw.window_rows, false, capacity);
            loaded += 1;
        }
        try stream.synchronize();

        const prim_gib = @as(f64, @floatFromInt(cuda.usage(false).device)) / gib;
        const tail_gib = @as(f64, @floatFromInt(cuda.memory.secondaryDeviceBytes())) / gib;
        std.log.info(
            "glm: 2-stage pipeline resident: primary GPU (layers 0..{d} + head/MTP) {d:.2} GiB; tail device {d} ({s}, sm_{d}, layers {d}..{d}) {d:.2} GiB",
            .{ spec.from - 1, prim_gib, spec.device, tail_name, tail_sm, tail_layers[0], tail_layers[tail_layers.len - 1], tail_gib },
        );

        const t = try gpa.create(Tail);
        t.* = .{
            .gpa = gpa,
            .d = d,
            .primary_ctx = primary_ctx,
            .ctx = ctx,
            .stream = stream,
            .m = m,
            .shares = shares,
            .packs = packs,
            .hop = hop,
            .device_ordinal = spec.device,
            .from = spec.from,
            .last = tail_layers[tail_layers.len - 1] + 1,
            .hidden = c.hidden,
            .max_rows = prompt_rows,
        };
        if (tiled) t.m.packs = &t.packs;
        return t;
    }

    fn deinitShare(s: *Share) void {
        s.bd.deinit();
        s.bp.deinit();
        s.w.deinit();
    }

    pub fn deinit(t: *Tail) void {
        const gpa = t.gpa;
        const prev_slot = cuda.memory.setDeviceSlot(1);
        t.ctx.makeCurrent() catch {};
        t.stream.synchronize() catch {};
        for (t.shares) |*s| deinitShare(s);
        gpa.free(t.shares);
        gpa.free(t.packs.ptrs);
        gpa.free(t.packs.bits);
        t.m.deinit();
        t.stream.deinit();
        t.ctx.deinit();
        _ = cuda.memory.setDeviceSlot(prev_slot);
        t.primary_ctx.makeCurrent() catch {};
        t.hop.free();
        gpa.destroy(t);
    }

    /// Allocates one sequence's KV states for every tail share on the tail GPU (no MTP cache).
    pub fn states(t: *Tail, gpa: std.mem.Allocator, capacity: usize, kv8: bool) ![]fw.State {
        const prev_slot = cuda.memory.setDeviceSlot(1);
        defer _ = cuda.memory.setDeviceSlot(prev_slot);
        try t.ctx.makeCurrent();
        defer t.primary_ctx.makeCurrent() catch {};

        const out = try gpa.alloc(fw.State, t.shares.len);
        var made: usize = 0;
        errdefer {
            for (out[0..made]) |*s| s.deinit();
            gpa.free(out);
        }
        for (out, t.shares) |*st, *sh| {
            st.* = try fw.State.initTail(gpa, t.d, &sh.w, capacity, kv8);
            made += 1;
        }
        return out;
    }

    pub fn freeStates(t: *Tail, gpa: std.mem.Allocator, sts: []fw.State) void {
        if (sts.len == 0) return;
        const prev_slot = cuda.memory.setDeviceSlot(1);
        t.ctx.makeCurrent() catch {};
        cuda.completion.drain(t.d, t.stream, "GLM tail sequence release did not drain");
        for (sts) |*s| s.deinit();
        gpa.free(sts);
        _ = cuda.memory.setDeviceSlot(prev_slot);
        t.primary_ctx.makeCurrent() catch {};
    }

    pub fn reset(t: *Tail, sts: []fw.State) !void {
        if (sts.len == 0) return;
        const prev_slot = cuda.memory.setDeviceSlot(1);
        defer _ = cuda.memory.setDeviceSlot(prev_slot);
        try t.ctx.makeCurrent();
        defer t.primary_ctx.makeCurrent() catch {};
        for (sts) |*st| try st.reset(t.stream);
        try t.stream.synchronize();
    }

    /// Ensures every sequence created before Tail.init receives its tail KV states.
    pub fn fill(t: *Tail, e: anytype) !void {
        for (e.seqs.items) |q| if (q) |x| if (x.tail.len < t.shares.len) {
            x.tail = try t.states(e.gpa, e.capacity, e.settings.kv8);
        };
    }

    /// Executes layers `from..last-1` on the tail GPU, hopping bf16 [R][hidden] through pinned host RAM.
    pub fn run(t: *Tail, primary: *const fw.Forward, sts: []fw.State, prefill: bool, R: usize) !void {
        if (R == 0 or R > t.max_rows) return error.BadWindow;
        if (sts.len != t.shares.len) return error.BadTailConfig;
        const bytes = R * @as(usize, t.hidden) * 2;

        // 1. Primary GPU -> pinned host hop buffer.
        try t.d.check(t.d.api.cuMemcpyDtoHAsync_v2(t.hop.bytes.ptr, primary.ranks[0].b.hidden, bytes, primary.stream.handle), "tail DtoH");
        try primary.stream.synchronize();

        // 2. Switch to tail GPU, upload hidden -> x, run layers from..last-1, download hidden -> hop.
        {
            const prev_slot = cuda.memory.setDeviceSlot(1);
            defer _ = cuda.memory.setDeviceSlot(prev_slot);
            try t.ctx.makeCurrent();
            defer t.primary_ctx.makeCurrent() catch {};

            var rank_buf: [held_shares.max_held]fw.Rank = undefined;
            for (t.shares, sts, 0..) |*sh, *st, j| {
                const buf = if (prefill) &sh.bp else &sh.bd;
                try st.ready(t.stream, R);
                st.pending = R;
                st.prompt = prefill;
                try t.d.check(t.d.api.cuMemcpyHtoDAsync_v2(buf.x, t.hop.bytes.ptr, bytes, t.stream.handle), "tail HtoD");
                rank_buf[j] = .{ .w = &sh.w, .st = st, .b = buf };
            }
            const tf: fw.Forward = .{
                .d = t.d,
                .m = &t.m,
                .stream = t.stream,
                .ranks = rank_buf[0..t.shares.len],
                .exchange = .local,
                .kda_wide = primary.kda_wide,
                .split = primary.split,
                .ring = primary.ring,
            };
            try tf.whole(R);
            try t.d.check(t.d.api.cuMemcpyDtoHAsync_v2(t.hop.bytes.ptr, rank_buf[0].b.hidden, bytes, t.stream.handle), "tail return DtoH");
            try t.stream.synchronize();
        }

        // 3. Pinned host hop buffer -> every primary share's b.hidden (before primary runs finish/lm_head).
        for (primary.ranks) |r| {
            try t.d.check(t.d.api.cuMemcpyHtoDAsync_v2(r.b.hidden, t.hop.bytes.ptr, bytes, primary.stream.handle), "tail return HtoD");
        }
    }

    /// Commits `keep` rows on every tail share's KV state.
    pub fn commit(t: *Tail, sts: []fw.State, keep: usize) !void {
        if (sts.len == 0) return;
        const prev_slot = cuda.memory.setDeviceSlot(1);
        defer _ = cuda.memory.setDeviceSlot(prev_slot);
        try t.ctx.makeCurrent();
        defer t.primary_ctx.makeCurrent() catch {};
        for (sts) |*st| {
            if (keep == 0 or keep > st.pending or (st.prompt and keep != st.pending)) return error.BadCommit;
            st.pending = 0;
            try st.setPos(t.stream, st.pos + keep);
        }
        try t.stream.synchronize();
    }
};

test "tail pipeline spec parser requires both TF_GLM_TAIL_DEVICE and TF_GLM_TAIL_FROM together" {
    try std.testing.expectEqual(@as(?Spec, null), try parseSpec(null, null));
    try std.testing.expectEqual(@as(?Spec, null), try parseSpec(" ", ""));
    try std.testing.expectError(error.BadTailConfig, parseSpec("0", null));
    try std.testing.expectError(error.BadTailConfig, parseSpec(null, "62"));
    try std.testing.expectEqual(Spec{ .device = 0, .from = 62 }, (try parseSpec("0", "62")).?);
    try std.testing.expectError(error.InvalidEnvironment, parseSpec("gpu0", "62"));
}

test "tail pipeline validator enforces full GLM-5.3 TP=1 and non-shared sparse-indexer boundaries" {
    const a = std.testing.allocator;
    const dsa_mod = @import("config_dsa.zig");
    const json = try dsa_mod.dsaConfig(a, 78, 3, 256, 154880);
    defer a.free(json);
    const c = try dsa_mod.parse(a, json);

    // Valid indexer-computing boundaries: 58, 62, 66, 70, 74
    for ([_]u32{ 6, 58, 62, 66, 70, 74 }) |from| {
        try validateSpec(&c, 78, 1, .{ .device = 0, .from = from });
    }
    // Invalid: layers sharing a prior indexer (59, 60, 61, 63), dense layers (0..2), out of range, or world > 1
    for ([_]u32{ 0, 2, 3, 59, 60, 61, 63, 78 }) |bad_from| {
        try std.testing.expectError(error.BadTailLayer, validateSpec(&c, 78, 1, .{ .device = 0, .from = bad_from }));
    }
    try std.testing.expectError(error.TailIncompatible, validateSpec(&c, 78, 3, .{ .device = 0, .from = 62 }));

    // Non-DSA (Flash) is refused in Phase 1.
    const flash: config.Config = .{};
    try std.testing.expectError(error.TailIncompatible, validateSpec(&flash, 45, 1, .{ .device = 0, .from = 30 }));
}

test "cache Shape.ofLayers maps tail layers 62..77 to pooled keys at offsets 0, 4, 8, 12" {
    const a = std.testing.allocator;
    const dsa_mod = @import("config_dsa.zig");
    const json = try dsa_mod.dsaConfig(a, 78, 3, 256, 154880);
    defer a.free(json);
    const c = try dsa_mod.parse(a, json);

    const FakeLayer = struct { index: u32, mixer: config.Kind };
    var tail: [16]FakeLayer = undefined;
    for (&tail, 0..) |*l, j| l.* = .{ .index = @intCast(62 + j), .mixer = .mla };

    const s = @import("cuda_cache_shape.zig").Shape.ofLayers(&c, &tail, false);
    try std.testing.expectEqual(@as(usize, 16), s.caches);
    for (0..16) |j| {
        // Layers 62, 66, 70, 74 compute their own indexer (j = 0, 4, 8, 12); all others share.
        const expect_pooled = (j % 4 == 0);
        try std.testing.expectEqual(expect_pooled, s.pooled(j));
    }
}

test "tailLayerBytes sums only tensors belonging to layers [from, limit)" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const names = [_][]const u8{
        "model.embed_tokens.weight",
        "model.layers.61.mlp.experts.0.gate_proj.trellis", // stays on primary
        "model.layers.62.self_attn.q_a_proj.weight", // tail: 100
        "model.layers.62.mlp.experts.0.gate_proj.trellis", // tail: 300
        "model.layers.77.mlp.experts.0.down_proj.trellis", // tail: 400
        "model.layers.78.mlp.experts.0.gate_proj.trellis", // MTP: stays on primary
        "model.norm.weight",
    };
    const lens = [_]usize{ 64, 500, 100, 300, 400, 700, 32 };
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(a);
    try header.append(a, '{');
    var at: usize = 0;
    for (names, lens, 0..) |n, blen, idx| {
        if (idx > 0) try header.append(a, ',');
        try header.print(a, "\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ n, blen / 2, at, at + blen });
        at += blen;
    }
    try header.append(a, '}');
    const data = try a.alloc(u8, 8 + header.items.len + at);
    defer a.free(data);
    std.mem.writeInt(u64, data[0..8], header.items.len, .little);
    @memcpy(data[8..][0..header.items.len], header.items);
    @memset(data[8 + header.items.len ..], 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = data });

    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const c: config.Config = .{ .layers = 78, .dense_layers = 3, .exl3 = true, .dsa = true, .mtp = 1 };
    try std.testing.expectEqual(@as(u64, 800), try tailLayerBytes(a, io, dir, &c, 62, 78));
}

test "cuda.memory per-device slot separates secondary GPU DeviceBuffers from primary usage().device" {
    const F = struct {
        fn alloc(p: *u64, _: usize) callconv(.c) cuda.abi.Result {
            p.* = 0x2000;
            return cuda.abi.success;
        }
        fn free(_: u64) callconv(.c) cuda.abi.Result {
            return cuda.abi.success;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = F.alloc;
    d.api.cuMemFree_v2 = F.free;

    const usage0 = cuda.usage(false);
    const sec0 = cuda.memory.secondaryDeviceBytes();

    var prim = try cuda.DeviceBuffer.alloc(&d, 1024);
    defer prim.free();
    try std.testing.expectEqual(usage0.device + 1024, cuda.usage(false).device);
    try std.testing.expectEqual(sec0, cuda.memory.secondaryDeviceBytes());

    {
        const prev = cuda.memory.setDeviceSlot(1);
        defer _ = cuda.memory.setDeviceSlot(prev);
        var tail = try cuda.DeviceBuffer.alloc(&d, 4096);
        try std.testing.expectEqual(usage0.device + 1024, cuda.usage(false).device);
        try std.testing.expectEqual(sec0 + 4096, cuda.memory.secondaryDeviceBytes());
        tail.free();
    }
    try std.testing.expectEqual(sec0, cuda.memory.secondaryDeviceBytes());
}
