//! EXL3 routed-expert spillover into mapped pinned host memory (Grace LPDDR5X on GB300).
//! Supports Stage 3a (whole tail MoE layers) and Stage 3b (global per-expert hot/cold placement
//! driven by a TFEXP001 router frequency profile), plus an opt-in live router pick recorder.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("config.zig");

pub const env_layers = "TF_GLM_EXPERT_HOST_LAYERS";
pub const env_profile = "TF_GLM_EXPERT_PROFILE";
pub const env_record = "TF_GLM_EXPERT_RECORD";

pub const profile_magic: [8]u8 = "TFEXP001".*;
pub const profile_header_bytes: usize = 24;

/// Minimum host memory left free beyond the pinned trellis slabs so the OS and loader stay healthy.
pub const host_headroom_bytes: u64 = 8 << 30;

pub const LayerMode = enum { none, all, partial };

/// Immutable placement plan shared across admission and every logical share's weight load.
pub const Plan = struct {
    requested: u32 = 0,
    first_layer: u32 = std.math.maxInt(u32),
    last_layer: u32 = 0,
    experts: u32 = 0,
    /// Optional flat [last_layer * experts] byte mask (1 = mapped host, 0 = HBM).
    /// When null, whole layers [first_layer, last_layer) spill (Stage 3a mode).
    mask: ?[]u8 = null,
    calibrated_hits_spilled: u64 = 0,
    calibrated_hits_total: u64 = 0,
    spilled_experts: usize = 0,
    total_moe_experts: usize = 0,

    pub fn deinit(p: *Plan, gpa: std.mem.Allocator) void {
        if (p.mask) |m| gpa.free(m);
        p.* = .{};
    }

    pub fn active(p: *const Plan) bool {
        if (p.mask != null) return p.spilled_experts > 0;
        return p.first_layer < p.last_layer;
    }

    pub fn isHotCold(p: *const Plan) bool {
        return p.mask != null and p.spilled_experts > 0;
    }

    pub fn spills(p: *const Plan, layer: u32) bool {
        if (p.mask != null) return p.layerMode(layer, p.experts) == .all;
        return layer >= p.first_layer and layer < p.last_layer;
    }

    pub fn spillsExpert(p: *const Plan, layer: u32, expert: u32) bool {
        if (layer >= p.last_layer) return false;
        if (p.mask) |m| {
            if (expert >= p.experts) return false;
            return m[@as(usize, layer) * p.experts + expert] != 0;
        }
        return layer >= p.first_layer and layer < p.last_layer;
    }

    pub fn layerMode(p: *const Plan, layer: u32, num_experts: usize) LayerMode {
        if (layer >= p.last_layer or num_experts == 0) return .none;
        if (p.mask) |m| {
            if (p.experts == 0) return .none;
            const n = @min(num_experts, @as(usize, p.experts));
            const row = m[@as(usize, layer) * p.experts ..][0..n];
            var spilled: usize = 0;
            for (row) |v| {
                if (v != 0) spilled += 1;
            }
            if (spilled == 0) return .none;
            if (spilled == num_experts) return .all;
            return .partial;
        }
        return if (layer >= p.first_layer and layer < p.last_layer) .all else .none;
    }

    pub fn count(p: *const Plan) u32 {
        return if (p.mask == null and p.first_layer < p.last_layer) p.last_layer - p.first_layer else p.requested;
    }

    pub fn calibratedSpillPct(p: *const Plan) f64 {
        if (p.calibrated_hits_total == 0) return 0.0;
        return 100.0 * @as(f64, @floatFromInt(p.calibrated_hits_spilled)) / @as(f64, @floatFromInt(p.calibrated_hits_total));
    }
};

pub const Error = error{
    ExpertHostNeedsExl3,
    BadExpertHostLayers,
    BadExpertProfile,
    InsufficientHostMemory,
};

/// Resolves the tail MoE layer suffix to spill from `c` and `loaded_layers` (excluding MTP layer `c.layers`).
pub fn planFor(c: *const config.Config, loaded_layers: u32, requested: u32) Error!Plan {
    if (requested == 0) return .{};
    if (!c.exl3) return error.ExpertHostNeedsExl3;
    const limit = @min(loaded_layers, c.layers);
    const moe_count = limit -| c.dense_layers;
    if (requested > moe_count) return error.BadExpertHostLayers;
    return .{
        .requested = requested,
        .first_layer = limit - requested,
        .last_layer = limit,
        .experts = c.experts,
        .spilled_experts = @as(usize, requested) * c.experts,
        .total_moe_experts = @as(usize, moe_count) * c.experts,
    };
}

/// Resolves either Stage 3a whole-layer tail spillover or Stage 3b hot/cold per-expert spillover
/// when `profile_path` is provided (non-empty). Caller owns the returned Plan and must call `deinit`.
pub fn planFromProfile(
    gpa: std.mem.Allocator,
    io: std.Io,
    c: *const config.Config,
    loaded_layers: u32,
    requested: u32,
    profile_path: ?[]const u8,
) (Error || error{OutOfMemory})!Plan {
    const base = try planFor(c, loaded_layers, requested);
    if (!base.active()) return base;
    const raw_path = profile_path orelse return base;
    const path = std.mem.trim(u8, raw_path, " \t\r\n");
    if (path.len == 0) return base;

    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20)) catch return error.BadExpertProfile;
    defer gpa.free(bytes);
    return buildHotColdPlan(gpa, c, base.last_layer, requested, bytes);
}

/// Pure builder from TFEXP001 profile bytes; selects globally coldest `requested * c.experts` experts
/// across backbone MoE layers `[c.dense_layers, limit)`.
pub fn buildHotColdPlan(
    gpa: std.mem.Allocator,
    c: *const config.Config,
    limit: u32,
    requested: u32,
    profile_bytes: []const u8,
) (Error || error{OutOfMemory})!Plan {
    const parsed = try parseProfileBytes(profile_bytes, c.layers, c.experts);
    const moe_layers = limit -| c.dense_layers;
    if (requested > moe_layers) return error.BadExpertHostLayers;
    const total_moe: usize = @as(usize, moe_layers) * c.experts;
    const target_spill: usize = @as(usize, requested) * c.experts;

    const Entry = struct {
        layer: u32,
        expert: u32,
        hits: u64,
        fn lessThan(_: void, a: @This(), b: @This()) bool {
            if (a.hits != b.hits) return a.hits < b.hits;
            if (a.layer != b.layer) return a.layer > b.layer; // deterministic tie-break: tail layers first
            return a.expert > b.expert;
        }
    };

    const entries = try gpa.alloc(Entry, total_moe);
    defer gpa.free(entries);

    var total_hits: u64 = 0;
    var idx: usize = 0;
    for (c.dense_layers..limit) |li| {
        for (0..c.experts) |ei| {
            const h = parsed.countAt(li, ei);
            total_hits +|= h;
            entries[idx] = .{ .layer = @intCast(li), .expert = @intCast(ei), .hits = h };
            idx += 1;
        }
    }
    std.mem.sort(Entry, entries, {}, Entry.lessThan);

    const mask = try gpa.alloc(u8, @as(usize, limit) * c.experts);
    @memset(mask, 0);
    var spilled_hits: u64 = 0;
    for (entries[0..target_spill]) |ent| {
        mask[@as(usize, ent.layer) * c.experts + ent.expert] = 1;
        spilled_hits +|= ent.hits;
    }

    return .{
        .requested = requested,
        .first_layer = c.dense_layers,
        .last_layer = limit,
        .experts = c.experts,
        .mask = mask,
        .calibrated_hits_spilled = spilled_hits,
        .calibrated_hits_total = total_hits,
        .spilled_experts = target_spill,
        .total_moe_experts = total_moe,
    };
}

pub const ProfileView = struct {
    layers: u32,
    experts: u32,
    tokens: u64,
    payload: []const u8,

    pub fn countAt(v: ProfileView, layer: usize, expert: usize) u64 {
        const off = (layer * v.experts + expert) * 8;
        return std.mem.readInt(u64, v.payload[off..][0..8], .little);
    }
};

pub fn parseProfileBytes(bytes: []const u8, expect_layers: u32, expect_experts: u32) Error!ProfileView {
    if (bytes.len < profile_header_bytes) return error.BadExpertProfile;
    if (!std.mem.eql(u8, bytes[0..8], &profile_magic)) return error.BadExpertProfile;
    const layers = std.mem.readInt(u32, bytes[8..12], .little);
    const experts = std.mem.readInt(u32, bytes[12..16], .little);
    const tokens = std.mem.readInt(u64, bytes[16..24], .little);
    if (layers != expect_layers or experts != expect_experts) return error.BadExpertProfile;
    const expected_payload = @as(usize, layers) * @as(usize, experts) * 8;
    if (bytes.len != profile_header_bytes + expected_payload) return error.BadExpertProfile;
    return .{ .layers = layers, .experts = experts, .tokens = tokens, .payload = bytes[profile_header_bytes..] };
}

pub fn encodeProfile(gpa: std.mem.Allocator, layers: u32, experts: u32, tokens: u64, counts: []const u64) ![]u8 {
    std.debug.assert(counts.len == @as(usize, layers) * @as(usize, experts));
    const out = try gpa.alloc(u8, profile_header_bytes + counts.len * 8);
    @memcpy(out[0..8], &profile_magic);
    std.mem.writeInt(u32, out[8..12], layers, .little);
    std.mem.writeInt(u32, out[12..16], experts, .little);
    std.mem.writeInt(u64, out[16..24], tokens, .little);
    for (counts, 0..) |v, i| {
        std.mem.writeInt(u64, out[profile_header_bytes + i * 8 ..][0..8], v, .little);
    }
    return out;
}

/// Live router pick frequency recorder activated only when TF_GLM_EXPERT_RECORD is set.
pub const Recorder = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    path: []u8,
    layers: u32,
    experts: u32,
    last_moe_layer: u32,
    tokens: u64 = 0,
    last_flushed_tokens: u64 = 0,
    counts: []u64,
    scratch: std.ArrayList(i32) = .empty,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, path: []const u8, layers: u32, experts: u32) !*Recorder {
        const r = try gpa.create(Recorder);
        errdefer gpa.destroy(r);
        const owned_path = try gpa.dupe(u8, path);
        errdefer gpa.free(owned_path);
        const counts = try gpa.alloc(u64, @as(usize, layers) * @as(usize, experts));
        @memset(counts, 0);
        r.* = .{
            .gpa = gpa,
            .io = io,
            .path = owned_path,
            .layers = layers,
            .experts = experts,
            .last_moe_layer = if (layers > 0) layers - 1 else 0,
            .counts = counts,
        };
        return r;
    }

    pub fn deinit(r: *Recorder) void {
        r.flush() catch {};
        r.scratch.deinit(r.gpa);
        r.gpa.free(r.counts);
        r.gpa.free(r.path);
        r.gpa.destroy(r);
    }

    /// Downloads top-k picks for one backbone MoE layer on share 0 and updates histograms.
    pub fn record(
        r: *Recorder,
        d: *const cuda.Driver,
        stream: cuda.Stream,
        layer: u32,
        pick_dev: u64,
        rows: usize,
        top_k: usize,
        slots: usize,
        count: usize,
    ) !void {
        if (layer >= r.layers or rows == 0) return;
        try stream.synchronize();
        const total = rows * slots;
        try r.scratch.resize(r.gpa, total);
        try cuda.memory.download(d, pick_dev, std.mem.sliceAsBytes(r.scratch.items));
        const limit = @min(count, @as(usize, r.experts));
        const row_base = @as(usize, layer) * r.experts;
        for (0..rows) |row| {
            const picks = r.scratch.items[row * slots ..][0..top_k];
            for (picks) |id| {
                if (id >= 0 and @as(usize, @intCast(id)) < limit) {
                    r.counts[row_base + @as(usize, @intCast(id))] += 1;
                }
            }
        }
        if (layer == r.last_moe_layer) {
            r.tokens += rows;
            if (r.tokens >= r.last_flushed_tokens + 32) {
                r.flush() catch |err| std.log.warn("glm: expert recorder flush failed ({s})", .{@errorName(err)});
            }
        }
    }

    pub fn flush(r: *Recorder) !void {
        const data = try encodeProfile(r.gpa, r.layers, r.experts, r.tokens, r.counts);
        defer r.gpa.free(data);
        const tmp_path = try std.fmt.allocPrint(r.gpa, "{s}.tmp", .{r.path});
        defer r.gpa.free(tmp_path);
        try std.Io.Dir.cwd().writeFile(r.io, .{ .sub_path = tmp_path, .data = data });
        try std.Io.Dir.cwd().rename(tmp_path, std.Io.Dir.cwd(), r.path, r.io);
        r.last_flushed_tokens = r.tokens;
    }
};

/// Parses TF_GLM_EXPERT_HOST_LAYERS (unset or blank -> 0; malformed -> error.InvalidEnvironment).
pub fn parseRequested(raw: ?[]const u8) error{InvalidEnvironment}!u32 {
    return @import("sys").environment.value(u32, env_layers, raw, 0);
}

/// The loaded backbone layer count matching Engine.init's `layers.len` under optional TF_GLM_LAYERS.
pub fn loadedLayers(c: *const config.Config, layers_setting: ?[]const u8) u32 {
    const v = layers_setting orelse return c.layers;
    const trimmed = std.mem.trim(u8, v, " \t\r\n");
    if (trimmed.len == 0) return c.layers;
    const keep = std.fmt.parseInt(u32, trimmed, 10) catch return c.layers;
    if (keep == 0 or keep > c.layers) return c.layers;
    return keep;
}

/// Exact stored bytes of routed EXL3 `.trellis` tensors across the experts `p` spills.
pub fn spilledBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const config.Config, p: *const Plan) !u64 {
    if (!p.active()) return 0;
    const prefix: []const u8 = if (c.dsa) "model." else "model.language_model.";
    var ck = try core.Checkpoint.openModelPrefix(a, io, dir, prefix);
    defer ck.close();
    var layer_buf: [64]u8 = undefined;
    const layer_prefix = std.fmt.bufPrint(&layer_buf, "{s}layers.", .{prefix}) catch unreachable;
    var total: u64 = 0;
    for (ck.files.items) |*f| for (f.names.keys()) |name| {
        if (matchesSpilledTrellis(name, layer_prefix, p)) {
            total += f.get(name).?.bytes.len;
        }
    };
    return total;
}

fn matchesSpilledTrellis(name: []const u8, layer_prefix: []const u8, p: *const Plan) bool {
    if (!std.mem.startsWith(u8, name, layer_prefix)) return false;
    if (!std.mem.endsWith(u8, name, ".trellis")) return false;
    const rest = name[layer_prefix.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
    const layer_idx = std.fmt.parseInt(u32, rest[0..dot], 10) catch return false;
    const exp_prefix = ".mlp.experts.";
    if (!std.mem.startsWith(u8, rest[dot..], exp_prefix)) return false;
    const exp_rest = rest[dot + exp_prefix.len ..];
    const exp_dot = std.mem.indexOfScalar(u8, exp_rest, '.') orelse return false;
    const exp_idx = std.fmt.parseInt(u32, exp_rest[0..exp_dot], 10) catch return false;
    return p.spillsExpert(layer_idx, exp_idx);
}

/// Parses `MemAvailable` in bytes from `/proc/meminfo` text.
pub fn parseMemAvailable(text: []const u8) ?u64 {
    var rows = std.mem.tokenizeScalar(u8, text, '\n');
    while (rows.next()) |row| {
        var words = std.mem.tokenizeAny(u8, row, ": \t");
        const key = words.next() orelse continue;
        if (!std.mem.eql(u8, key, "MemAvailable")) continue;
        const kib = std.fmt.parseInt(u64, words.next() orelse return null, 10) catch return null;
        if (!std.mem.eql(u8, words.next() orelse return null, "kB") or words.next() != null) return null;
        return std.math.mul(u64, kib, 1024) catch null;
    }
    return null;
}

/// Verifies host RAM can hold `need_bytes` of pinned expert trellises plus `host_headroom_bytes`.
pub fn checkHostHeadroom(a: std.mem.Allocator, io: std.Io, need_bytes: u64) Error!void {
    if (need_bytes == 0) return;
    const text = std.Io.Dir.cwd().readFileAlloc(io, "/proc/meminfo", a, .limited(1 << 20)) catch return;
    defer a.free(text);
    const available = parseMemAvailable(text) orelse return;
    checkAvailable(available, need_bytes) catch |err| {
        const gib: f64 = 1 << 30;
        std.log.warn(
            "TF_GLM_EXPERT_HOST_LAYERS needs {d:.1} GiB of pinned host memory (+ {d:.1} GiB headroom), but only {d:.1} GiB MemAvailable",
            .{ @as(f64, @floatFromInt(need_bytes)) / gib, @as(f64, @floatFromInt(host_headroom_bytes)) / gib, @as(f64, @floatFromInt(available)) / gib },
        );
        return err;
    };
}

fn checkAvailable(available: u64, need_bytes: u64) Error!void {
    const required = need_bytes +| host_headroom_bytes;
    if (available < required) return error.InsufficientHostMemory;
}

test "host expert plan selects tail backbone MoE layers, excludes MTP, and refuses invalid settings" {
    var c: config.Config = .{ .layers = 78, .dense_layers = 3, .experts = 256, .exl3 = true, .dsa = true, .mtp = 1 };
    const off = try planFor(&c, 78, 0);
    try std.testing.expect(!off.active());
    try std.testing.expectEqual(@as(u32, 0), off.count());
    try std.testing.expect(!off.spills(77));
    try std.testing.expectEqual(LayerMode.none, off.layerMode(77, 256));

    const p19 = try planFor(&c, 78, 19);
    try std.testing.expect(p19.active());
    try std.testing.expectEqual(@as(u32, 59), p19.first_layer);
    try std.testing.expectEqual(@as(u32, 78), p19.last_layer);
    try std.testing.expectEqual(@as(u32, 19), p19.count());
    try std.testing.expect(!p19.spills(58));
    try std.testing.expect(p19.spills(59));
    try std.testing.expect(p19.spills(77));
    try std.testing.expect(!p19.spills(78)); // MTP layer excluded
    try std.testing.expectEqual(LayerMode.all, p19.layerMode(59, 256));
    try std.testing.expectEqual(LayerMode.none, p19.layerMode(58, 256));
    try std.testing.expectEqual(LayerMode.none, p19.layerMode(78, 256));

    const all75 = try planFor(&c, 78, 75);
    try std.testing.expectEqual(@as(u32, 3), all75.first_layer);
    try std.testing.expectError(error.BadExpertHostLayers, planFor(&c, 78, 76));

    const thin = try planFor(&c, 10, 4);
    try std.testing.expectEqual(@as(u32, 6), thin.first_layer);
    try std.testing.expectEqual(@as(u32, 10), thin.last_layer);
    try std.testing.expectError(error.BadExpertHostLayers, planFor(&c, 10, 8));

    c.exl3 = false;
    try std.testing.expectError(error.ExpertHostNeedsExl3, planFor(&c, 78, 1));
    try std.testing.expect(!(try planFor(&c, 78, 0)).active());
}

test "hot/cold profile selects globally coldest experts across MoE layers, excludes dense and MTP, and validates format" {
    const a = std.testing.allocator;
    const c: config.Config = .{ .layers = 5, .dense_layers = 3, .experts = 4, .exl3 = true, .dsa = true, .mtp = 1 };
    // Layers 0..2 dense (ignored); layers 3 and 4 MoE with 4 experts each (8 total).
    // Layer 3 hits: [100, 1, 50, 2]; Layer 4 hits: [3, 90, 0, 80].
    var counts: [5 * 4]u64 = @splat(0);
    counts[3 * 4 + 0] = 100;
    counts[3 * 4 + 1] = 1;
    counts[3 * 4 + 2] = 50;
    counts[3 * 4 + 3] = 2;
    counts[4 * 4 + 0] = 3;
    counts[4 * 4 + 1] = 90;
    counts[4 * 4 + 2] = 0;
    counts[4 * 4 + 3] = 80;

    const encoded = try encodeProfile(a, 5, 4, 42, &counts);
    defer a.free(encoded);

    // Request 1 layer-equivalent = 4 coldest experts globally: (4,2)=0, (3,1)=1, (3,3)=2, (4,0)=3.
    var plan = try buildHotColdPlan(a, &c, 5, 1, encoded);
    defer plan.deinit(a);
    try std.testing.expect(plan.active() and plan.isHotCold());
    try std.testing.expectEqual(@as(usize, 4), plan.spilled_experts);
    try std.testing.expectEqual(@as(u64, 6), plan.calibrated_hits_spilled);
    try std.testing.expectEqual(@as(u64, 326), plan.calibrated_hits_total);
    try std.testing.expectEqual(LayerMode.none, plan.layerMode(2, 4));
    try std.testing.expectEqual(LayerMode.partial, plan.layerMode(3, 4));
    try std.testing.expectEqual(LayerMode.partial, plan.layerMode(4, 4));
    try std.testing.expectEqual(LayerMode.none, plan.layerMode(5, 4)); // MTP excluded

    try std.testing.expect(!plan.spillsExpert(3, 0));
    try std.testing.expect(plan.spillsExpert(3, 1));
    try std.testing.expect(!plan.spillsExpert(3, 2));
    try std.testing.expect(plan.spillsExpert(3, 3));
    try std.testing.expect(plan.spillsExpert(4, 0));
    try std.testing.expect(!plan.spillsExpert(4, 1));
    try std.testing.expect(plan.spillsExpert(4, 2));
    try std.testing.expect(!plan.spillsExpert(4, 3));

    // Bad magic or wrong shape must fail closed.
    var bad = try a.dupe(u8, encoded);
    defer a.free(bad);
    bad[0] = 'X';
    try std.testing.expectError(error.BadExpertProfile, buildHotColdPlan(a, &c, 5, 1, bad));
    try std.testing.expectError(error.BadExpertProfile, parseProfileBytes(encoded, 6, 4));
}

test "spilledBytes counts only selected EXL3 expert trellises under both whole-layer and per-expert plans" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const names = [_][]const u8{
        "model.layers.2.mlp.gate_proj.weight", // dense
        "model.layers.3.mlp.experts.0.gate_proj.trellis", // 150 bytes
        "model.layers.3.mlp.experts.1.gate_proj.trellis", // 250 bytes
        "model.layers.4.mlp.experts.0.gate_proj.trellis", // 200 bytes
        "model.layers.4.mlp.experts.0.up_proj.trellis", // 200 bytes
        "model.layers.4.mlp.experts.0.down_proj.trellis", // 300 bytes
        "model.layers.4.mlp.experts.0.gate_proj.suh", // stays in HBM
        "model.layers.4.mlp.shared_experts.gate_proj.weight", // stays in HBM
        "model.layers.5.mlp.experts.0.gate_proj.trellis", // MTP layer 5: never spilled
    };
    const byte_lens = [_]usize{ 64, 150, 250, 200, 200, 300, 32, 64, 500 };

    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(a);
    try header.append(a, '{');
    var at: usize = 0;
    for (names, byte_lens, 0..) |n, blen, idx| {
        if (idx > 0) try header.append(a, ',');
        try header.print(a, "\"{s}\":{{\"dtype\":\"I16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ n, blen / 2, at, at + blen });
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

    const c: config.Config = .{ .layers = 5, .dense_layers = 3, .experts = 2, .exl3 = true, .dsa = true, .mtp = 1 };
    const p = try planFor(&c, 5, 1); // spills layer 4 whole
    try std.testing.expectEqual(@as(u64, 700), try spilledBytes(a, io, dir, &c, &p));

    // Per-expert profile spilling (3,1) and (4,0) only -> 250 + 700 = 950 bytes.
    var counts: [5 * 2]u64 = @splat(0);
    counts[3 * 2 + 0] = 100;
    counts[3 * 2 + 1] = 1;
    counts[4 * 2 + 0] = 2;
    counts[4 * 2 + 1] = 90;
    const prof = try encodeProfile(a, 5, 2, 10, &counts);
    defer a.free(prof);
    var p_hc = try buildHotColdPlan(a, &c, 5, 1, prof);
    defer p_hc.deinit(a);
    try std.testing.expectEqual(@as(u64, 950), try spilledBytes(a, io, dir, &c, &p_hc));
}

test "host memory parser and headroom check refuse undersized host RAM" {
    const sample =
        "MemTotal:       518000000 kB\n" ++
        "MemFree:        400000000 kB\n" ++
        "MemAvailable:   450000000 kB\n";
    try std.testing.expectEqual(@as(?u64, 450000000 * 1024), parseMemAvailable(sample));
    try std.testing.expectEqual(@as(?u64, null), parseMemAvailable("MemTotal: 100 kB\n"));

    try checkAvailable(100 << 30, 60 << 30);
    try std.testing.expectError(error.InsufficientHostMemory, checkAvailable(64 << 30, 60 << 30));
}
