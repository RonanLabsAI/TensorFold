//! Tail EXL3 routed-expert spillover into mapped pinned host memory (Grace LPDDR5X on GB300).
//! Selects a whole-layer suffix of loaded backbone MoE layers (never MTP) and routes only their
//! packed trellis slabs to mapped host memory while keeping pointer tables, scales, and k2 in HBM.
const std = @import("std");
const core = @import("core");
const config = @import("config.zig");

pub const env_layers = "TF_GLM_EXPERT_HOST_LAYERS";

/// Minimum host memory left free beyond the pinned trellis slabs so the OS and loader stay healthy.
pub const host_headroom_bytes: u64 = 8 << 30;

/// Immutable placement plan shared across admission and every logical share's weight load.
pub const Plan = struct {
    requested: u32 = 0,
    first_layer: u32 = std.math.maxInt(u32),
    last_layer: u32 = 0,

    pub fn active(p: Plan) bool {
        return p.first_layer < p.last_layer;
    }

    pub fn spills(p: Plan, layer: u32) bool {
        return layer >= p.first_layer and layer < p.last_layer;
    }

    pub fn count(p: Plan) u32 {
        return if (p.active()) p.last_layer - p.first_layer else 0;
    }
};

pub const Error = error{
    ExpertHostNeedsExl3,
    BadExpertHostLayers,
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
    };
}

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

/// Exact stored bytes of routed EXL3 `.trellis` tensors across the layers `p` spills.
pub fn spilledBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const config.Config, p: Plan) !u64 {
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

fn matchesSpilledTrellis(name: []const u8, layer_prefix: []const u8, p: Plan) bool {
    if (!std.mem.startsWith(u8, name, layer_prefix)) return false;
    if (!std.mem.endsWith(u8, name, ".trellis")) return false;
    const rest = name[layer_prefix.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
    const idx = std.fmt.parseInt(u32, rest[0..dot], 10) catch return false;
    if (!p.spills(idx)) return false;
    return std.mem.startsWith(u8, rest[dot..], ".mlp.experts.");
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
    var c: config.Config = .{ .layers = 78, .dense_layers = 3, .exl3 = true, .dsa = true, .mtp = 1 };
    const off = try planFor(&c, 78, 0);
    try std.testing.expect(!off.active());
    try std.testing.expectEqual(@as(u32, 0), off.count());
    try std.testing.expect(!off.spills(77));

    const p19 = try planFor(&c, 78, 19);
    try std.testing.expect(p19.active());
    try std.testing.expectEqual(@as(u32, 59), p19.first_layer);
    try std.testing.expectEqual(@as(u32, 78), p19.last_layer);
    try std.testing.expectEqual(@as(u32, 19), p19.count());
    try std.testing.expect(!p19.spills(58));
    try std.testing.expect(p19.spills(59));
    try std.testing.expect(p19.spills(77));
    try std.testing.expect(!p19.spills(78)); // MTP layer excluded

    // All 75 MoE layers (3..77) can spill; 76 exceeds MoE count and is refused.
    const all75 = try planFor(&c, 78, 75);
    try std.testing.expectEqual(@as(u32, 3), all75.first_layer);
    try std.testing.expectError(error.BadExpertHostLayers, planFor(&c, 78, 76));

    // Thin model via TF_GLM_LAYERS=10 has 7 MoE layers (3..9).
    const thin = try planFor(&c, 10, 4);
    try std.testing.expectEqual(@as(u32, 6), thin.first_layer);
    try std.testing.expectEqual(@as(u32, 10), thin.last_layer);
    try std.testing.expectError(error.BadExpertHostLayers, planFor(&c, 10, 8));

    // Non-EXL3 checkpoints refuse spillover cleanly.
    c.exl3 = false;
    try std.testing.expectError(error.ExpertHostNeedsExl3, planFor(&c, 78, 1));
    try std.testing.expect(!(try planFor(&c, 78, 0)).active());
}

test "spilledBytes counts only selected EXL3 expert trellises under the checkpoint prefix" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const names = [_][]const u8{
        "model.layers.2.mlp.gate_proj.weight", // dense
        "model.layers.3.mlp.experts.0.gate_proj.trellis", // not spilled
        "model.layers.4.mlp.experts.0.gate_proj.trellis", // spilled: 200 bytes
        "model.layers.4.mlp.experts.0.up_proj.trellis", // spilled: 200 bytes
        "model.layers.4.mlp.experts.0.down_proj.trellis", // spilled: 300 bytes
        "model.layers.4.mlp.experts.0.gate_proj.suh", // stays in HBM
        "model.layers.4.mlp.shared_experts.gate_proj.weight", // stays in HBM
        "model.layers.5.mlp.experts.0.gate_proj.trellis", // MTP layer 5: never spilled
    };
    const byte_lens = [_]usize{ 64, 200, 200, 200, 300, 32, 64, 500 };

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

    const c: config.Config = .{ .layers = 5, .dense_layers = 3, .exl3 = true, .dsa = true, .mtp = 1 };
    const p = try planFor(&c, 5, 1); // spills layer 4 only
    try std.testing.expectEqual(@as(u64, 700), try spilledBytes(a, io, dir, &c, p));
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
