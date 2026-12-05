//! Amazon Ergo 1.1T (`model_type = "ergo"`, MXFP4) configuration and TP/EP sharding geometry.
const std = @import("std");

pub const max_layers = 128;

pub const Config = struct {
    vocab: usize = 262144,
    hidden: usize = 8192,
    layers: usize = 64,
    heads: usize = 64,
    kv_heads: usize = 8,
    head_dim: usize = 128,
    dense_blocks: usize = 1,
    dense_intermediate: usize = 32768,
    moe_intermediate: usize = 4096,
    shared_intermediate: usize = 8192,
    experts: usize = 256,
    top_k: usize = 8,
    routed_scaling: f32 = 2.8284271247461903,
    global_every: usize = 4,
    window: usize = 512,
    positions: usize = 1048576,
    eps: f32 = 1e-12,
    rope_theta: f64 = 1_000_000.0,

    pub fn isGlobal(c: Config, layer: usize) bool {
        return ((layer + 1) % c.global_every) == 0;
    }

    pub fn isDense(c: Config, layer: usize) bool {
        return layer < c.dense_blocks;
    }

    pub fn localHeads(c: Config, world: usize) usize {
        return c.heads / world;
    }

    pub fn localKvHeads(c: Config, world: usize) usize {
        return c.kv_heads / world;
    }

    pub fn localExperts(c: Config, world: usize) usize {
        return c.experts / world;
    }

    pub fn localVocab(c: Config, world: usize) usize {
        return c.vocab / world;
    }

    pub fn scale(c: Config) f32 {
        return @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(c.head_dim))));
    }

    pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
        const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20));
        defer gpa.free(text);
        return parse(gpa, text);
    }

    pub fn parse(gpa: std.mem.Allocator, text: []const u8) !Config {
        var doc = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
        defer doc.deinit();
        if (doc.value != .object) return error.BadErgoConfig;
        const o = doc.value.object;
        const mt = strField(o, "model_type") orelse return error.BadErgoConfig;
        if (!std.mem.eql(u8, mt, "ergo")) return error.BadErgoConfig;
        const qv = o.get("quantization_config") orelse return error.UnsupportedErgoQuantization;
        if (qv != .object) return error.UnsupportedErgoQuantization;
        const qm = strField(qv.object, "quant_method") orelse return error.UnsupportedErgoQuantization;
        if (!std.mem.eql(u8, qm, "mxfp4")) return error.UnsupportedErgoQuantization;

        var c: Config = .{};
        c.vocab = try uintField(o, "vocab_size", c.vocab);
        c.hidden = try uintField(o, "hidden_size", c.hidden);
        c.layers = try uintField(o, "num_hidden_layers", c.layers);
        c.heads = try uintField(o, "num_attention_heads", c.heads);
        c.kv_heads = try uintField(o, "num_key_value_heads", c.kv_heads);
        c.head_dim = try uintField(o, "head_dim", c.hidden / c.heads);
        c.dense_blocks = try uintField(o, "num_dense_blocks", c.dense_blocks);
        c.dense_intermediate = try uintField(o, "first_dense_intermediate_size", c.dense_intermediate);
        c.moe_intermediate = try uintField(o, "moe_intermediate_size", c.moe_intermediate);
        c.shared_intermediate = try uintField(o, "shared_intermediate_size", c.shared_intermediate);
        c.experts = try uintField(o, "num_experts", c.experts);
        c.top_k = try uintField(o, "num_experts_per_tok", c.top_k);
        c.global_every = try uintField(o, "global_attention_every_n_layers", c.global_every);
        c.window = try uintField(o, "local_attention_window", c.window);
        c.positions = try uintField(o, "max_position_embeddings", c.positions);
        c.routed_scaling = @floatCast(floatField(o, "moe_routed_scaling_factor", c.routed_scaling));
        c.eps = @floatCast(floatField(o, "rms_norm_eps", c.eps));
        c.rope_theta = floatField(o, "rope_theta", c.rope_theta);

        if (c.layers == 0 or c.layers > max_layers) return error.BadErgoConfig;
        if (c.head_dim != 128 or c.hidden % 64 != 0 or c.heads % c.kv_heads != 0) return error.BadErgoConfig;
        if (c.experts == 0 or c.experts > 256 or c.top_k == 0 or c.top_k > 16) return error.BadErgoConfig;
        if (c.moe_intermediate % 32 != 0 or c.hidden % 32 != 0) return error.BadErgoConfig;
        if (o.get("global_attention_scale")) |gs| if (gs != .null) return error.BadErgoConfig;
        return c;
    }
};

fn strField(o: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = o.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn uintField(o: std.json.ObjectMap, key: []const u8, def: usize) !usize {
    const v = o.get(key) orelse return def;
    if (v != .integer or v.integer < 0) return error.BadErgoConfig;
    return @intCast(v.integer);
}

fn floatField(o: std.json.ObjectMap, key: []const u8, def: f64) f64 {
    const v = o.get(key) orelse return def;
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => def,
    };
}

test "ergo config parses Amazon-FMR/Ergo 1.1T MXFP4 shape" {
    const json =
        \\{
        \\  "model_type": "ergo",
        \\  "vocab_size": 262144,
        \\  "hidden_size": 8192,
        \\  "num_hidden_layers": 64,
        \\  "num_attention_heads": 64,
        \\  "num_key_value_heads": 8,
        \\  "head_dim": 128,
        \\  "num_dense_blocks": 1,
        \\  "first_dense_intermediate_size": 32768,
        \\  "moe_intermediate_size": 4096,
        \\  "shared_intermediate_size": 8192,
        \\  "num_experts": 256,
        \\  "num_experts_per_tok": 8,
        \\  "moe_routed_scaling_factor": 2.8284271247461903,
        \\  "global_attention_every_n_layers": 4,
        \\  "local_attention_window": 512,
        \\  "global_attention_scale": null,
        \\  "rms_norm_eps": 1e-12,
        \\  "rope_theta": 1000000.0,
        \\  "quantization_config": {"quant_method": "mxfp4"}
        \\}
    ;
    const c = try Config.parse(std.testing.allocator, json);
    try std.testing.expectEqual(@as(usize, 64), c.layers);
    try std.testing.expectEqual(@as(usize, 256), c.experts);
    try std.testing.expect(c.isDense(0));
    try std.testing.expect(!c.isDense(1));
    try std.testing.expect(!c.isGlobal(0));
    try std.testing.expect(c.isGlobal(3));
    try std.testing.expect(c.isGlobal(63));
}
