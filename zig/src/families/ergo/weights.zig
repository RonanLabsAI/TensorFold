//! Amazon Ergo 1.1T CUDA weights loader:
//! - Host-resident FP32 `tok_embeddings` (saves 8 GiB VRAM per rank).
//! - TP-sharded BF16 linears (`wqkv`, `wo`, dense `up`/`down`, `shared_up`/`shared_down`, `lm_head`).
//! - EP-sharded zero-repack MXFP4 routed experts (`up_proj`, `down_proj` + E8M0 scales) + per-expert F32 RMSNorm.
//! - Supports layer slicing `[first_layer .. last_layer)` for single-GPU checks and Stage 6A 4-GPU tail split.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const Config = @import("config.zig").Config;

const DeviceBuffer = cuda.DeviceBuffer;
const Weight = cuda.qmmf.Weight;

pub const Layer = struct {
    index: usize,
    is_dense: bool,
    is_global: bool,
    attention_norm: u64, // f32 [D]
    wqkv: Weight, // bf16 [(H/W + 2*HK/W)*128, D]
    q_norm: u64, // f32 [128]
    k_norm: u64, // f32 [128]
    wo: Weight, // bf16 [D, H/W * 128]
    post_attn_norm: u64, // f32 [D]
    post_attn_gate: u64, // f32 [D]
    ffn_norm: u64, // f32 [D]
    post_ffn_norm: u64, // f32 [D]
    post_ffn_gate: u64, // f32 [D]
    // Dense MLP (layer 0):
    dense_up: Weight = undefined, // bf16 [dense_inter/W, D]
    dense_down: Weight = undefined, // bf16 [D, dense_inter/W]
    // MoE (layers 1..63):
    router: Weight = undefined, // bf16 [E, D] (transposed from [D, E])
    router_bias: u64 = 0, // f32 [E]
    experts: cuda.experts.Layer = undefined, // MXFP4 EP shard [E/W]
    expert_norm: u64 = 0, // f32 [E/W, D]
    shared_up: Weight = undefined, // bf16 [shared_inter/W, D] (transposed from [D, shared_inter])
    shared_down: Weight = undefined, // bf16 [D, shared_inter/W] (transposed from [shared_inter, D])
    shared_norm: u64 = 0, // f32 [D]
};

pub const LoadOpts = struct {
    rank: usize = 0,
    world: usize = 1,
    first_layer: usize = 0,
    last_layer: ?usize = null,
    load_embed: bool = true,
    load_head: bool = true,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    config: Config,
    rank: usize,
    world: usize,
    first_layer: usize,
    last_layer: usize,
    /// Host-resident F32 embedding table [V, D] mapped directly from safetensors (saves 8 GiB VRAM + 8 GiB RAM).
    embed_host: []align(1) const f32 = &.{},
    embed_file: ?core.safetensors.File = null,
    io: ?std.Io = null,
    norm: u64 = 0, // f32 [D] (0 when !load_head)
    head: ?Weight = null, // bf16 [V/W, D] (null when !load_head)
    layers: []Layer = &.{},
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    bytes: usize = 0,

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        w.gpa.free(w.layers);
        if (w.embed_file) |*f| f.close(w.io.?);
        w.* = undefined;
    }

    fn upload(w: *Weights, d: *const cuda.Driver, bytes: []const u8) !u64 {
        var b = try DeviceBuffer.fromHost(d, bytes);
        errdefer b.free();
        try w.buffers.append(w.gpa, b);
        w.bytes += bytes.len;
        return b.ptr;
    }

    fn packAndUploadBf16(w: *Weights, d: *const cuda.Driver, src: []const u16, n: usize, k: usize) !Weight {
        const npad = cuda.modelopt.padded(n);
        const packed_buf = try w.gpa.alloc(u16, npad * k);
        defer w.gpa.free(packed_buf);
        cuda.qmmf.packBf16(packed_buf, src, n, k);
        const ptr = try w.upload(d, std.mem.sliceAsBytes(packed_buf));
        return cuda.modelopt.bf16Weight(ptr, n, k);
    }

    fn packAndUploadBf16Bytes(w: *Weights, d: *const cuda.Driver, raw: []const u8, n: usize, k: usize) !Weight {
        const aligned = try w.gpa.alloc(u16, n * k);
        defer w.gpa.free(aligned);
        @memcpy(std.mem.sliceAsBytes(aligned), raw);
        return w.packAndUploadBf16(d, aligned, n, k);
    }
};

fn need(ck: *core.checkpoint.Checkpoint, name: []const u8) !core.checkpoint.Tensor {
    return ck.get(name) catch {
        std.log.err("ergo: missing checkpoint tensor {s}", .{name});
        return error.MissingTensor;
    };
}

fn fmtName(buf: []u8, comptime fmt: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch unreachable;
}

/// Copies a BF16 tensor [rows, cols] transposed to [cols, rows] and slices output rows [row0 .. row0 + out_rows).
fn transposeSliceRowsBf16(gpa: std.mem.Allocator, raw: []const u8, src_rows: usize, src_cols: usize, row0: usize, out_rows: usize) ![]u16 {
    const out = try gpa.alloc(u16, out_rows * src_rows);
    const src = std.mem.bytesAsSlice(u16, @as([]align(1) const u8, raw));
    for (0..src_rows) |r| {
        const base = r * src_cols + row0;
        for (0..out_rows) |c| {
            out[c * src_rows + r] = src[base + c];
        }
    }
    return out;
}

/// Copies a BF16 tensor [rows, cols] transposed to [cols, rows] and slices input cols [col0 .. col0 + out_cols).
fn transposeSliceColsBf16(gpa: std.mem.Allocator, raw: []const u8, _: usize, src_cols: usize, col0: usize, out_cols: usize) ![]u16 {
    const out = try gpa.alloc(u16, src_cols * out_cols);
    const src = std.mem.bytesAsSlice(u16, @as([]align(1) const u8, raw));
    for (0..out_cols) |r| {
        const base = (col0 + r) * src_cols;
        for (0..src_cols) |c| {
            out[c * out_cols + r] = src[base + c];
        }
    }
    return out;
}

/// Slices input columns [col0 .. col0 + out_cols) from row-major BF16 [rows, cols].
fn sliceColsBf16(gpa: std.mem.Allocator, raw: []const u8, rows: usize, cols: usize, col0: usize, out_cols: usize) ![]u16 {
    const out = try gpa.alloc(u16, rows * out_cols);
    const src = std.mem.bytesAsSlice(u16, @as([]align(1) const u8, raw));
    for (0..rows) |r| {
        @memcpy(out[r * out_cols ..][0..out_cols], src[r * cols + col0 ..][0..out_cols]);
    }
    return out;
}

/// Slices Q, K, V head blocks for rank of world from fused `wqkv` [ (H + 2*HK)*D_h, D ].
fn sliceWqkvBf16(gpa: std.mem.Allocator, raw: []const u8, c: Config, rank: usize, world: usize) ![]u16 {
    const lh = c.localHeads(world);
    const lhk = c.localKvHeads(world);
    const dh = c.head_dim;
    const d = c.hidden;
    const q_rows = lh * dh;
    const kv_rows = lhk * dh;
    const total_rows = q_rows + 2 * kv_rows;
    const out = try gpa.alloc(u16, total_rows * d);
    const src = std.mem.bytesAsSlice(u16, @as([]align(1) const u8, raw));

    const q_off = (rank * q_rows) * d;
    const k_base = (c.heads * dh) * d;
    const k_off = k_base + (rank * kv_rows) * d;
    const v_base = ((c.heads + c.kv_heads) * dh) * d;
    const v_off = v_base + (rank * kv_rows) * d;

    @memcpy(out[0 .. q_rows * d], src[q_off ..][0 .. q_rows * d]);
    @memcpy(out[q_rows * d ..][0 .. kv_rows * d], src[k_off ..][0 .. kv_rows * d]);
    @memcpy(out[(q_rows + kv_rows) * d ..][0 .. kv_rows * d], src[v_off ..][0 .. kv_rows * d]);
    return out;
}

pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8, opts: LoadOpts) !Weights {
    const c = try Config.read(gpa, io, dir);
    if (opts.world != 1 and opts.world != 2) return error.UnsupportedErgoWorld;
    if (opts.rank >= opts.world) return error.BadRank;
    const last = @min(opts.last_layer orelse c.layers, c.layers);
    if (opts.first_layer > last) return error.BadLayerRange;

    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
    defer core.checkpoint.cache.close(&ck);

    var w: Weights = .{
        .gpa = gpa,
        .config = c,
        .rank = opts.rank,
        .world = opts.world,
        .first_layer = opts.first_layer,
        .last_layer = last,
    };
    errdefer w.deinit();

    if (opts.load_embed) {
        const count = c.vocab * c.hidden;
        for (ck.files.items) |*f| if (f.get("tok_embeddings.weight") != null) {
            w.embed_file = try core.safetensors.File.open(gpa, io, f.path);
            w.io = io;
            break;
        };
        const emb = (if (w.embed_file) |*ef| ef.get("tok_embeddings.weight") else null) orelse return error.MissingTensor;
        if (emb.bytes.len != count * 4) return error.UnexpectedShape;
        w.embed_host = std.mem.bytesAsSlice(f32, @as([]align(1) const u8, emb.bytes));
    }

    const n_layers = last - opts.first_layer;
    w.layers = try gpa.alloc(Layer, n_layers);
    const local_e = c.localExperts(opts.world);
    const ep_start = opts.rank * local_e;
    var nb: [160]u8 = undefined;

    for (0..n_layers) |li| {
        const idx = opts.first_layer + li;
        var L: Layer = .{
            .index = idx,
            .is_dense = c.isDense(idx),
            .is_global = c.isGlobal(idx),
            .attention_norm = try w.upload(d, (try need(&ck, fmtName(&nb, "layers.{d}.attention_norm.weight", .{idx}))).bytes),
            .wqkv = undefined,
            .q_norm = try w.upload(d, (try need(&ck, fmtName(&nb, "layers.{d}.attention.q_norm.weight", .{idx}))).bytes),
            .k_norm = try w.upload(d, (try need(&ck, fmtName(&nb, "layers.{d}.attention.k_norm.weight", .{idx}))).bytes),
            .wo = undefined,
            .post_attn_norm = try w.upload(d, (try need(&ck, fmtName(&nb, "layers.{d}.post_attention_norm.weight", .{idx}))).bytes),
            .post_attn_gate = try w.upload(d, (try need(&ck, fmtName(&nb, "layers.{d}.post_attention_residual.scale", .{idx}))).bytes),
            .ffn_norm = try w.upload(d, (try need(&ck, fmtName(&nb, "layers.{d}.ffn_norm.weight", .{idx}))).bytes),
            .post_ffn_norm = try w.upload(d, (try need(&ck, fmtName(&nb, "layers.{d}.post_ffn_norm.weight", .{idx}))).bytes),
            .post_ffn_gate = try w.upload(d, (try need(&ck, fmtName(&nb, "layers.{d}.post_ffn_residual.scale", .{idx}))).bytes),
        };

        // Attention projections
        const wqkv_t = try need(&ck, fmtName(&nb, "layers.{d}.attention.wqkv.weight", .{idx}));
        const qkv_rows = (c.localHeads(opts.world) + 2 * c.localKvHeads(opts.world)) * c.head_dim;
        const wqkv_slice = try sliceWqkvBf16(gpa, wqkv_t.bytes, c, opts.rank, opts.world);
        defer gpa.free(wqkv_slice);
        L.wqkv = try w.packAndUploadBf16(d, wqkv_slice, qkv_rows, c.hidden);

        const wo_t = try need(&ck, fmtName(&nb, "layers.{d}.attention.wo.weight", .{idx}));
        const local_q = c.localHeads(opts.world) * c.head_dim;
        const wo_slice = try sliceColsBf16(gpa, wo_t.bytes, c.hidden, c.heads * c.head_dim, opts.rank * local_q, local_q);
        defer gpa.free(wo_slice);
        L.wo = try w.packAndUploadBf16(d, wo_slice, c.hidden, local_q);

        if (L.is_dense) {
            const local_di = c.dense_intermediate / opts.world;
            const up_t = try need(&ck, fmtName(&nb, "layers.{d}.feed_forward.up.weight", .{idx}));
            const up_bytes = local_di * c.hidden * 2;
            L.dense_up = try w.packAndUploadBf16Bytes(d, up_t.bytes[opts.rank * up_bytes ..][0..up_bytes], local_di, c.hidden);

            const dn_t = try need(&ck, fmtName(&nb, "layers.{d}.feed_forward.down.weight", .{idx}));
            const dn_slice = try sliceColsBf16(gpa, dn_t.bytes, c.hidden, c.dense_intermediate, opts.rank * local_di, local_di);
            defer gpa.free(dn_slice);
            L.dense_down = try w.packAndUploadBf16(d, dn_slice, c.hidden, local_di);
        } else {
            // Router: gate_kernel is stored [hidden, experts] -> transpose to [experts, hidden]
            const rk_t = try need(&ck, fmtName(&nb, "layers.{d}.feed_forward.gate_kernel", .{idx}));
            const rk_tr = try transposeSliceRowsBf16(gpa, rk_t.bytes, c.hidden, c.experts, 0, c.experts);
            defer gpa.free(rk_tr);
            L.router = try w.packAndUploadBf16(d, rk_tr, c.experts, c.hidden);
            L.router_bias = try w.upload(d, (try need(&ck, fmtName(&nb, "layers.{d}.feed_forward.router_bias", .{idx}))).bytes);

            // Routed MXFP4 experts (EP slice [ep_start .. ep_start + local_e) directly, zero repack!)
            const up_t = try need(&ck, fmtName(&nb, "layers.{d}.feed_forward.up_proj", .{idx}));
            const ups_t = try need(&ck, fmtName(&nb, "layers.{d}.feed_forward.up_proj_scale", .{idx}));
            const dn_t = try need(&ck, fmtName(&nb, "layers.{d}.feed_forward.down_proj", .{idx}));
            const dns_t = try need(&ck, fmtName(&nb, "layers.{d}.feed_forward.down_proj_scale", .{idx}));
            const en_t = try need(&ck, fmtName(&nb, "layers.{d}.feed_forward.expert_output_norm.scale", .{idx}));

            const up_per = c.moe_intermediate * (c.hidden / 2);
            const ups_per = c.moe_intermediate * (c.hidden / 32);
            const dn_per = c.hidden * (c.moe_intermediate / 2);
            const dns_per = c.hidden * (c.moe_intermediate / 32);
            const en_per = c.hidden * 4;

            L.experts = .{
                .format = .mxfp4,
                .up = try w.upload(d, up_t.bytes[ep_start * up_per ..][0 .. local_e * up_per]),
                .up_scale = try w.upload(d, ups_t.bytes[ep_start * ups_per ..][0 .. local_e * ups_per]),
                .down = try w.upload(d, dn_t.bytes[ep_start * dn_per ..][0 .. local_e * dn_per]),
                .down_scale = try w.upload(d, dns_t.bytes[ep_start * dns_per ..][0 .. local_e * dns_per]),
                .width = c.moe_intermediate,
                .dims = c.hidden,
                .experts = local_e,
                .relu2 = true,
            };
            L.expert_norm = try w.upload(d, en_t.bytes[ep_start * en_per ..][0 .. local_e * en_per]);

            // Shared expert: stored transposed [in, out] -> transpose & TP-shard
            const local_si = c.shared_intermediate / opts.world;
            const su_t = try need(&ck, fmtName(&nb, "layers.{d}.feed_forward.shared_up_proj", .{idx}));
            const su_tr = try transposeSliceRowsBf16(gpa, su_t.bytes, c.hidden, c.shared_intermediate, opts.rank * local_si, local_si);
            defer gpa.free(su_tr);
            L.shared_up = try w.packAndUploadBf16(d, su_tr, local_si, c.hidden);

            const sd_t = try need(&ck, fmtName(&nb, "layers.{d}.feed_forward.shared_down_proj", .{idx}));
            const sd_tr = try transposeSliceColsBf16(gpa, sd_t.bytes, c.shared_intermediate, c.hidden, opts.rank * local_si, local_si);
            defer gpa.free(sd_tr);
            L.shared_down = try w.packAndUploadBf16(d, sd_tr, c.hidden, local_si);

            L.shared_norm = try w.upload(d, (try need(&ck, fmtName(&nb, "layers.{d}.feed_forward.shared_expert_output_norm.scale", .{idx}))).bytes);
        }

        w.layers[li] = L;
        if (li % 8 == 0 or li + 1 == n_layers) {
            std.log.info("ergo[rank={d}/{d}]: loaded layer {d} ({d}/{d}), resident {d:.2} GiB", .{ opts.rank, opts.world, idx, li + 1, n_layers, @as(f64, @floatFromInt(w.bytes)) / (1024.0 * 1024.0 * 1024.0) });
        }
    }

    if (opts.load_head) {
        w.norm = try w.upload(d, (try need(&ck, "norm.weight")).bytes);
        const head_t = try need(&ck, "output.weight");
        const local_v = c.localVocab(opts.world);
        const head_bytes = local_v * c.hidden * 2;
        w.head = try w.packAndUploadBf16Bytes(d, head_t.bytes[opts.rank * head_bytes ..][0..head_bytes], local_v, c.hidden);
    }

    return w;
}
