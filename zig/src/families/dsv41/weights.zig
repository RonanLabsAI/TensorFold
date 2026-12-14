//! One rank's weights on the GPU in the served engine's layouts (weights.py, exl3/linear.py, exl3/experts.py): EXL3
//! linears in strips, each layer's experts in one trellis buffer with pointer, width and scale tables, the rest as the
//! loader keeps it. Every device tensor is listed by the Python engine's name for digests against its weights.
const std = @import("std");
const cuda = @import("cuda");
const Config = @import("config.zig").Config;
const plan = @import("plan.zig");
const rank_cache = @import("rank_cache.zig");
const checkpoint = @import("checkpoint.zig");
const dio = @import("core").direct_io;

/// The largest stretch of the rank cache read whole for one layer's experts.
const max_span = 10 << 30;
/// The size of one direct read within such a stretch.
const span_piece = 64 << 20;

/// Per-layer routed MXFP4 expert buffer size at world == 1 (384 experts * 3 * (2304*2560 + 2304*160)).
pub const mxfp4_layer_bytes_w1: u64 = 7_219_445_760;
/// Single routed MXFP4 expert size at world == 1 (18.80 MB).
pub const mxfp4_expert_bytes_w1: u64 = mxfp4_layer_bytes_w1 / 384;
/// Embedding table size (`embed.weight`, [129280, 5120] bf16 = 1.233 GiB).
pub const embed_bytes_w1: u64 = 129_280 * 5_120 * 2;

/// Which routed experts go to Grace when a layer splits: `tail` (highest ids), `bias_hi` (highest gate.bias),
/// `bias_lo`, or `profile` (the default: fewest measured decode activations, from TF_DS_HOST_EXPERT_PROFILE or the
/// embedded DeepSeek-V4.1-Flash profile; bias_hi breaks ties and stands in where no profile fits the checkpoint).
/// Out of sample the embedded profile sends 3.0% of decode expert fetches to Grace at 70/384 host experts, against
/// 13.7% for bias_hi (18.2% uniform); on a multilingual set, 8.8% against 12.4%.
pub const HostExpertPolicy = enum { tail, bias_hi, bias_lo, profile };

/// The embedded activation profile (expert_profile_v41_flash.txt) and the checkpoint shape it was measured on.
pub const default_profile = @embedFile("expert_profile_v41_flash.txt");
pub const default_profile_layers: usize = 40;
pub const default_profile_experts: usize = 384;

pub const HostPlan = struct {
    whole_layers: usize = 0,
    per_layer: usize = 0,
    host_draft_experts: usize = 0,
    host_embed: bool = false,

    pub fn hostExpertsForLayer(p: HostPlan, layer_idx: usize, total_layers: usize, n_experts: usize) usize {
        if (p.whole_layers > 0) return if (layer_idx >= total_layers -| p.whole_layers) n_experts else 0;
        return @min(p.per_layer, n_experts);
    }

    pub fn overflowBytesW1(p: HostPlan, total_layers: usize, n_experts: usize) u64 {
        return p.overflowBytesW1WithDraft(total_layers, n_experts, 0);
    }

    pub fn overflowBytesW1WithDraft(p: HostPlan, total_layers: usize, n_experts: usize, draft_layers: usize) u64 {
        const exp_bytes: u64 = if (p.whole_layers > 0)
            @as(u64, @min(p.whole_layers, total_layers)) * mxfp4_layer_bytes_w1
        else
            @as(u64, total_layers) * @as(u64, @min(p.per_layer, n_experts)) * mxfp4_expert_bytes_w1;
        const draft_bytes: u64 = @as(u64, draft_layers) * @as(u64, p.host_draft_experts) * mxfp4_expert_bytes_w1;
        return exp_bytes + draft_bytes + (if (p.host_embed) embed_bytes_w1 else 0);
    }
};

/// Grace NVLink-C2C pinned zero-copy overflow plan for single-station TP=1 (`fp8-mxfp4`).
/// Defaults to per-expert split (61 host target experts/layer + 128/128 DSpark draft experts in Grace with drafts,
/// or 60 host target experts/layer without drafts, plus `embed.weight` in Grace), tunable via
/// `TF_DS_HOST_EXPERTS_PER_LAYER=N`, `TF_DS_HOST_EXPERT_LAYERS=H`, `TF_DS_HOST_DRAFT_EXPERTS=D`, and `TF_DS_HOST_EMBED=0|1`.
pub fn hostPlan(world: u32, quant: @import("config.zig").QuantFormat, layers: usize, n_experts: usize, drafts: bool) HostPlan {
    if (quant != .fp8_mxfp4) return .{};
    const host_embed = if (std.c.getenv("TF_DS_HOST_EMBED")) |v| blk: {
        const s = std.mem.span(v);
        break :blk if (s.len > 0) !std.mem.eql(u8, s, "0") else (world == 1);
    } else (world == 1);
    const default_draft_host: usize = 0;
    const host_draft_experts: usize = if (drafts) (if (std.c.getenv("TF_DS_HOST_DRAFT_EXPERTS")) |v| blk: {
        const s = std.mem.span(v);
        break :blk if (s.len > 0) @min(std.fmt.parseInt(usize, s, 10) catch default_draft_host, 128) else default_draft_host;
    } else default_draft_host) else 0;
    if (std.c.getenv("TF_DS_HOST_EXPERT_LAYERS")) |v| {
        const s = std.mem.span(v);
        if (s.len > 0) return .{ .whole_layers = @min(std.fmt.parseInt(usize, s, 10) catch 0, layers), .per_layer = 0, .host_draft_experts = host_draft_experts, .host_embed = host_embed };
    }
    if (std.c.getenv("TF_DS_HOST_EXPERTS_PER_LAYER")) |v| {
        const s = std.mem.span(v);
        if (s.len > 0) return .{ .whole_layers = 0, .per_layer = @min(std.fmt.parseInt(usize, s, 10) catch 0, n_experts), .host_draft_experts = host_draft_experts, .host_embed = host_embed };
    }
    const vision_extra: usize = if (world == 1 and drafts) blk: {
        if (std.c.getenv("TF_DS_VISION")) |v| {
            if (std.mem.eql(u8, std.mem.span(v), "0")) break :blk 0;
        }
        break :blk 4; // Reserve ~3 GiB HBM for ViT tower + aligner when vision is enabled
    } else 0;
    const default_per_layer: usize = if (!drafts) 60 else blk: {
        // Each 128/128 draft layer shifted to Grace frees ~3*128/40 = 9.6 target experts/layer of HBM.
        const saved: usize = (host_draft_experts * 3) / @max(layers, 1);
        break :blk (@as(usize, 70) + vision_extra) -| @min(saved, @as(usize, 9));
    };
    if (world == 1) return .{ .whole_layers = 0, .per_layer = @min(default_per_layer, n_experts), .host_draft_experts = host_draft_experts, .host_embed = host_embed };
    return .{ .host_draft_experts = host_draft_experts, .host_embed = host_embed };
}

/// Single-station 1x GB300 TP=1 (fp8-mxfp4) lane core round costs by rows (TF_DS_ROUND_MS unset): forward ms of a
/// round of 1..64 rows. Recalibrated for V17 with all 128 drafter experts resident in HBM (5.95 ms at 1 row,
/// 8.55 at 5, 13.50 at 16, 19.90 at 32, 32.70 at 64).
pub const tp1_round_ms = [_]f64{
    5.95,  6.60,  7.25,  7.90,  8.55,  9.00,  9.45,  9.90,
    10.35, 10.80, 11.25, 11.70, 12.15, 12.60, 13.05, 13.50,
    13.90, 14.30, 14.70, 15.10, 15.50, 15.90, 16.30, 16.70,
    17.10, 17.50, 17.90, 18.30, 18.70, 19.10, 19.50, 19.90,
    20.30, 20.70, 21.10, 21.50, 21.90, 22.30, 22.70, 23.10,
    23.50, 23.90, 24.30, 24.70, 25.10, 25.50, 25.90, 26.30,
    26.70, 27.10, 27.50, 27.90, 28.30, 28.70, 29.10, 29.50,
    29.90, 30.30, 30.70, 31.10, 31.50, 31.90, 32.30, 32.70,
};
/// Its per-step draft cost with all 128 drafter experts in HBM (TF_DS_DRAFT_MS unset; passed as `.mtp_step_ms`).
pub const tp1_draft_ms: f64 = 0.35;

pub fn hostExpertPolicy() HostExpertPolicy {
    if (std.c.getenv("TF_DS_HOST_EXPERT_POLICY")) |v| {
        const s = std.mem.span(v);
        if (std.mem.eql(u8, s, "tail")) return .tail;
        if (std.mem.eql(u8, s, "bias_lo")) return .bias_lo;
        if (std.mem.eql(u8, s, "bias_hi")) return .bias_hi;
        if (std.mem.eql(u8, s, "profile")) return .profile;
    }
    return .profile;
}

/// TF_DS_HOT_SWAP: 1 moves hot Grace experts into HBM3e (and cold ones out) between decode rounds, `count` only
/// counts each layer's Grace share of the experts used; 0: off. Unset: ON (mode 1) on single-station TP=1 with a
/// Grace expert split (host_e > 0) -- bit-exact across V11-V13 and cuts Grace fetches 4x -- off otherwise
/// (world > 1 has host_e == 0). TF_DS_HOT_SWAP_PERIOD: decode rounds between a layer's swap plans (default 64).
pub const HotSwap = struct {
    mode: u32 = 0, // 0 off, 1 swap, 2 count
    period: u32 = 64,

    /// Pure resolution of the TF_DS_HOT_SWAP / TF_DS_HOT_SWAP_PERIOD texts for a split.
    pub fn resolve(text: ?[]const u8, period_text: ?[]const u8, world: u32, has_host_experts: bool) HotSwap {
        var h: HotSwap = .{};
        if (text) |t| {
            h.mode = if (std.mem.eql(u8, t, "1")) 1 else if (std.mem.eql(u8, t, "count")) 2 else 0;
        } else if (world == 1 and has_host_experts) {
            h.mode = 1;
        }
        if (period_text) |t| h.period = std.fmt.parseInt(u32, t, 10) catch 64;
        if (h.period == 0) h.period = 64;
        return h;
    }

    pub fn fromEnvFor(world: u32, has_host_experts: bool) HotSwap {
        return resolve(
            if (std.c.getenv("TF_DS_HOT_SWAP")) |v| std.mem.span(v) else null,
            if (std.c.getenv("TF_DS_HOT_SWAP_PERIOD")) |v| std.mem.span(v) else null,
            world,
            has_host_experts,
        );
    }

    pub fn fromEnv() HotSwap {
        return fromEnvFor(0, false);
    }
};

/// TF_DS_HOT_SWAP_STATS=<path>: every 2 s, each hot-swap layer's rounds, experts used, of them in Grace and swaps
/// (and the totals' Grace share) as text, read from the Grace-mapped counters the grouping kernel mirrors.
pub const HotStats = struct {
    path: [:0]u8,
    stats: [*]volatile u64, // [layers][4]
    layers: usize,

    fn run(hs: *const HotStats) void {
        const gpa = std.heap.page_allocator;
        const buf = gpa.alloc(u8, hs.layers * 96 + 256) catch return;
        defer gpa.free(buf);
        var tmp_buf: [1100]u8 = undefined;
        const tmp = std.fmt.bufPrintSentinel(&tmp_buf, "{s}.part", .{hs.path}, 0) catch return;
        while (true) {
            const ts: std.c.timespec = .{ .sec = 2, .nsec = 0 };
            _ = std.c.nanosleep(&ts, null);
            const text = hs.format(buf) catch continue;
            const fd = std.c.open(tmp, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
            if (fd < 0) continue;
            var done: usize = 0;
            while (done < text.len) {
                const n = std.c.write(fd, text.ptr + done, text.len - done);
                if (n <= 0) break;
                done += @intCast(n);
            }
            _ = std.c.close(fd);
            if (done == text.len) _ = std.c.rename(tmp, hs.path);
        }
    }

    fn format(hs: *const HotStats, buf: []u8) ![]u8 {
        var at: usize = 0;
        var tot = [4]u64{ 0, 0, 0, 0 };
        for (0..hs.layers) |li| for (0..4) |k| {
            tot[k] += hs.stats[li * 4 + k];
        };
        const share: f64 = if (tot[1] > 0) 100.0 * @as(f64, @floatFromInt(tot[2])) / @as(f64, @floatFromInt(tot[1])) else 0;
        at += (try std.fmt.bufPrint(buf[at..], "# dsv41 hot swap: layer rounds used grace swaps; total grace share {d:.2}% swaps {d}\n", .{ share, tot[3] })).len;
        for (0..hs.layers) |li| {
            const v = hs.stats[li * 4 ..][0..4];
            at += (try std.fmt.bufPrint(buf[at..], "{d} {d} {d} {d} {d}\n", .{ li, v[0], v[1], v[2], v[3] })).len;
        }
        return buf[0..at];
    }
};

/// Measured routed-expert activations by layer (TF_DS_HOST_EXPERT_PROFILE, written by TF_DS_DUMP_EXPERT_COUNTS):
/// `u <layer> <count> * experts` lines (decode launches that used the expert; `t` lines, its tokens, stand in when a
/// layer has no `u` line). Other lines are ignored.
pub const ExpertProfile = struct {
    layers: usize,
    experts: usize,
    hits: []u64, // [layers][experts]
    have: []bool, // [layers]: a line for the layer was read

    pub fn layer(p: *const ExpertProfile, i: usize) ?[]const u64 {
        if (i >= p.layers or !p.have[i]) return null;
        return p.hits[i * p.experts ..][0..p.experts];
    }

    pub fn deinit(p: *ExpertProfile, gpa: std.mem.Allocator) void {
        gpa.free(p.hits);
        gpa.free(p.have);
    }

    pub fn parse(gpa: std.mem.Allocator, text: []const u8, layers: usize, experts: usize) !ExpertProfile {
        const hits = try gpa.alloc(u64, layers * experts);
        errdefer gpa.free(hits);
        @memset(hits, 0);
        const have = try gpa.alloc(bool, layers);
        errdefer gpa.free(have);
        @memset(have, false);
        const from_u = try gpa.alloc(bool, layers);
        defer gpa.free(from_u);
        @memset(from_u, false);
        var lines = std.mem.tokenizeScalar(u8, text, '\n');
        while (lines.next()) |line| {
            var it = std.mem.tokenizeAny(u8, line, " \t\r");
            const kind = it.next() orelse continue;
            const is_u = std.mem.eql(u8, kind, "u");
            if (!is_u and !std.mem.eql(u8, kind, "t")) continue;
            const li = std.fmt.parseInt(usize, it.next() orelse return error.BadExpertProfile, 10) catch return error.BadExpertProfile;
            if (li >= layers) continue;
            if (!is_u and from_u[li]) continue;
            const row = hits[li * experts ..][0..experts];
            for (row) |*h| h.* = std.fmt.parseInt(u64, it.next() orelse return error.BadExpertProfile, 10) catch return error.BadExpertProfile;
            have[li] = true;
            if (is_u) from_u[li] = true;
        }
        return .{ .layers = layers, .experts = experts, .hits = hits, .have = have };
    }
};

/// The whole file at `path` (gpa-owned), or null when it cannot be opened.
fn readFileC(gpa: std.mem.Allocator, path: [:0]const u8) !?[]u8 {
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return null;
    defer _ = std.c.close(fd);
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    var chunk: [1 << 16]u8 = undefined;
    while (true) {
        const n = std.c.read(fd, &chunk, chunk.len);
        if (n < 0) return error.BadExpertProfile;
        if (n == 0) break;
        try buf.appendSlice(gpa, chunk[0..@intCast(n)]);
    }
    return try buf.toOwnedSlice(gpa);
}

/// TF_DS_DUMP_EXPERT_COUNTS=<path>: every routed MXFP4 decode launch of the target layers adds, in Grace-mapped
/// counters, 1 to each expert it used (`u`) and its token count (`t`); a detached thread rewrites `path` every 2 s as
/// text (`u`/`t`/`s` lines a layer, `s` the expert -> slot map, slots >= hbm_e in Grace), the format
/// TF_DS_HOST_EXPERT_PROFILE reads. Counting never changes a result (its own kernel, integer atomics).
pub const CountDump = struct {
    path: [:0]u8,
    counts: [*]volatile u32, // [layers][experts][2]: uniq, tokens
    layers: usize,
    experts: usize,
    slots: []u16, // [layers][experts]
    hbm_e: []u32, // [layers]

    fn run(cd: *const CountDump) void {
        const gpa = std.heap.page_allocator;
        const cap = cd.layers * (3 * cd.experts * 12 + 64) + 256;
        const buf = gpa.alloc(u8, cap) catch return;
        defer gpa.free(buf);
        var tmp_buf: [1100]u8 = undefined;
        const tmp = std.fmt.bufPrintSentinel(&tmp_buf, "{s}.part", .{cd.path}, 0) catch return;
        while (true) {
            const ts: std.c.timespec = .{ .sec = 2, .nsec = 0 };
            _ = std.c.nanosleep(&ts, null);
            const text = cd.format(buf) catch continue;
            const fd = std.c.open(tmp, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
            if (fd < 0) continue;
            var done: usize = 0;
            while (done < text.len) {
                const n = std.c.write(fd, text.ptr + done, text.len - done);
                if (n <= 0) break;
                done += @intCast(n);
            }
            _ = std.c.close(fd);
            if (done == text.len) _ = std.c.rename(tmp, cd.path);
        }
    }

    fn format(cd: *const CountDump, buf: []u8) ![]u8 {
        var at: usize = 0;
        at += (try std.fmt.bufPrint(buf[at..], "# dsv41 routed expert counts v1: layers {d} experts {d}\n", .{ cd.layers, cd.experts })).len;
        for (0..cd.layers) |li| {
            for ([_]u8{ 'u', 't', 's' }) |kind| {
                at += (try std.fmt.bufPrint(buf[at..], "{c} {d}", .{ kind, li })).len;
                for (0..cd.experts) |e| {
                    const v: u64 = switch (kind) {
                        'u' => cd.counts[(li * cd.experts + e) * 2],
                        't' => cd.counts[(li * cd.experts + e) * 2 + 1],
                        else => cd.slots[li * cd.experts + e],
                    };
                    at += (try std.fmt.bufPrint(buf[at..], " {d}", .{v})).len;
                }
                if (kind == 's') at += (try std.fmt.bufPrint(buf[at..], " hbm_e {d}", .{cd.hbm_e[li]})).len;
                at += (try std.fmt.bufPrint(buf[at..], "\n", .{})).len;
            }
        }
        return buf[0..at];
    }
};

/// TF_DS_HOT_SWAP: per-layer state (HBM, zeroed) and Grace-mapped stats for every target layer with experts in both
/// HBM3e and Grace whose expert sizes the in-place exchange handles (whole 16-byte blocks, down K = width).
fn attachHotSwap(gpa: std.mem.Allocator, d: *const cuda.Driver, w: *Weights, layers: usize, experts: usize, hs: HotSwap) !void {
    if (experts > 512) return;
    const per = std.mem.alignForward(usize, 4 * (32 + experts), 256);
    var n: usize = 0;
    for (w.layers[0..layers]) |*lay| {
        const ex = &lay.experts;
        const mx = ex.mxfp4 orelse continue;
        const one = @as(usize, ex.width) * ex.dims / 32;
        if (mx.host_e > 0 and mx.hbm_e > 0 and ex.down_k == ex.width and ex.down_n == ex.dims and one % 16 == 0) n += 1;
    }
    if (n == 0) return;
    var sb = try cuda.DeviceBuffer.alloc(d, layers * per);
    errdefer sb.free();
    try sb.fill8(0, null);
    var hb = try cuda.DeviceBuffer.allocHostMapped(d, layers * 4 * @sizeOf(u64));
    errdefer hb.free();
    const host_stats: [*]volatile u64 = @ptrCast(@alignCast(hb.host_ptr.?));
    for (0..layers * 4) |k| host_stats[k] = 0;
    try w.buffers.append(gpa, sb);
    try w.buffers.append(gpa, hb);
    for (w.layers[0..layers], 0..) |*lay, li| {
        const ex = &lay.experts;
        if (ex.mxfp4) |*mx| {
            const one = @as(usize, ex.width) * ex.dims / 32;
            if (!(mx.host_e > 0 and mx.hbm_e > 0 and ex.down_k == ex.width and ex.down_n == ex.dims and one % 16 == 0)) continue;
            mx.hot = sb.ptr + li * per;
            mx.hot_stats = hb.ptr + li * 4 * @sizeOf(u64);
            mx.hot_layer = @intCast(li);
            mx.hot_mode = hs.mode;
            mx.hot_period = hs.period;
        }
    }
    if (std.c.getenv("TF_DS_HOT_SWAP_STATS")) |v| {
        const path = std.mem.span(v);
        if (path.len > 0) {
            const st = try std.heap.page_allocator.create(HotStats);
            st.* = .{ .path = try std.heap.page_allocator.dupeSentinel(u8, path, 0), .stats = host_stats, .layers = layers };
            const th = try std.Thread.spawn(.{}, HotStats.run, .{st});
            th.detach();
        }
    }
    std.log.info("dsv41: hot expert {s} on {d} layers (a plan every {d} rounds a layer)", .{ if (hs.mode == 1) "swaps" else "counts", n, hs.period });
}

/// Maps logical expert id `e in [0, n)` to physical slot: `slot < hbm_e` -> HBM3e[slot], `slot >= hbm_e` -> Host[slot - hbm_e].
/// `.profile` orders by `hits` (most -> HBM [0..hbm_e), fewest -> Host), ties by bias_hi order; without `hits` of
/// length n it is bias_hi.
pub fn buildExpertSlots(gpa: std.mem.Allocator, n: usize, host_e: usize, gate_b: ?[]const f32, hits: ?[]const u64, policy: HostExpertPolicy) ![]u16 {
    const slots = try gpa.alloc(u16, n);
    errdefer gpa.free(slots);
    const hbm_e = n - host_e;
    if (policy == .profile and host_e > 0 and hbm_e > 0 and hits != null and hits.?.len == n) {
        const order = try gpa.alloc(u16, n);
        defer gpa.free(order);
        for (0..n) |e| order[e] = @intCast(e);
        const PCtx = struct {
            h: []const u64,
            b: ?[]const f32,
            fn lessThan(ctx: @This(), a: u16, c: u16) bool {
                if (ctx.h[a] != ctx.h[c]) return ctx.h[a] > ctx.h[c];
                if (ctx.b) |b| if (b[a] != b[c]) return b[a] < b[c];
                return a < c;
            }
        };
        const gb: ?[]const f32 = if (gate_b != null and gate_b.?.len == n) gate_b.? else null;
        std.mem.sort(u16, order, PCtx{ .h = hits.?, .b = gb }, PCtx.lessThan);
        for (order, 0..) |e, slot| slots[e] = @intCast(slot);
        return slots;
    }
    if (policy == .tail or host_e == 0 or hbm_e == 0 or gate_b == null or gate_b.?.len != n) {
        for (0..n) |e| slots[e] = @intCast(e);
        return slots;
    }
    const order = try gpa.alloc(u16, n);
    defer gpa.free(order);
    for (0..n) |e| order[e] = @intCast(e);
    const Ctx = struct {
        b: []const f32,
        asc: bool,
        fn lessThan(ctx: @This(), a: u16, c: u16) bool {
            const ba = ctx.b[a];
            const bc = ctx.b[c];
            if (ba == bc) return a < c;
            return if (ctx.asc) ba < bc else ba > bc;
        }
    };
    // bias_hi: lowest gate_b (hottest during aux-loss-free balancing) -> HBM [0..hbm_e); highest gate_b (coldest) -> Host [hbm_e..n)
    // bias_lo: highest gate_b -> HBM [0..hbm_e); lowest gate_b -> Host [hbm_e..n)
    std.mem.sort(u16, order, Ctx{ .b = gate_b.?, .asc = (policy != .bias_lo) }, Ctx.lessThan);
    for (order, 0..) |e, slot| slots[e] = @intCast(slot);
    return slots;
}

/// An EXL3 linear (is_fp8 == false: trellis words, suh, svh), or an official FP8/BF16 linear (is_fp8 == true:
/// words = [N, K] E4M3 or BF16 row-major, suh = [N/32, K/32] UE8M0 scale or 0 for BF16, optional cached bf16 [N, K]).
pub const Linear = struct { words: u64, suh: u64, svh: u64, k: u32, n: u32, k2: u32, plan_n: u32 = 0, is_fp8: bool = false, bf16: u64 = 0 };

/// A layer's wo_a BF16 caches in one contiguous run, group after group with no padding (each group's step
/// n * k * 2 bytes, uniform k and n): the layout prompt.grouped's single-launch strided-batched GEMM needs
/// (fp8_linear.buildDenseBf16 packs them so). False when any group has no BF16 cache.
pub fn woaBf16Contiguous(lay: Layer) bool {
    const gs = lay.wo_a[0..lay.groups];
    if (gs.len == 0) return false;
    const k0 = gs[0].k;
    const n0 = gs[0].n;
    if (gs[0].bf16 == 0) return false;
    const step: u64 = @as(u64, k0) * n0 * 2;
    for (gs, 0..) |wo, i| {
        if (wo.k != k0 or wo.n != n0 or wo.bf16 != gs[0].bf16 + i * step) return false;
    }
    return true;
}

test "woaBf16Contiguous: one unpadded run, uniform groups, every group cached" {
    var lay: Layer = undefined; // woaBf16Contiguous reads groups and wo_a alone
    lay.groups = 4;
    const base: u64 = 0x1_0000_0000;
    const step: u64 = 1024 * 4096 * 2;
    for (0..4) |g| lay.wo_a[g] = .{ .words = 0, .suh = 0, .svh = 0, .k = 4096, .n = 1024, .k2 = 0, .bf16 = base + g * step };
    try std.testing.expect(woaBf16Contiguous(lay));
    lay.wo_a[2].bf16 += 256; // padded: no longer one run
    try std.testing.expect(!woaBf16Contiguous(lay));
    lay.wo_a[2].bf16 -= 256;
    lay.wo_a[1].bf16 = 0; // a group without a cache
    try std.testing.expect(!woaBf16Contiguous(lay));
    lay.wo_a[1].bf16 = base + step;
    lay.wo_a[3].n = 512; // a group of another shape
    try std.testing.expect(!woaBf16Contiguous(lay));
}

/// Official DeepSeek-V4.1 MXFP4 routed experts + FP8 shared expert, packed into HBM3e and optional Grace NVLink-C2C buffers.
pub const Mxfp4Experts = struct {
    w1_codes: u64, // [hbm_e, I, D/2] u8 (0 when hbm_e == 0)
    w1_scales: u64, // [hbm_e, I, D/32] u8
    w3_codes: u64, // [hbm_e, I, D/2] u8
    w3_scales: u64, // [hbm_e, I, D/32] u8
    w2_codes: u64, // [hbm_e, D, I/2] u8
    w2_scales: u64, // [hbm_e, D, I/32] u8
    host_w1_codes: u64 = 0, // [host_e, I, D/2] u8 in Grace pinned zero-copy host memory
    host_w1_scales: u64 = 0, // [host_e, I, D/32] u8
    host_w3_codes: u64 = 0, // [host_e, I, D/2] u8
    host_w3_scales: u64 = 0, // [host_e, I, D/32] u8
    host_w2_codes: u64 = 0, // [host_e, D, I/2] u8
    host_w2_scales: u64 = 0, // [host_e, D, I/32] u8
    expert_slot: u64 = 0, // [e_routed] u16: slot < hbm_e -> HBM[slot], slot >= hbm_e -> Host[slot - hbm_e]
    hbm_e: u32 = 0,
    host_e: u32 = 0,
    count_buf: u64 = 0, // TF_DS_DUMP_EXPERT_COUNTS: u32 [e_routed][2] (launches, tokens) Grace-mapped counters, else 0
    hot: u64 = 0, // TF_DS_HOT_SWAP: u32 [32 + e_routed] state in HBM (dsv41_hot in the kernels), else 0
    hot_stats: u64 = 0, // its u64 [4] Grace-mapped mirror: rounds, experts used, of them in Grace, swaps
    hot_layer: u32 = 0, // staggers the layers' swap plans
    hot_mode: u32 = 0, // 1 swaps, 2 counts only
    hot_period: u32 = 0, // decode rounds between a layer's swap plans
    sh_w1: Linear, // FP8 [I, D]
    sh_w3: Linear, // FP8 [I, D]
    sh_w2: Linear, // FP8 [D, I]
    e_routed: u32, // 384 (target) or 128 (MTP)
};

/// A layer's routed experts and its shared expert (the last entry), as exl3_experts.prepare lays them out. On a 2D node
/// (exl3/experts2d.py prepare) gate / up hold its intermediate blocks (width of the half's down_k) and down its
/// output columns (down_n of dims) over the half's whole intermediate.
pub const Experts = struct {
    trellis: u64, // gate trellises of every expert, then up, then down (pack_trellises)
    gate_ptr: u64, // int64 [E]
    up_ptr: u64,
    down_ptr: u64,
    gate_k2: u64, // int32 [E]: half-bits a value
    up_k2: u64,
    down_k2: u64,
    suh_g: u64, // fp16 [E, D]
    suh_u: u64,
    svh_g: u64, // fp16 [E, I]
    svh_u: u64,
    suh_d: u64, // fp16 [E, I]: down's input signs on the gate / up blocks here
    svh_d: u64, // fp16 [E, down_n]
    count: u32,
    dims: u32,
    width: u32,
    k2_gu: [2]u32,
    k2_d: [2]u32,
    down_k: u32, // down's K: the rank's whole intermediate (width but on a 2D node)
    down_n: u32, // down's output columns here (dims but on a 2D node)
    shared_gate: [2]u64 = .{ 0, 0 }, // the shared expert's gate trellis: its first byte and length (the paced L2 prefetch)
    shared_up: [2]u64 = .{ 0, 0 }, // its up and down trellises the same way (the served "moe" fork reads all three)
    shared_down: [2]u64 = .{ 0, 0 },
    rest: ?Rest = null, // TF_DS_2D_GU=parity: the ninth gate / up block of the experts whose parity is this pair's
    mxfp4: ?Mxfp4Experts = null,
};

/// experts2d.Rest2D: a parity split's rest columns (one 128-block of the rank's half, after both pairs' main blocks) of
/// the experts this node computes them for; every table [E] or [E, width] with zeros (no trellis) elsewhere.
pub const Rest = struct {
    gate_ptr: u64, // int64 [E]: trellis [D/16, width/16, *], 0 for an expert another node computes
    up_ptr: u64,
    gate_k2: u64, // int32 [E]
    up_k2: u64,
    svh_g: u64, // fp16 [E, width]
    svh_u: u64,
    suh_d: u64, // fp16 [E, width]: down's input signs on the rest block
    remap: u64, // int32 [E + 1]: e -> e when this node computes e's rest, else E (skipped by the grouping)
    owner: u64, // int32 [E + 1]: the pair computing e's rest (E -> 0)
    width: u32,
    k2_gu: [2]u32,
    mine: u32, // this node's pair
};

pub const Layer = struct {
    idx: u32,
    ratio: u8,
    hc_attn: [3]u64 = .{ 0, 0, 0 }, // fn [24, hc * d] f32, scale [3], base [24]
    hc_ffn: [3]u64 = .{ 0, 0, 0 },
    attn_norm: u64 = 0,
    ffn_norm: u64 = 0,
    wq_a: Linear = undefined,
    q_norm: u64 = 0,
    wq_b: Linear = undefined, // this rank's heads' columns
    wkv: Linear = undefined,
    kv_norm: u64 = 0,
    sink: u64 = 0, // this rank's heads, f32
    wo_a: [8]Linear = undefined, // this rank's groups (4 at TP2, 8 at TP1)
    groups: u32 = 4, // wo_a's entries loaded: the rank's groups, its pair's half of them on a 2D node
    wo_b: Linear = undefined, // this rank's groups' input rows (a 2D node: its pair's output columns of them)
    comp_wkv: ?Linear = null,
    comp_wgate: ?Linear = null,
    comp_norm: u64 = 0,
    idx_wq_b: ?Linear = null,
    idx_proj: u64 = 0, // [idx_heads, d] f32
    idx_proj_h: u64 = 0, // the same in fp16 (Model.__init__)
    idx_wk: ?Linear = null,
    idx_k_norm: u64 = 0,
    gate_w: u64 = 0, // [E, d] f16
    gate_w_bf16: u64 = 0, // optional load-time [E, d] bf16 cache for tcgen05 router gate (R > 32)
    gate_f: u64 = 0, // optional load-time [E, d] fp32 cache of gate_w (prompt moe: no per-chunk f16->f32 pass)
    gate_b: u64 = 0, // [E] f32
    gate_b_vl: u64 = 0, // [E] f32: the routing bias of image-span tokens (the checkpoint's extra gate_bias_vl)
    experts: Experts = undefined,
    engram_wkv: ?Linear = null, // this rank's hash columns' input rows
    engram_qk: u64 = 0, // q_weight * k_weight [hc, d] f32
};

pub const DSpark = struct { blocks: []Layer, main_proj: Linear, main_norm: u64, norm: u64, markov_embed: u64, markov_head: u64, conf: u64 };

/// A device tensor by the Python engine's dotted name.
pub const Named = struct { name: []u8, ptr: u64, len: usize };

pub const Weights = struct {
    gpa: std.mem.Allocator,
    embed: u64 = 0, // [V, d] bf16
    norm: u64 = 0,
    head: Linear = undefined, // this rank's vocabulary columns
    vocab_lo: usize = 0,
    vocab_hi: usize = 0,
    layers: []Layer = &.{},
    dspark: ?DSpark = null,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    named: std.ArrayList(Named) = .empty,
    bytes: u64 = 0,
    host_bytes: u64 = 0,

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        for (w.named.items) |n| w.gpa.free(n.name);
        w.buffers.deinit(w.gpa);
        w.named.deinit(w.gpa);
        if (w.dspark) |d| w.gpa.free(d.blocks);
        w.gpa.free(w.layers);
        w.* = undefined;
    }
};

/// Where entries come from: the lane's rank cache file, or the checkpoint read by the split.
pub const Source = union(enum) {
    cache: struct { file: std.Io.File, index: *const rank_cache.Index, io: std.Io },
    shards: *const checkpoint.Shards,

    pub fn size(s: Source, key: []const u8) !usize {
        return switch (s) {
            .cache => |c| (c.index.get(key) orelse return error.MissingEntry).bytes,
            .shards => |sh| (try checkpoint.describe(sh, key)).bytes,
        };
    }

    pub fn read(s: Source, key: []const u8, out: []u8) !void {
        switch (s) {
            .cache => |c| {
                const e = c.index.get(key) orelse return error.MissingEntry;
                if (e.bytes != out.len) return error.BadSize;
                if (try c.file.readPositionalAll(c.io, out, e.offset) != out.len) return error.ShortRead;
            },
            .shards => |sh| try checkpoint.read(sh, key, out),
        }
    }
};

/// Trellis int16 [kt, nt, w16] as int32 words [nt / 8, kt, 8, w16 / 2] (linear.py strips): each 128-column block's
/// tiles in k order. `tile` is one tile's bytes (w16 * 2).
pub fn strips(src: []const u8, out: []u8, kt: usize, nt: usize, tile: usize) void {
    for (0..nt / 8) |j| for (0..kt) |i| {
        const from = (i * nt + j * 8) * tile;
        const to = (j * kt + i) * 8 * tile;
        @memcpy(out[to..][0 .. 8 * tile], src[from..][0 .. 8 * tile]);
    };
}

/// Fills `buf` from `f` at the aligned offset `base`, in direct reads of at most `piece` (aligned) bytes.
fn readWhole(f: dio.File, buf: dio.Buffer, base: u64, piece: usize) !void {
    var done: usize = 0;
    while (done < buf.len) {
        const n = @min(buf.len - done, piece);
        _ = try f.read(@alignCast(buf[done..][0..n]), base + done, n);
        done += n;
    }
}

const Loader = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    src: Source,
    w: *Weights,
    host: std.ArrayList(u8) = .empty,
    aux: std.ArrayList(u8) = .empty,
    // A layer's expert entries read whole: experts() visits them out of file order, which defeats kernel readahead.
    span: []u8 = &.{},
    span_lo: u64 = 0,
    span_buf: ?dio.Buffer = null, // page_allocator's, so its pages go back to the system before the pool is sized
    direct: ?dio.File = null, // the cache reopened for direct reads (no page cache to fill and then reclaim)
    span_bytes: u64 = 0, // bytes read as spans and the time they took, for the load's log line
    span_ns: u64 = 0,
    profile: ?*const ExpertProfile = null, // TF_DS_HOST_EXPERT_PROFILE
    slot_log: ?[]u16 = null, // TF_DS_DUMP_EXPERT_COUNTS: each target layer's expert -> slot map
    hbm_log: ?[]u32 = null,
    cur_layer: usize = 0,

    fn deinit(L: *Loader) void {
        L.host.deinit(L.gpa);
        L.aux.deinit(L.gpa);
        if (L.span_buf) |b| std.heap.page_allocator.free(b);
        if (L.direct) |*f| f.close();
    }

    fn upload(L: *Loader, name: []const u8, bytes: []const u8) !u64 {
        var b = try cuda.DeviceBuffer.alloc(L.d, bytes.len);
        errdefer b.free();
        try b.upload(0, bytes);
        try L.w.buffers.append(L.gpa, b);
        try L.w.named.append(L.gpa, .{ .name = try L.gpa.dupe(u8, name), .ptr = b.ptr, .len = bytes.len });
        L.w.bytes += bytes.len;
        return b.ptr;
    }

    fn uploadHost(L: *Loader, name: []const u8, bytes: []const u8) !u64 {
        var b = try cuda.DeviceBuffer.allocHostMapped(L.d, bytes.len);
        errdefer b.free();
        try b.upload(0, bytes);
        try L.w.buffers.append(L.gpa, b);
        try L.w.named.append(L.gpa, .{ .name = try L.gpa.dupe(u8, name), .ptr = b.ptr, .len = bytes.len });
        L.w.host_bytes += bytes.len;
        return b.ptr;
    }

    /// The entry's bytes, valid until the next entry() (a view into the span until endSpan).
    fn entry(L: *Loader, key: []const u8) ![]u8 {
        if (L.spanned(key)) |bytes| return bytes;
        try L.host.resize(L.gpa, try L.src.size(key));
        try L.src.read(key, L.host.items);
        return L.host.items;
    }

    /// The entry's bytes in the span, when it lies inside it.
    fn spanned(L: *const Loader, key: []const u8) ?[]u8 {
        if (L.span.len == 0) return null;
        const c = switch (L.src) {
            .cache => |c| c,
            .shards => return null,
        };
        const e = c.index.get(key) orelse return null;
        if (e.offset < L.span_lo or e.offset + e.bytes > L.span_lo + L.span.len) return null;
        return L.span[@intCast(e.offset - L.span_lo)..][0..@intCast(e.bytes)];
    }

    /// The cache bytes [lo, hi) holding every part experts() reads of a layer; null without a cache or an entry.
    fn expertSpan(L: *const Loader, prefixes: []const [3][]u8, pq: anytype) !?[2]u64 {
        const c = switch (L.src) {
            .cache => |c| c,
            .shards => return null,
        };
        var kb: [256]u8 = undefined;
        var lo: u64 = std.math.maxInt(u64);
        var hi: u64 = 0;
        for (prefixes) |pp| for (0..3) |j| for ([_][]const u8{ "tr", "suh", "svh" }) |part| {
            const e = c.index.get(try plan.partKey(&kb, pp[j], pq.cols(j), pq.rows(j), part)) orelse return null;
            lo = @min(lo, e.offset);
            hi = @max(hi, e.offset + e.bytes);
        };
        return if (hi > lo) .{ lo, hi } else null;
    }

    /// Serves the entries in the cache bytes [lo, hi) from one whole read until endSpan; on failure each is read alone.
    fn beginSpan(L: *Loader, lo: u64, hi: u64) void {
        L.readSpan(lo, hi) catch |err| {
            std.log.warn("rank cache: reading bytes {d}..{d} whole failed ({t}); their entries are read one by one", .{ lo, hi, err });
            L.span = &.{};
        };
    }

    fn readSpan(L: *Loader, lo: u64, hi: u64) !void {
        const c = switch (L.src) {
            .cache => |c| c,
            .shards => return,
        };
        if (hi <= lo or hi - lo > max_span) return;
        if (L.direct == null) {
            var path: [64]u8 = undefined;
            L.direct = try dio.File.open(try std.fmt.bufPrintSentinel(&path, "/proc/self/fd/{d}", .{c.file.handle}, 0));
        }
        const base = std.mem.alignBackward(u64, lo, dio.alignment);
        const need = dio.span(lo, @intCast(hi - lo));
        if (L.span_buf == null or L.span_buf.?.len < need) {
            if (L.span_buf) |b| std.heap.page_allocator.free(b);
            L.span_buf = null;
            L.span_buf = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(dio.alignment), need);
        }
        const t0 = std.Io.Timestamp.now(c.io, .awake);
        try readWhole(L.direct.?, L.span_buf.?[0..need], base, span_piece);
        L.span_ns += @intCast(t0.durationTo(std.Io.Timestamp.now(c.io, .awake)).nanoseconds);
        L.span_bytes += need;
        L.span = L.span_buf.?[@intCast(lo - base)..][0..@intCast(hi - lo)];
        L.span_lo = lo;
    }

    fn endSpan(L: *Loader) void {
        L.span = &.{};
    }

    /// plain(name, dtype).cuda(): the entry as it is.
    fn plain(L: *Loader, tensor: []const u8, dtype: ?rank_cache.DType) !u64 {
        var kb: [256]u8 = undefined;
        return L.upload(tensor, try L.entry(try plan.plainKey(&kb, tensor, dtype)));
    }

    /// plain(name, dtype) in Grace pinned zero-copy host memory (NVLink-C2C).
    fn plainHost(L: *Loader, tensor: []const u8, dtype: ?rank_cache.DType) !u64 {
        var kb: [256]u8 = undefined;
        return L.uploadHost(tensor, try L.entry(try plan.plainKey(&kb, tensor, dtype)));
    }

    /// plain(name, null) converted from bf16 to fp16 when a checkpoint stores bf16 for a kernel expecting fp16.
    fn plainAsF16(L: *Loader, tensor: []const u8) !u64 {
        var kb: [256]u8 = undefined;
        const key = try plan.plainKey(&kb, tensor, null);
        const raw = try L.entry(key);
        const dt: rank_cache.DType = switch (L.src) {
            .cache => |c| (c.index.get(key) orelse return error.MissingEntry).dtype,
            .shards => |sh| (try checkpoint.describe(sh, tensor)).dtype,
        };
        if (dt == .f16) return L.upload(tensor, raw);
        if (dt != .bf16) return error.UnexpectedDType;
        try L.aux.resize(L.gpa, raw.len);
        for (0..raw.len / 2) |k| {
            const b = std.mem.readInt(u16, raw[2 * k ..][0..2], .little);
            const f: f32 = @bitCast(@as(u32, b) << 16);
            std.mem.writeInt(u16, L.aux.items[2 * k ..][0..2], @bitCast(@as(f16, @floatCast(f))), .little);
        }
        return L.upload(tensor, L.aux.items);
    }

    /// Official FP8 (has_scale == true) or BF16 (has_scale == false) linear loaded as row-major [N, K].
    fn linearFp8(L: *Loader, prefix: []const u8, cols: ?[2]usize, rows: ?[2]usize, has_scale: bool) !Linear {
        var kb: [256]u8 = undefined;
        var nb: [256]u8 = undefined;
        const wkey = try plan.partKey(&kb, prefix, cols, rows, "w");
        const sh = try L.shape2(wkey);
        const wbytes = try L.entry(wkey);
        const words = try L.upload(try std.fmt.bufPrint(&nb, "{s}.weight", .{prefix}), wbytes);
        var scale_ptr: u64 = 0;
        if (has_scale) {
            const skey = try plan.partKey(&kb, prefix, cols, rows, "s");
            scale_ptr = try L.upload(try std.fmt.bufPrint(&nb, "{s}.scale", .{prefix}), try L.entry(skey));
        }
        return .{ .words = words, .suh = scale_ptr, .svh = 0, .k = @intCast(sh[1]), .n = @intCast(sh[0]), .k2 = 0, .is_fp8 = true };
    }

    /// A 2D entry's [dim0, dim1].
    fn shape2(L: *Loader, key: []const u8) ![2]usize {
        return switch (L.src) {
            .cache => |c| blk: {
                const e = c.index.get(key) orelse return error.MissingEntry;
                if (e.rank != 2) return error.UnexpectedTensor;
                break :blk .{ e.shape[0], e.shape[1] };
            },
            .shards => |sh| blk: {
                const s = try checkpoint.describe(sh, key);
                if (s.rank != 2) return error.UnexpectedTensor;
                break :blk .{ s.shape[0], s.shape[1] };
            },
        };
    }

    /// Official MXFP4 routed experts + FP8 shared expert packed into HBM3e and optional Grace NVLink-C2C buffers.
    fn expertsMxfp4(L: *Loader, p: []const u8, n: usize, half: [2]usize, gu: [2]usize, dcols: ?[2]usize, d: usize, host_e_in: usize, gate_b: ?[]const f32, policy: HostExpertPolicy) !Experts {
        const width = gu[1] - gu[0];
        const down_k = half[1] - half[0];
        const down_n = if (dcols) |dc| dc[1] - dc[0] else d;
        const host_e = @min(host_e_in, n);
        const hbm_e = n - host_e;
        var kb: [256]u8 = undefined;
        var nb: [256]u8 = undefined;

        // Read the entire layer's expert span sequentially via O_DIRECT when backed by a rank cache
        if (L.src == .cache) {
            const c = L.src.cache;
            var lo: u64 = std.math.maxInt(u64);
            var hi: u64 = 0;
            for (0..n) |e| {
                const projs = [_]struct { name: []const u8, cols: ?[2]usize, rows: ?[2]usize }{
                    .{ .name = "w1", .cols = gu, .rows = null },
                    .{ .name = "w3", .cols = gu, .rows = null },
                    .{ .name = "w2", .cols = dcols, .rows = half },
                };
                for (projs) |pr| {
                    const ep = try std.fmt.bufPrint(&nb, "{s}.ffn.experts.{d}.{s}", .{ p, e, pr.name });
                    for ([_][]const u8{ "w", "ms" }) |part| {
                        if (c.index.get(try plan.partKey(&kb, ep, pr.cols, pr.rows, part))) |ent| {
                            lo = @min(lo, ent.offset);
                            hi = @max(hi, ent.offset + ent.bytes);
                        }
                    }
                }
            }
            if (hi > lo) L.beginSpan(lo, hi);
        }
        defer L.endSpan();

        const w1c_one = width * (d / 2);
        const w1s_one = width * (d / 32);
        const w2c_one = down_n * (down_k / 2);
        const w2s_one = down_n * (down_k / 32);

        const Layout = struct {
            off_w1c: usize,
            off_w1s: usize,
            off_w3c: usize,
            off_w3s: usize,
            off_w2c: usize,
            off_w2s: usize,
            total: usize,

            fn compute(cnt: usize, w1c: usize, w1s: usize, w2c: usize, w2s: usize) @This() {
                if (cnt == 0) return .{ .off_w1c = 0, .off_w1s = 0, .off_w3c = 0, .off_w3s = 0, .off_w2c = 0, .off_w2s = 0, .total = 0 };
                const o1c: usize = 0;
                const o1s = std.mem.alignForward(usize, o1c + cnt * w1c, 256);
                const o3c = std.mem.alignForward(usize, o1s + cnt * w1s, 256);
                const o3s = std.mem.alignForward(usize, o3c + cnt * w1c, 256);
                const o2c = std.mem.alignForward(usize, o3s + cnt * w1s, 256);
                const o2s = std.mem.alignForward(usize, o2c + cnt * w2c, 256);
                const tot = std.mem.alignForward(usize, o2s + cnt * w2s, 256);
                return .{ .off_w1c = o1c, .off_w1s = o1s, .off_w3c = o3c, .off_w3s = o3s, .off_w2c = o2c, .off_w2s = o2s, .total = tot };
            }
        };

        const hbm_lay = Layout.compute(hbm_e, w1c_one, w1s_one, w2c_one, w2s_one);
        const host_lay = Layout.compute(host_e, w1c_one, w1s_one, w2c_one, w2s_one);

        const hits: ?[]const u64 = if (policy == .profile and L.profile != null) L.profile.?.layer(L.cur_layer) else null;
        const slots_u16 = try buildExpertSlots(L.gpa, n, host_e, gate_b, hits, policy);
        defer L.gpa.free(slots_u16);
        if (L.slot_log) |log| if (L.hbm_log != null and n * L.hbm_log.?.len == log.len and L.cur_layer < L.hbm_log.?.len) {
            @memcpy(log[L.cur_layer * n ..][0..n], slots_u16);
            L.hbm_log.?[L.cur_layer] = @intCast(hbm_e);
        };
        const slot_dev: u64 = if (host_e > 0)
            try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.slot", .{p}), std.mem.sliceAsBytes(slots_u16))
        else
            0;

        var buf_hbm: ?cuda.DeviceBuffer = if (hbm_e > 0) try cuda.DeviceBuffer.alloc(L.d, hbm_lay.total) else null;
        errdefer if (buf_hbm) |*b| b.free();
        var buf_host: ?cuda.DeviceBuffer = if (host_e > 0) try cuda.DeviceBuffer.allocHostMapped(L.d, host_lay.total) else null;
        errdefer if (buf_host) |*b| b.free();

        for (0..n) |e| {
            const slot: usize = slots_u16[e];
            const on_host = slot >= hbm_e;
            const dst = if (on_host) buf_host.? else buf_hbm.?;
            const lay = if (on_host) host_lay else hbm_lay;
            const idx = if (on_host) slot - hbm_e else slot;
            const p1 = try std.fmt.bufPrint(&nb, "{s}.ffn.experts.{d}.w1", .{ p, e });
            try dst.upload(lay.off_w1c + idx * w1c_one, try L.entry(try plan.partKey(&kb, p1, gu, null, "w")));
            try dst.upload(lay.off_w1s + idx * w1s_one, try L.entry(try plan.partKey(&kb, p1, gu, null, "ms")));
            const p3 = try std.fmt.bufPrint(&nb, "{s}.ffn.experts.{d}.w3", .{ p, e });
            try dst.upload(lay.off_w3c + idx * w1c_one, try L.entry(try plan.partKey(&kb, p3, gu, null, "w")));
            try dst.upload(lay.off_w3s + idx * w1s_one, try L.entry(try plan.partKey(&kb, p3, gu, null, "ms")));
            const p2 = try std.fmt.bufPrint(&nb, "{s}.ffn.experts.{d}.w2", .{ p, e });
            try dst.upload(lay.off_w2c + idx * w2c_one, try L.entry(try plan.partKey(&kb, p2, dcols, half, "w")));
            try dst.upload(lay.off_w2s + idx * w2s_one, try L.entry(try plan.partKey(&kb, p2, dcols, half, "ms")));
        }

        if (buf_hbm) |b| {
            try L.w.buffers.append(L.gpa, b);
            try L.w.named.append(L.gpa, .{ .name = try std.fmt.allocPrint(L.gpa, "{s}.ffn.experts.mxfp4", .{p}), .ptr = b.ptr, .len = hbm_lay.total });
            L.w.bytes += hbm_lay.total;
        }
        if (buf_host) |b| {
            try L.w.buffers.append(L.gpa, b);
            try L.w.named.append(L.gpa, .{ .name = try std.fmt.allocPrint(L.gpa, "{s}.ffn.experts.mxfp4_host", .{p}), .ptr = b.ptr, .len = host_lay.total });
            L.w.host_bytes += host_lay.total;
        }

        const sh_w1 = try L.linearFp8(try std.fmt.bufPrint(&nb, "{s}.ffn.shared_experts.w1", .{p}), gu, null, true);
        const sh_w3 = try L.linearFp8(try std.fmt.bufPrint(&nb, "{s}.ffn.shared_experts.w3", .{p}), gu, null, true);
        const sh_w2 = try L.linearFp8(try std.fmt.bufPrint(&nb, "{s}.ffn.shared_experts.w2", .{p}), dcols, half, true);

        const hbm_ptr: u64 = if (buf_hbm) |b| b.ptr else 0;
        const host_ptr: u64 = if (buf_host) |b| b.ptr else 0;
        return .{
            .trellis = if (hbm_ptr != 0) hbm_ptr else host_ptr,
            .gate_ptr = 0,
            .up_ptr = 0,
            .down_ptr = 0,
            .gate_k2 = 0,
            .up_k2 = 0,
            .down_k2 = 0,
            .suh_g = 0,
            .suh_u = 0,
            .svh_g = 0,
            .svh_u = 0,
            .suh_d = 0,
            .svh_d = 0,
            .count = @intCast(n + 1),
            .dims = @intCast(d),
            .width = @intCast(width),
            .k2_gu = .{ 0, 0 },
            .k2_d = .{ 0, 0 },
            .down_k = @intCast(down_k),
            .down_n = @intCast(down_n),
            .shared_gate = .{ sh_w1.words, width * d },
            .shared_up = .{ sh_w3.words, width * d },
            .shared_down = .{ sh_w2.words, down_n * down_k },
            .rest = null,
            .mxfp4 = .{
                .w1_codes = if (hbm_e > 0) hbm_ptr + hbm_lay.off_w1c else 0,
                .w1_scales = if (hbm_e > 0) hbm_ptr + hbm_lay.off_w1s else 0,
                .w3_codes = if (hbm_e > 0) hbm_ptr + hbm_lay.off_w3c else 0,
                .w3_scales = if (hbm_e > 0) hbm_ptr + hbm_lay.off_w3s else 0,
                .w2_codes = if (hbm_e > 0) hbm_ptr + hbm_lay.off_w2c else 0,
                .w2_scales = if (hbm_e > 0) hbm_ptr + hbm_lay.off_w2s else 0,
                .host_w1_codes = if (host_e > 0) host_ptr + host_lay.off_w1c else 0,
                .host_w1_scales = if (host_e > 0) host_ptr + host_lay.off_w1s else 0,
                .host_w3_codes = if (host_e > 0) host_ptr + host_lay.off_w3c else 0,
                .host_w3_scales = if (host_e > 0) host_ptr + host_lay.off_w3s else 0,
                .host_w2_codes = if (host_e > 0) host_ptr + host_lay.off_w2c else 0,
                .host_w2_scales = if (host_e > 0) host_ptr + host_lay.off_w2s else 0,
                .expert_slot = slot_dev,
                .hbm_e = @intCast(hbm_e),
                .host_e = @intCast(host_e),
                .sh_w1 = sh_w1,
                .sh_w3 = sh_w3,
                .sh_w2 = sh_w2,
                .e_routed = @intCast(n),
            },
        };
    }

    /// linear(prefix, cols, rows): Exl3Linear.from_tensors in strips.
    fn linear(L: *Loader, prefix: []const u8, cols: ?[2]usize, rows: ?[2]usize) !Linear {
        var kb: [256]u8 = undefined;
        var nb: [256]u8 = undefined;
        const tr = try L.entry(try plan.partKey(&kb, prefix, cols, rows, "tr"));
        const t = try L.shape(try plan.partKey(&kb, prefix, cols, rows, "tr"));
        const kt = t[0];
        const nt = t[1];
        const w16 = t[2];
        if (w16 % 8 != 0 or nt % 8 != 0) return error.UnexpectedTensor;
        try L.aux.resize(L.gpa, tr.len);
        strips(tr, L.aux.items, kt, nt, w16 * 2);
        const words = try L.upload(try std.fmt.bufPrint(&nb, "{s}.words", .{prefix}), L.aux.items);
        const suh = try L.upload(try std.fmt.bufPrint(&nb, "{s}.suh", .{prefix}), try L.entry(try plan.partKey(&kb, prefix, cols, rows, "suh")));
        const svh = try L.upload(try std.fmt.bufPrint(&nb, "{s}.svh", .{prefix}), try L.entry(try plan.partKey(&kb, prefix, cols, rows, "svh")));
        return .{ .words = words, .suh = suh, .svh = svh, .k = @intCast(kt * 16), .n = @intCast(nt * 16), .k2 = @intCast(w16 / 8) };
    }

    /// A trellis entry's [kt, nt, w16].
    fn shape(L: *Loader, key: []const u8) ![3]usize {
        return switch (L.src) {
            .cache => |c| blk: {
                const e = c.index.get(key) orelse return error.MissingEntry;
                if (e.rank != 3) return error.UnexpectedTensor;
                break :blk .{ e.shape[0], e.shape[1], e.shape[2] };
            },
            .shards => |sh| blk: {
                const s = try checkpoint.describe(sh, key);
                if (s.rank != 3) return error.UnexpectedTensor;
                break :blk .{ s.shape[0], s.shape[1], s.shape[2] };
            },
        };
    }

    /// load_block's experts: exl3_parts of w1 / w3 by output columns and w2 by input rows for every expert and the
    /// shared one, packed as pack_trellises packs them, with prepare's tables. `half`: the rank's intermediate; `gu`:
    /// gate / up's columns of it here (the half, or a 2D node's blocks); `dcols`: down's output columns (null: all).
    fn experts(L: *Loader, p: []const u8, n: usize, half: [2]usize, gu: [2]usize, dcols: ?[2]usize, d: usize, rest: ?[2]usize, pair: ?u32) !Experts {
        const e_count = n + 1;
        const width = gu[1] - gu[0];
        const down_k = half[1] - half[0];
        const down_n = if (dcols) |dc| dc[1] - dc[0] else d;
        var kb: [256]u8 = undefined;
        var nb: [256]u8 = undefined;
        const prefixes = try L.gpa.alloc([3][]u8, e_count);
        defer {
            for (prefixes) |pp| for (pp) |x| L.gpa.free(x);
            L.gpa.free(prefixes);
        }
        for (0..e_count) |e| {
            const ep = if (e < n) try std.fmt.bufPrint(&nb, "{s}.ffn.experts.{d}", .{ p, e }) else try std.fmt.bufPrint(&nb, "{s}.ffn.shared_experts", .{p});
            for ([_][]const u8{ "w1", "w3", "w2" }, 0..) |proj, j| prefixes[e][j] = try std.fmt.allocPrint(L.gpa, "{s}.{s}", .{ ep, proj });
        }
        // exl3_parts' (cols, rows) of projection j: gate / up by output columns, down by input rows (and on a 2D
        // node by its output columns too)
        const Parts = struct {
            gu: [2]usize,
            half: [2]usize,
            dcols: ?[2]usize,
            fn cols(q: @This(), j: usize) ?[2]usize {
                return if (j < 2) q.gu else q.dcols;
            }
            fn rows(q: @This(), j: usize) ?[2]usize {
                return if (j == 2) q.half else null;
            }
        };
        const pq: Parts = .{ .gu = gu, .half = half, .dcols = dcols };
        // the parts below sit together in the cache, expert by expert: read them whole, then visit them in memory
        if (try L.expertSpan(prefixes, pq)) |extent| L.beginSpan(extent[0], extent[1]);
        defer L.endSpan();
        // sizes first: one buffer, gate trellises of every expert, then up, then down
        const sizes = try L.gpa.alloc(usize, 3 * e_count);
        defer L.gpa.free(sizes);
        var total: usize = 0;
        for (0..3) |j| for (0..e_count) |e| {
            const key = try plan.partKey(&kb, prefixes[e][j], pq.cols(j), pq.rows(j), "tr");
            sizes[j * e_count + e] = try L.src.size(key);
            total += sizes[j * e_count + e];
        };
        var buf = try cuda.DeviceBuffer.alloc(L.d, total);
        errdefer buf.free();
        const ptrs = try L.gpa.alloc(u64, 3 * e_count);
        defer L.gpa.free(ptrs);
        const k2s = try L.gpa.alloc(i32, 3 * e_count);
        defer L.gpa.free(k2s);
        var at: usize = 0;
        for (0..3) |j| for (0..e_count) |e| {
            const key = try plan.partKey(&kb, prefixes[e][j], pq.cols(j), pq.rows(j), "tr");
            const tr = try L.entry(key);
            try buf.upload(at, tr);
            const t = try L.shape(key);
            ptrs[j * e_count + e] = buf.ptr + at;
            k2s[j * e_count + e] = @intCast(t[2] / 8);
            at += sizes[j * e_count + e];
        };
        try L.w.buffers.append(L.gpa, buf);
        try L.w.named.append(L.gpa, .{ .name = try std.fmt.allocPrint(L.gpa, "{s}.ffn.experts.trellis", .{p}), .ptr = buf.ptr, .len = total });
        L.w.bytes += total;
        var x: Experts = undefined;
        x.trellis = buf.ptr;
        x.shared_gate = .{ ptrs[n], sizes[n] }; // j = 0 (gate), e = n (the shared expert)
        x.shared_up = .{ ptrs[e_count + n], sizes[e_count + n] };
        x.shared_down = .{ ptrs[2 * e_count + n], sizes[2 * e_count + n] };
        x.count = @intCast(e_count);
        x.dims = @intCast(d);
        x.width = @intCast(width);
        x.down_k = @intCast(down_k);
        x.down_n = @intCast(down_n);
        const tables = [_]*u64{ &x.gate_ptr, &x.up_ptr, &x.down_ptr };
        const k2t = [_]*u64{ &x.gate_k2, &x.up_k2, &x.down_k2 };
        for (0..3) |j| {
            tables[j].* = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.ptr{d}", .{ p, j }), std.mem.sliceAsBytes(ptrs[j * e_count ..][0..e_count]));
            k2t[j].* = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.k2{d}", .{ p, j }), std.mem.sliceAsBytes(k2s[j * e_count ..][0..e_count]));
        }
        x.k2_gu = .{ std.math.maxInt(u32), 0 };
        x.k2_d = .{ std.math.maxInt(u32), 0 };
        for (k2s[0 .. 2 * e_count]) |v| x.k2_gu = .{ @min(x.k2_gu[0], @as(u32, @intCast(v))), @max(x.k2_gu[1], @as(u32, @intCast(v))) };
        for (k2s[2 * e_count ..]) |v| x.k2_d = .{ @min(x.k2_d[0], @as(u32, @intCast(v))), @max(x.k2_d[1], @as(u32, @intCast(v))) };
        // stack(mats, j, n): every expert's scale row in order; suh_d is down's input signs on gate / up's blocks
        // (experts2d.prepare: the half's [gu - half), all of it but on a 2D node)
        const off = gu[0] - half[0];
        const stacks = [_]struct { dst: *u64, proj: usize, part: []const u8, len: usize, src_len: usize, off: usize, name: []const u8 }{
            .{ .dst = &x.suh_g, .proj = 0, .part = "suh", .len = d, .src_len = d, .off = 0, .name = "suh_g" },
            .{ .dst = &x.suh_u, .proj = 1, .part = "suh", .len = d, .src_len = d, .off = 0, .name = "suh_u" },
            .{ .dst = &x.svh_g, .proj = 0, .part = "svh", .len = width, .src_len = width, .off = 0, .name = "svh_g" },
            .{ .dst = &x.svh_u, .proj = 1, .part = "svh", .len = width, .src_len = width, .off = 0, .name = "svh_u" },
            .{ .dst = &x.suh_d, .proj = 2, .part = "suh", .len = width, .src_len = down_k, .off = off, .name = "suh_d" },
            .{ .dst = &x.svh_d, .proj = 2, .part = "svh", .len = down_n, .src_len = down_n, .off = 0, .name = "svh_d" },
        };
        for (stacks) |s| {
            try L.aux.resize(L.gpa, e_count * s.len * 2);
            for (0..e_count) |e| {
                const j = s.proj;
                const row = try L.entry(try plan.partKey(&kb, prefixes[e][j], pq.cols(j), pq.rows(j), s.part));
                if (row.len != s.src_len * 2) return error.UnexpectedTensor;
                @memcpy(L.aux.items[e * s.len * 2 ..][0 .. s.len * 2], row[s.off * 2 ..][0 .. s.len * 2]);
            }
            s.dst.* = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.{s}", .{ p, s.name }), L.aux.items);
        }
        x.rest = null;
        if (rest) |rc| x.rest = try L.expertsRest(p, prefixes, n, half, dcols, rc, d, pair.?);
        return x;
    }

    /// experts2d.prepare_rest: the rest block's gate / up parts of the experts whose rest is this pair's (their
    /// trellises in one buffer), the tables over every expert (zeros where another node computes it), the remap and
    /// the owners.
    fn expertsRest(L: *Loader, p: []const u8, prefixes: []const [3][]u8, n: usize, half: [2]usize, dcols: ?[2]usize, rc: [2]usize, d: usize, mine: u32) !Rest {
        const e_count = n + 1;
        const ir = rc[1] - rc[0];
        if (rc[0] % 128 != 0 or ir % 128 != 0 or ir == 0) return error.UnsupportedShape;
        var kb: [256]u8 = undefined;
        var nb: [256]u8 = undefined;
        var total: usize = 0;
        for (0..e_count) |e| {
            if (plan.restPair(e, n) != mine) continue;
            for (0..2) |j| total += try L.src.size(try plan.partKey(&kb, prefixes[e][j], rc, null, "tr"));
        }
        if (total == 0) return error.NoRestHere;
        var buf = try cuda.DeviceBuffer.alloc(L.d, total);
        errdefer buf.free();
        const ptrs = try L.gpa.alloc(u64, 2 * e_count);
        defer L.gpa.free(ptrs);
        const k2s = try L.gpa.alloc(i32, 2 * e_count);
        defer L.gpa.free(k2s);
        @memset(ptrs, 0);
        @memset(k2s, 0);
        const svh = try L.gpa.alloc(u8, 2 * e_count * ir * 2);
        defer L.gpa.free(svh);
        const suh_d = try L.gpa.alloc(u8, e_count * ir * 2);
        defer L.gpa.free(suh_d);
        @memset(svh, 0);
        @memset(suh_d, 0);
        const remap = try L.gpa.alloc(i32, e_count + 1);
        defer L.gpa.free(remap);
        const owner = try L.gpa.alloc(i32, e_count + 1);
        defer L.gpa.free(owner);
        var k2_gu: [2]u32 = .{ std.math.maxInt(u32), 0 };
        var at: usize = 0;
        for (0..e_count) |e| {
            const o = plan.restPair(e, n);
            owner[e] = @intCast(o);
            remap[e] = if (o == mine) @intCast(e) else @intCast(e_count);
            if (o != mine) continue;
            for (0..2) |j| {
                const key = try plan.partKey(&kb, prefixes[e][j], rc, null, "tr");
                const t = try L.shape(key);
                if (t[0] * 16 != d or t[1] * 16 != ir) return error.UnexpectedTensor;
                const tr = try L.entry(key);
                try buf.upload(at, tr);
                ptrs[j * e_count + e] = buf.ptr + at;
                const k2: u32 = @intCast(t[2] / 8);
                k2s[j * e_count + e] = @intCast(k2);
                k2_gu = .{ @min(k2_gu[0], k2), @max(k2_gu[1], k2) };
                at += tr.len;
                const row = try L.entry(try plan.partKey(&kb, prefixes[e][j], rc, null, "svh"));
                if (row.len != ir * 2) return error.UnexpectedTensor;
                @memcpy(svh[(j * e_count + e) * ir * 2 ..][0 .. ir * 2], row);
            }
            // down's input signs over the half (its rows), at the rest's columns
            const drow = try L.entry(try plan.partKey(&kb, prefixes[e][2], dcols, half, "suh"));
            if (drow.len != (half[1] - half[0]) * 2) return error.UnexpectedTensor;
            @memcpy(suh_d[e * ir * 2 ..][0 .. ir * 2], drow[(rc[0] - half[0]) * 2 ..][0 .. ir * 2]);
        }
        remap[e_count] = @intCast(e_count);
        owner[e_count] = 0;
        try L.w.buffers.append(L.gpa, buf);
        try L.w.named.append(L.gpa, .{ .name = try std.fmt.allocPrint(L.gpa, "{s}.ffn.experts.rest_trellis", .{p}), .ptr = buf.ptr, .len = total });
        L.w.bytes += total;
        var r: Rest = undefined;
        r.width = @intCast(ir);
        r.k2_gu = k2_gu;
        r.mine = mine;
        r.gate_ptr = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.rest_ptr0", .{p}), std.mem.sliceAsBytes(ptrs[0..e_count]));
        r.up_ptr = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.rest_ptr1", .{p}), std.mem.sliceAsBytes(ptrs[e_count..]));
        r.gate_k2 = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.rest_k20", .{p}), std.mem.sliceAsBytes(k2s[0..e_count]));
        r.up_k2 = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.rest_k21", .{p}), std.mem.sliceAsBytes(k2s[e_count..]));
        r.svh_g = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.rest_svh_g", .{p}), svh[0 .. e_count * ir * 2]);
        r.svh_u = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.rest_svh_u", .{p}), svh[e_count * ir * 2 ..]);
        r.suh_d = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.rest_suh_d", .{p}), suh_d);
        r.remap = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.rest_remap", .{p}), std.mem.sliceAsBytes(remap));
        r.owner = try L.upload(try std.fmt.bufPrint(&nb, "{s}.ffn.experts.rest_owner", .{p}), std.mem.sliceAsBytes(owner));
        return r;
    }

    fn block(L: *Loader, c: Config, s: plan.Split, p: []const u8, i: usize, n_experts: usize, host_e: usize, policy: HostExpertPolicy) !Layer {
        var nb: [256]u8 = undefined;
        const gl = s.groups(c);
        const is_fp8 = c.quant == .fp8_mxfp4;
        var lay: Layer = .{ .idx = @intCast(i), .ratio = c.ratios[i] };
        for ([_][]const u8{ "fn", "scale", "base" }, 0..) |part, k| {
            lay.hc_attn[k] = try L.plain(try std.fmt.bufPrint(&nb, "{s}.hc_attn_{s}", .{ p, part }), .f32);
            lay.hc_ffn[k] = try L.plain(try std.fmt.bufPrint(&nb, "{s}.hc_ffn_{s}", .{ p, part }), .f32);
        }
        lay.attn_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn_norm.weight", .{p}), null);
        lay.ffn_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.ffn_norm.weight", .{p}), null);
        lay.wq_a = if (is_fp8) try L.linearFp8(try std.fmt.bufPrint(&nb, "{s}.attn.wq_a", .{p}), null, null, true) else try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wq_a", .{p}), null, null);
        lay.q_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.q_norm.weight", .{p}), null);
        lay.wq_b = if (is_fp8) try L.linearFp8(try std.fmt.bufPrint(&nb, "{s}.attn.wq_b", .{p}), s.wqB(c), null, true) else try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wq_b", .{p}), s.wqB(c), null);
        lay.wkv = if (is_fp8) try L.linearFp8(try std.fmt.bufPrint(&nb, "{s}.attn.wkv", .{p}), null, null, true) else try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wkv", .{p}), null, null);
        lay.kv_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.kv_norm.weight", .{p}), null);
        {
            var kb: [256]u8 = undefined;
            const name = try std.fmt.bufPrint(&nb, "{s}.attn.attn_sink", .{p});
            const all = try L.entry(try plan.plainKey(&kb, name, .f32));
            const hs = s.headSpan(c);
            lay.sink = try L.upload(name, all[hs[0] * 4 ..][0 .. hs[1] * 4]);
        }
        const ga = s.woAGroups(c);
        for (0..ga[1]) |g| {
            lay.wo_a[g] = if (is_fp8)
                try L.linearFp8(try std.fmt.bufPrint(&nb, "{s}.attn.wo_a", .{p}), .{ (ga[0] + g) * c.o_lora, (ga[0] + g + 1) * c.o_lora }, null, true)
            else
                try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wo_a.slice.{d}", .{ p, ga[0] + g }), null, null);
        }
        lay.groups = @intCast(ga[1]);
        lay.wo_b = if (is_fp8) try L.linearFp8(try std.fmt.bufPrint(&nb, "{s}.attn.wo_b", .{p}), s.woBCols(c), s.range(gl * c.o_lora), true) else try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.wo_b", .{p}), s.woBCols(c), s.range(gl * c.o_lora));
        if (s.pair != null) {
            // the 2D column parts keep their TP2 slices' decode plans
            lay.wq_b.plan_n = @intCast(s.heads(c) * c.head_dim);
            lay.wo_b.plan_n = @intCast(c.hidden);
        }
        if (c.kv_sources.has(i)) {
            lay.comp_wkv = if (is_fp8) try L.linearFp8(try std.fmt.bufPrint(&nb, "{s}.attn.compressor.wkv", .{p}), null, null, false) else try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.compressor.wkv", .{p}), null, null);
            lay.comp_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.compressor.norm.weight", .{p}), null);
            if (c.ratios[i] > 1) lay.comp_wgate = if (is_fp8) try L.linearFp8(try std.fmt.bufPrint(&nb, "{s}.attn.compressor.wgate", .{p}), null, null, false) else try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.compressor.wgate", .{p}), null, null);
        }
        if (c.index_sources.has(i)) {
            lay.idx_wq_b = if (is_fp8) try L.linearFp8(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.wq_b", .{p}), null, null, true) else try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.wq_b", .{p}), null, null);
            const name = try std.fmt.bufPrint(&nb, "{s}.attn.indexer.weights_proj.weight", .{p});
            var kb: [256]u8 = undefined;
            const f32s = try L.entry(try plan.plainKey(&kb, name, .f32));
            lay.idx_proj = try L.upload(name, f32s);
            // Model.__init__: idx_proj.to(float16), the stored f16 values back (the f32 copy widened them exactly)
            try L.aux.resize(L.gpa, f32s.len / 2);
            for (0..f32s.len / 4) |k| {
                const v: f32 = @bitCast(std.mem.readInt(u32, f32s[4 * k ..][0..4], .little));
                std.mem.writeInt(u16, L.aux.items[2 * k ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little);
            }
            lay.idx_proj_h = try L.upload(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.weights_proj_h", .{p}), L.aux.items);
            if (c.kv_sources.has(i)) {
                lay.idx_wk = if (is_fp8) try L.linearFp8(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.wk", .{p}), null, null, false) else try L.linear(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.wk", .{p}), null, null);
                lay.idx_k_norm = try L.plain(try std.fmt.bufPrint(&nb, "{s}.attn.indexer.k_norm.weight", .{p}), null);
            }
        }
        lay.gate_w = try L.plain(try std.fmt.bufPrint(&nb, "{s}.ffn.gate.weight", .{p}), .f16);
        var gate_b_cpu: ?[]f32 = null;
        defer if (gate_b_cpu) |b| L.gpa.free(b);
        {
            var kb: [256]u8 = undefined;
            const gb_name = try std.fmt.bufPrint(&nb, "{s}.ffn.gate.bias", .{p});
            const gb_raw = try L.entry(try plan.plainKey(&kb, gb_name, .f32));
            lay.gate_b = try L.upload(gb_name, gb_raw);
            if (is_fp8 and host_e > 0 and host_e < n_experts and policy != .tail and gb_raw.len == n_experts * 4) {
                const buf = try L.gpa.alloc(f32, n_experts);
                for (0..n_experts) |e_idx| buf[e_idx] = @bitCast(std.mem.readInt(u32, gb_raw[4 * e_idx ..][0..4], .little));
                gate_b_cpu = buf;
            }
        }
        const xp = s.expertParts(c);
        L.cur_layer = i;
        lay.experts = if (is_fp8) try L.expertsMxfp4(p, n_experts, xp.half, xp.gu, xp.dcols, c.hidden, host_e, gate_b_cpu, policy) else try L.experts(p, n_experts, xp.half, xp.gu, xp.dcols, c.hidden, xp.rest, s.pair);
        if (c.engram_layers.has(i)) {
            lay.engram_wkv = if (is_fp8) try L.linearFp8(try std.fmt.bufPrint(&nb, "{s}.engram.wkv", .{p}), s.engramCols(c), s.range(s.engramRows(c)), true) else try L.linear(try std.fmt.bufPrint(&nb, "{s}.engram.wkv", .{p}), s.engramCols(c), s.range(s.engramRows(c)));
            if (s.pair != null) lay.engram_wkv.?.plan_n = @intCast((c.hc + 1) * c.hidden);
            var kb: [256]u8 = undefined;
            const q = try L.gpa.dupe(u8, try L.entry(try plan.plainKey(&kb, try std.fmt.bufPrint(&nb, "{s}.engram.q_weight", .{p}), .f32)));
            defer L.gpa.free(q);
            const k = try L.entry(try plan.plainKey(&kb, try std.fmt.bufPrint(&nb, "{s}.engram.k_weight", .{p}), .f32));
            if (q.len != k.len) return error.UnexpectedTensor;
            // q * k on the GPU in f32: one rounding a product, the same on the host
            for (0..q.len / 4) |j| {
                const a: f32 = @bitCast(std.mem.readInt(u32, q[4 * j ..][0..4], .little));
                const b: f32 = @bitCast(std.mem.readInt(u32, k[4 * j ..][0..4], .little));
                std.mem.writeInt(u32, q[4 * j ..][0..4], @bitCast(a * b), .little);
            }
            lay.engram_qk = try L.upload(try std.fmt.bufPrint(&nb, "{s}.engram.qk", .{p}), q);
        }
        return lay;
    }
};

/// Every tensor of rank `s` on device `d`, from `src` (weights.py _load, in its order).
pub fn load(gpa: std.mem.Allocator, d: *const cuda.Driver, src: Source, c: Config, s: plan.Split, dspark: bool) !Weights {
    var w: Weights = .{ .gpa = gpa };
    errdefer w.deinit();
    var L: Loader = .{ .gpa = gpa, .d = d, .src = src, .w = &w };
    defer L.deinit();
    const hp = hostPlan(s.world, c.quant, c.layers, c.experts, dspark and c.dspark_block > 0);
    var policy = hostExpertPolicy();
    var profile: ?ExpertProfile = null;
    defer if (profile) |*pr| pr.deinit(gpa);
    if (policy == .profile and hp.per_layer > 0) {
        const path: [:0]const u8 = if (std.c.getenv("TF_DS_HOST_EXPERT_PROFILE")) |v| std.mem.span(v) else "";
        if (path.len > 0) {
            const text = try readFileC(gpa, path);
            if (text) |t| {
                defer gpa.free(t);
                profile = try ExpertProfile.parse(gpa, t, c.layers, c.experts);
            } else std.log.warn("dsv41: TF_DS_HOST_EXPERT_PROFILE {s} unreadable: placing Grace experts by bias_hi", .{path});
        } else if (c.layers == default_profile_layers and c.experts == default_profile_experts) {
            profile = try ExpertProfile.parse(gpa, default_profile, c.layers, c.experts);
        }
        if (profile) |*pr| L.profile = pr else policy = .bias_hi;
    }
    const dump_path = if (std.c.getenv("TF_DS_DUMP_EXPERT_COUNTS")) |v| std.mem.span(v) else "";
    const dumping = dump_path.len > 0 and c.quant == .fp8_mxfp4;
    var slot_log: []u16 = &.{};
    var hbm_log: []u32 = &.{};
    if (dumping) {
        slot_log = try std.heap.page_allocator.alloc(u16, c.layers * c.experts);
        hbm_log = try std.heap.page_allocator.alloc(u32, c.layers);
        for (0..c.layers) |li| {
            for (0..c.experts) |e| slot_log[li * c.experts + e] = @intCast(e);
            hbm_log[li] = @intCast(c.experts);
        }
        L.slot_log = slot_log;
        L.hbm_log = hbm_log;
    }
    w.embed = if (hp.host_embed) try L.plainHost("embed.weight", null) else try L.plain("embed.weight", null);
    w.norm = try L.plain("norm.weight", null);
    const vr = s.headCols(c);
    w.head = if (c.quant == .fp8_mxfp4) try L.linearFp8("head", vr, null, false) else try L.linear("head", vr, null);
    if (s.pair != null) w.head.plan_n = @intCast(s.vocab(c)); // the vocabulary half's plan
    w.vocab_lo = vr[0];
    w.vocab_hi = vr[1];
    w.layers = try gpa.alloc(Layer, c.layers);
    var nb: [64]u8 = undefined;
    for (0..c.layers) |i| w.layers[i] = try L.block(c, s, try std.fmt.bufPrint(&nb, "layers.{d}", .{i}), i, c.experts, hp.hostExpertsForLayer(i, c.layers, c.experts), policy);
    L.slot_log = null;
    L.hbm_log = null;
    if (dumping) {
        const per = c.experts * 2 * @sizeOf(u32);
        var cb = try cuda.DeviceBuffer.allocHostMapped(d, c.layers * per);
        errdefer cb.free();
        const hp_counts: [*]volatile u32 = @ptrCast(@alignCast(cb.host_ptr.?));
        for (0..c.layers * c.experts * 2) |k| hp_counts[k] = 0;
        try w.buffers.append(gpa, cb);
        for (w.layers, 0..) |*lay, li| {
            if (lay.experts.mxfp4) |*mx| mx.count_buf = cb.ptr + li * per;
        }
        const cd = try std.heap.page_allocator.create(CountDump);
        cd.* = .{ .path = try std.heap.page_allocator.dupeSentinel(u8, dump_path, 0), .counts = hp_counts, .layers = c.layers, .experts = c.experts, .slots = slot_log, .hbm_e = hbm_log };
        const th = try std.Thread.spawn(.{}, CountDump.run, .{cd});
        th.detach();
        std.log.info("dsv41: counting routed expert activations into {s} (every 2 s)", .{dump_path});
    }
    const hs = HotSwap.fromEnvFor(s.world, hp.per_layer > 0 or hp.whole_layers > 0);
    if (hs.mode != 0 and c.quant == .fp8_mxfp4) try attachHotSwap(gpa, d, &w, c.layers, c.experts, hs);
    if (dspark and c.dspark_block > 0) {
        const blocks = try gpa.alloc(Layer, c.draft_layers);
        errdefer gpa.free(blocks);
        // DSpark stays TP2 inside the pair on a 2D node (weights.py _load_2d)
        const tp2: plan.Split = .{ .rank = s.rank, .world = s.world };
        const draft_host_e = @min(hp.host_draft_experts, c.draft_experts);
        for (0..c.draft_layers) |j| blocks[j] = try L.block(c, tp2, try std.fmt.bufPrint(&nb, "mtp.{d}", .{j}), c.layers + j, c.draft_experts, draft_host_e, .bias_hi);
        var lb: [64]u8 = undefined;
        const last = try std.fmt.bufPrint(&lb, "mtp.{d}", .{c.draft_layers - 1});
        var tb: [128]u8 = undefined;
        w.dspark = .{
            .blocks = blocks,
            .main_proj = if (c.quant == .fp8_mxfp4) try L.linearFp8("mtp.0.main_proj", null, null, true) else try L.linear("mtp.0.main_proj", null, null),
            .main_norm = try L.plain("mtp.0.main_norm.weight", null),
            .norm = try L.plain(try std.fmt.bufPrint(&tb, "{s}.norm.weight", .{last}), null),
            .markov_embed = try L.plain(try std.fmt.bufPrint(&tb, "{s}.markov_head.embed.weight", .{last}), null),
            .markov_head = try L.plainAsF16(try std.fmt.bufPrint(&tb, "{s}.markov_head.head.weight", .{last})),
            .conf = try L.plainAsF16(try std.fmt.bufPrint(&tb, "{s}.confidence_head.proj.weight", .{last})),
        };
    }
    if (w.host_bytes > 0) {
        if (hp.whole_layers > 0) {
            std.log.info("dsv41: placed {d} trailing MXFP4 expert layers{s} ({d:.1} GiB) in Grace pinned zero-copy host memory; {d:.1} GiB in GPU HBM", .{ hp.whole_layers, if (hp.host_embed) " + embed" else "", @as(f64, @floatFromInt(w.host_bytes)) / (1 << 30), @as(f64, @floatFromInt(w.bytes)) / (1 << 30) });
        } else {
            std.log.info("dsv41: per-expert split ({d}/{d} MXFP4 experts/layer, draft_host={d}/{d}, policy={s}{s}; {d:.1} GiB Grace NVLink-C2C, {d:.1} GiB GPU HBM)", .{ hp.per_layer, c.experts, @min(hp.host_draft_experts, c.draft_experts), c.draft_experts, @tagName(policy), if (hp.host_embed) ", host_embed=1" else "", @as(f64, @floatFromInt(w.host_bytes)) / (1 << 30), @as(f64, @floatFromInt(w.bytes)) / (1 << 30) });
        }
    }
    if (L.span_bytes > 0) std.log.info("rank cache: {d:.1} GiB of expert entries read whole in {d:.1} s", .{ @as(f64, @floatFromInt(L.span_bytes)) / (1 << 30), @as(f64, @floatFromInt(L.span_ns)) / 1e9 });
    // The bulk load is done: its read-once pages leave the page cache (Engram shards stay resident).
    switch (src) {
        .cache => |cc| rank_cache.dropPageCache(cc.file),
        .shards => {},
    }
    return w;
}

test "strips: each 128-column block's tiles in k order" {
    // kt 2, nt 16 (two blocks of 8 tiles), one byte a tile
    var src: [32]u8 = undefined;
    for (&src, 0..) |*x, i| x.* = @intCast(i);
    var out: [32]u8 = undefined;
    strips(&src, &out, 2, 16, 1);
    // block 0: k row 0 tiles 0..7, k row 1 tiles 16..23; block 1: tiles 8..15, then 24..31
    const want = [_]u8{ 0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31 };
    try std.testing.expectEqualSlices(u8, &want, &out);
}

test "rank cache span: entries read whole come back byte for byte, the rest one by one" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    // every boundary off the 4 KiB grid; "after" keeps the aligned end of [first, last] inside the file
    const name = "rank0of1-span.bin";
    try rank_cache.writeFake(a, io, tmp.dir, name, &.{
        .{ .key = "before", .dtype = "uint8", .shape = &.{5000}, .fill = 1 },
        .{ .key = "first", .dtype = "uint8", .shape = &.{3000}, .fill = 2 },
        .{ .key = "middle", .dtype = "uint8", .shape = &.{70001}, .fill = 3 },
        .{ .key = "last", .dtype = "uint8", .shape = &.{4096}, .fill = 4 },
        .{ .key = "after", .dtype = "uint8", .shape = &.{9000}, .fill = 5 },
    });
    var ix = try rank_cache.open(std.testing.allocator, io, tmp.dir, name);
    defer ix.deinit();
    var file = try tmp.dir.openFile(io, name, .{});
    defer file.close(io);
    var L: Loader = .{ .gpa = std.testing.allocator, .d = undefined, .src = .{ .cache = .{ .file = file, .index = &ix, .io = io } }, .w = undefined };
    defer L.deinit();

    const first = ix.get("first").?;
    const last = ix.get("last").?;
    L.beginSpan(first.offset, last.offset + last.bytes);
    try std.testing.expect(L.span.len > 0);
    for ([_]struct { key: []const u8, len: usize, fill: u8 }{
        .{ .key = "first", .len = 3000, .fill = 2 },
        .{ .key = "middle", .len = 70001, .fill = 3 },
        .{ .key = "last", .len = 4096, .fill = 4 },
    }) |want| {
        const got = L.spanned(want.key).?;
        try std.testing.expectEqual(want.len, got.len);
        for (got) |b| try std.testing.expectEqual(want.fill, b);
    }
    try std.testing.expect(L.spanned("before") == null);
    try std.testing.expect(L.spanned("after") == null);
    const before = try L.entry("before");
    try std.testing.expectEqual(@as(usize, 5000), before.len);
    for (before) |b| try std.testing.expectEqual(@as(u8, 1), b);
    L.endSpan();
    try std.testing.expect(L.spanned("first") == null);

    // reads in pieces smaller than the span: the file's bytes, as a buffered read sees them
    const pieces = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(dio.alignment), 12 * dio.alignment);
    defer std.heap.page_allocator.free(pieces);
    try readWhole(L.direct.?, pieces, 0, dio.alignment);
    var buffered: [12 * dio.alignment]u8 = undefined;
    try std.testing.expectEqual(@as(usize, buffered.len), try file.readPositionalAll(io, &buffered, 0));
    try std.testing.expectEqualSlices(u8, &buffered, pieces);

    // a span that runs past the end of the file is given up, and its entries are still read one by one
    const after = ix.get("after").?;
    L.beginSpan(after.offset, after.offset + after.bytes + (1 << 20));
    try std.testing.expectEqual(@as(usize, 0), L.span.len);
    const tail = try L.entry("after");
    try std.testing.expectEqual(@as(usize, 9000), tail.len);
    for (tail) |b| try std.testing.expectEqual(@as(u8, 5), b);
}

test "buildExpertSlots places tail, highest-bias, or lowest-bias experts in Grace host slots" {
    const a = std.testing.allocator;
    const bias = [_]f32{ 10.5, 9.2, 11.1, 10.0, 9.8, 12.0 };
    // tail: experts 4, 5 -> host slots [4, 5]
    const s_tail = try buildExpertSlots(a, 6, 2, &bias, null, .tail);
    defer a.free(s_tail);
    try std.testing.expectEqualSlices(u16, &.{ 0, 1, 2, 3, 4, 5 }, s_tail);

    // bias_hi: two highest biases are e=2 (11.1) and e=5 (12.0) -> slots >= 4
    const s_hi = try buildExpertSlots(a, 6, 2, &bias, null, .bias_hi);
    defer a.free(s_hi);
    try std.testing.expect(s_hi[2] >= 4 and s_hi[5] >= 4);
    for ([_]usize{ 0, 1, 3, 4 }) |e| try std.testing.expect(s_hi[e] < 4);

    // bias_lo: two lowest biases are e=1 (9.2) and e=4 (9.8) -> slots >= 4
    const s_lo = try buildExpertSlots(a, 6, 2, &bias, null, .bias_lo);
    defer a.free(s_lo);
    try std.testing.expect(s_lo[1] >= 4 and s_lo[4] >= 4);
    for ([_]usize{ 0, 2, 3, 5 }) |e| try std.testing.expect(s_lo[e] < 4);

    // profile: the two least-used experts (e=0: 1 hit, e=3 and e=4 tie at 2 -> bias_hi order keeps e=4 (9.8) in HBM)
    const hits = [_]u64{ 1, 50, 9, 2, 2, 40 };
    const s_pr = try buildExpertSlots(a, 6, 2, &bias, &hits, .profile);
    defer a.free(s_pr);
    try std.testing.expect(s_pr[0] >= 4 and s_pr[3] >= 4);
    for ([_]usize{ 1, 2, 4, 5 }) |e| try std.testing.expect(s_pr[e] < 4);
    // profile without hits falls back to bias_hi
    const s_pf = try buildExpertSlots(a, 6, 2, &bias, null, .profile);
    defer a.free(s_pf);
    try std.testing.expectEqualSlices(u16, s_hi, s_pf);

    // HostPlan overflow accounting & TP=1/TP=2 defaults
    const hp: HostPlan = .{ .per_layer = 70, .host_embed = true };
    try std.testing.expectEqual(@as(usize, 70), hp.hostExpertsForLayer(0, 40, 384));
    try std.testing.expectEqual(@as(u64, 40 * 70 * mxfp4_expert_bytes_w1 + embed_bytes_w1), hp.overflowBytesW1(40, 384));
    const hp_w2 = hostPlan(2, .fp8_mxfp4, 40, 384, true);
    try std.testing.expectEqual(@as(usize, 0), hp_w2.per_layer);
    try std.testing.expectEqual(@as(usize, 0), hp_w2.whole_layers);
    try std.testing.expect(!hp_w2.host_embed);
}

test "ExpertProfile parses u lines, falls back to t lines, and skips other lines" {
    const a = std.testing.allocator;
    const text =
        \\# dsv41 routed expert counts v1: layers 2 experts 3
        \\u 0 5 0 7
        \\t 0 50 0 70
        \\s 0 0 1 2 hbm_e 3
        \\t 1 4 4 1
        \\u 9 1 1 1
    ;
    var p = try ExpertProfile.parse(a, text, 2, 3);
    defer p.deinit(a);
    try std.testing.expectEqualSlices(u64, &.{ 5, 0, 7 }, p.layer(0).?);
    try std.testing.expectEqualSlices(u64, &.{ 4, 4, 1 }, p.layer(1).?);
    try std.testing.expect(p.layer(2) == null);
    try std.testing.expectError(error.BadExpertProfile, ExpertProfile.parse(a, "u 0 1 2", 1, 3));
}

test "the embedded expert profile covers every layer of the checkpoint it was measured on" {
    const a = std.testing.allocator;
    var p = try ExpertProfile.parse(a, default_profile, default_profile_layers, default_profile_experts);
    defer p.deinit(a);
    for (0..default_profile_layers) |li| {
        const row = p.layer(li).?;
        var total: u64 = 0;
        for (row) |h| total += h;
        try std.testing.expect(total > 0);
    }
}

test "hot swap defaults on only for unset TP=1 Grace splits; explicit values always win" {
    // unset: TP=1 with host experts -> swap; TP=1 without, or any world > 1 -> off
    try std.testing.expectEqual(@as(u32, 1), HotSwap.resolve(null, null, 1, true).mode);
    try std.testing.expectEqual(@as(u32, 0), HotSwap.resolve(null, null, 1, false).mode);
    try std.testing.expectEqual(@as(u32, 0), HotSwap.resolve(null, null, 2, true).mode);
    try std.testing.expectEqual(@as(u32, 0), HotSwap.resolve(null, null, 2, false).mode);
    try std.testing.expectEqual(@as(u32, 0), HotSwap.resolve(null, null, 4, true).mode);
    // explicit: 0 disables even the TP=1 default; 1/count honored at any world; junk is off
    try std.testing.expectEqual(@as(u32, 0), HotSwap.resolve("0", null, 1, true).mode);
    try std.testing.expectEqual(@as(u32, 1), HotSwap.resolve("1", null, 1, true).mode);
    try std.testing.expectEqual(@as(u32, 1), HotSwap.resolve("1", null, 2, false).mode);
    try std.testing.expectEqual(@as(u32, 2), HotSwap.resolve("count", null, 1, true).mode);
    try std.testing.expectEqual(@as(u32, 0), HotSwap.resolve("yes", null, 1, true).mode);
    // period: parsed, junk and 0 fall back to 64
    try std.testing.expectEqual(@as(u32, 32), HotSwap.resolve(null, "32", 1, true).period);
    try std.testing.expectEqual(@as(u32, 64), HotSwap.resolve(null, "0", 1, true).period);
    try std.testing.expectEqual(@as(u32, 64), HotSwap.resolve(null, "nope", 1, true).period);
    try std.testing.expectEqual(@as(u32, 64), HotSwap.resolve(null, null, 1, true).period);
}

test "the TP=1 round table covers 64-row rounds and rises with rows" {
    try std.testing.expectEqual(@as(usize, 64), tp1_round_ms.len);
    for (1..tp1_round_ms.len) |i| try std.testing.expect(tp1_round_ms[i] > tp1_round_ms[i - 1]);
    // the V17 measured anchors (rows are 1-based: index r - 1)
    try std.testing.expectApproxEqAbs(@as(f64, 5.95), tp1_round_ms[0], 0.05);
    try std.testing.expectApproxEqAbs(@as(f64, 8.55), tp1_round_ms[4], 0.05);
    try std.testing.expectApproxEqAbs(@as(f64, 13.50), tp1_round_ms[15], 0.05);
    try std.testing.expectApproxEqAbs(@as(f64, 19.90), tp1_round_ms[31], 0.05);
    try std.testing.expectApproxEqAbs(@as(f64, 32.70), tp1_round_ms[63], 0.05);
    try std.testing.expectEqual(@as(f64, 0.35), tp1_draft_ms);
}
