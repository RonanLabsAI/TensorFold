//! Amazon Ergo 1.1T behind TensorFold's native CUDA registry (`cuda_families.zig`):
//! Supports single-GPU thin verification (`TF_ERGO_LAYERS=4`), 2-GPU TP=2+EP=2 over RoCE/NCCL,
//! and 4-GPU Stage 6A heterogeneous pipeline (`TF_ERGO_TAIL_DEVICE=0 TF_ERGO_TAIL_FROM=48`).
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const kern = @import("kernels.zig");
const fwd = @import("forward.zig");
const be = @import("backend.zig");
const tail_mod = @import("tail.zig");

pub const model_type = "ergo";
pub const formats: []const []const u8 = &.{"mxfp4"};
pub const default_context: i64 = 16384;
pub const max_segments: u32 = 1;
pub const prompt_rows: u32 = be.prompt_rows;
pub const snap_lookahead: u32 = 0;
pub const takes_drafter = false;
pub const drafter_refusal = "--drafter: Ergo on CUDA serves plain decode for now; serve without --drafter";
pub const explains_open = true;

pub fn weightShare(a: std.mem.Allocator, io: std.Io, dir: []const u8, whole: u64, _: bool, _: u32, tp: u32) !u64 {
    const c = try cfg.Config.read(a, io, dir);
    const layer_cap = try @import("sys").environment.read(?usize, "TF_ERGO_LAYERS", null);
    const total_layers = @min(layer_cap orelse c.layers, c.layers);
    const tail_spec = try tail_mod.parseSpec();
    const head_layers: usize = if (tail_spec) |sp| @min(sp.from, total_layers) else total_layers;
    const world: u64 = @max(@as(u64, tp), 1);
    const embed_bytes: u64 = @as(u64, c.vocab) * @as(u64, c.hidden) * 4;
    const body = whole -| embed_bytes;
    return ((body / world) * @as(u64, head_layers)) / @as(u64, @max(c.layers, 1));
}

pub const Room = struct { ctx: *anyopaque, read: *const fn (*anyopaque) ?u64 };

pub const Options = struct {
    context: usize,
    drafts: bool,
    segments: usize = 1,
    slide: bool = false,
    lanes: u32 = 4,
    lanes_fixed: bool = false,
    room: ?Room = null,
    tp: usize = 1,
    rank: usize = 0,
    master: ?[]const u8 = null,
    master_port: u16 = 29551,
};

pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    stream_bytes: usize,
    free_streams: u32,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    follow: ?*const fn (*anyopaque) anyerror!void = null,
};

const Owned = struct {
    gpa: std.mem.Allocator,
    group: ?cuda.tp_group.Group = null,
    tail: ?*tail_mod.Tail = null,
    w: wts.Weights,
    k: kern.Kernels,
    s: cuda.Stream,
    m: fwd.Model,
    eb: be.Ergo,
};

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8, o: Options) !Loaded {
    if (kernels != null) return error.CapturedKernels;
    if (o.tp != 1 and o.tp != 2) return error.UnsupportedErgoWorld;
    if (o.rank >= o.tp) return error.BadRank;

    const c = try cfg.Config.read(gpa, io, dir);
    const layer_cap = try @import("sys").environment.read(?usize, "TF_ERGO_LAYERS", null);
    const total_layers = @min(layer_cap orelse c.layers, c.layers);
    const tail_spec = try tail_mod.parseSpec();

    const head_last: usize = if (tail_spec) |sp| blk: {
        if (sp.from == 0 or sp.from >= total_layers) return error.BadErgoTailConfig;
        break :blk sp.from;
    } else total_layers;

    const n_slots: usize = std.math.clamp(@as(usize, o.lanes), 1, be.round_rows);
    const context = @max(o.context, 1024);

    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    own.gpa = gpa;
    own.group = null;
    own.tail = null;

    if (o.tp > 1) {
        if (std.c.getenv("NCCL_COMM_ID") == null) {
            if (o.master) |host| {
                var id_buf: [128]u8 = @splat(0);
                const id_str = std.fmt.bufPrint(id_buf[0..127], "{s}:{d}", .{ host, o.master_port }) catch return error.NoCommId;
                _ = setenv("NCCL_COMM_ID", @ptrCast(id_str.ptr), 0);
            }
        }
        own.group = try cuda.tp_group.Group.open(ctx.d, o.rank, o.tp);
    }
    errdefer if (own.group) |*g| g.close();

    own.w = try wts.load(gpa, io, ctx.d, dir, .{
        .rank = o.rank,
        .world = o.tp,
        .first_layer = 0,
        .last_layer = head_last,
        .load_embed = true,
        .load_head = true,
    });
    errdefer own.w.deinit();

    own.k = try kern.Kernels.load(ctx);
    errdefer own.k.deinit();

    own.s = try cuda.Stream.init(ctx.d, false);
    errdefer own.s.deinit();

    own.m = try fwd.Model.init(gpa, ctx.d, own.s, &own.w, &own.k, context, n_slots);
    errdefer own.m.deinit();
    own.m.graphs_enabled = !(try @import("sys").environment.read(bool, "TF_ERGO_NO_GRAPHS", false));

    if (own.group) |*g| {
        g.openRoce(gpa, io, ctx.d, own.s, 1024 * 1024) catch |e| {
            std.log.warn("ergo[rank={d}/{d}]: RoCE fast gather unavailable ({s}), using NCCL", .{ o.rank, o.tp, @errorName(e) });
        };
        if (g.fast != null) {
            std.log.info("ergo[rank={d}/{d}]: RoCE fast gather active (<= 1 MiB, graphs={})", .{ o.rank, o.tp, own.m.graphs_enabled });
        }
        own.m.nccl_lib = &g.lib;
        own.m.nccl_comm = g.comm;
        own.m.group = g;
    }

    if (tail_spec) |sp| {
        const parent_lib: ?*const cuda.nccl.Library = if (own.group) |*g| &g.lib else null;
        const parent_comm: cuda.nccl.Comm = if (own.group) |*g| g.comm else null;
        own.tail = try tail_mod.Tail.init(gpa, io, ctx.d, ctx, dir, c.hidden, context, n_slots, o.rank, o.tp, parent_lib, parent_comm, own.s, sp, total_layers);
        own.m.tail = own.tail.?.hook();
    }
    errdefer if (own.tail) |t| t.deinit();

    own.eb = try be.Ergo.init(gpa, ctx.d, &own.m, &own.k, own.s);
    errdefer own.eb.deinit();

    std.log.info("Ergo 1.1T ready: rank={d}/{d}, head_layers=0..{d}, total_layers={d}, context={d}, slots={d}, head_weights={d:.2} GiB", .{
        o.rank,
        o.tp,
        head_last,
        total_layers,
        context,
        n_slots,
        @as(f64, @floatFromInt(own.w.bytes)) / (1024.0 * 1024.0 * 1024.0),
    });

    const kv_per_stream = 2 * c.localKvHeads(o.tp) * c.head_dim * 2 * ((c.layers / c.global_every) * context + (c.layers - c.layers / c.global_every) * fwd.ringSize(fwd.prompt_rows, c.window));
    return .{
        .backend = own.eb.backend(),
        .facts = own.eb.facts(),
        .rows = be.max_window,
        .stream_bytes = kv_per_stream,
        .free_streams = @intCast(n_slots),
        .ctx = own,
        .deinit = release,
        .follow = if (o.rank > 0) followFn else null,
    };
}

fn followFn(p: *anyopaque) anyerror!void {
    const own: *Owned = @ptrCast(@alignCast(p));
    return own.eb.follow();
}

fn release(p: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(p));
    own.eb.deinit();
    if (own.tail) |t| t.deinit();
    own.m.deinit();
    own.s.deinit();
    own.k.deinit();
    own.w.deinit();
    if (own.group) |*g| g.close();
    own.gpa.destroy(own);
}

pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.UnsupportedErgoQuantization => "Ergo on CUDA currently supports MXFP4 checkpoints (quant_method: mxfp4)",
        error.UnsupportedErgoWorld => "Ergo on CUDA supports --tp 1 (thin check) or --tp 2 (2-node TP+EP, optional 4-GPU tail)",
        error.BadErgoTailConfig => "Ergo tail pipeline requires both TF_ERGO_TAIL_DEVICE and TF_ERGO_TAIL_FROM in [1, layers)",
        else => null,
    };
}
