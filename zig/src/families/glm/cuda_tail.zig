//! Two-stage heterogeneous GPU layer pipeline (Stage 3c): runs tail backbone layers on a secondary GPU
//! (e.g., RTX PRO 6000 sm_120) in a dedicated child worker process while the primary GPU (e.g., GB300 sm_103)
//! holds embedding, head layers, final norm, lm_head, and the MTP head.
//!
//! Process isolation is required on DGX Station GB300 (driver-managed coherent memory / CDMM), where NVIDIA's
//! CUDA driver refuses cuInit() if both a coherent C2C GB300 and a discrete PCIe RTX PRO 6000 are visible in
//! the same OS process. Activations hop through POSIX shared memory (24 KiB decode, 24 MiB prefill) with
//! pipe-synchronized RPC (~10 us overhead per forward pass). Zero Grace spillover, 100% bit-exact share order.
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("config.zig");
const config_dsa = @import("config_dsa.zig");
const shard = @import("cuda_shard.zig");
const weights = @import("cuda_weights.zig");
const fw = @import("cuda_forward.zig");
const tile = @import("cuda_tile.zig");
const mm_mod = @import("cuda_mm.zig");
const held_shares = @import("cuda_engine_shares.zig");
const host_experts_mod = @import("cuda_host_experts.zig");

pub const env_device = "TF_GLM_TAIL_DEVICE";
pub const env_from = "TF_GLM_TAIL_FROM";
pub const worker_arg = "--glm-tail-worker";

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
/// Supports single-host (`world == 1`) and 4-GPU 2-node heterogeneous (`world >= 2` with `tp_direct`).
pub fn validateSpec(c: *const config.Config, loaded_layers: u32, world: usize, tp_direct: bool, spec: Spec) Error!void {
    if (!c.dsa or c.hc != 1) return error.TailIncompatible;
    if (world != 1 and !(world >= 2 and tp_direct)) return error.TailIncompatible;
    const limit = @min(loaded_layers, c.layers);
    if (spec.from < c.dense_layers or spec.from >= limit) return error.BadTailLayer;
    if (c.shared.isSet(spec.from)) return error.BadTailLayer;
}

/// Derives the tail workers' NCCL_COMM_ID from the primary ranks' `host:port` by adding `delta` to the port.
pub fn bumpCommPort(raw: []const u8, delta: u16, buf: []u8) Error![]const u8 {
    const colon = std.mem.lastIndexOfScalar(u8, raw, ':') orelse return error.BadTailConfig;
    const host = raw[0..colon];
    const port = std.fmt.parseInt(u16, raw[colon + 1 ..], 10) catch return error.BadTailConfig;
    const next_port = std.math.add(u16, port, delta) catch return error.BadTailConfig;
    return std.fmt.bufPrint(buf, "{s}:{d}", .{ host, next_port }) catch return error.BadTailConfig;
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

const Op = enum(u8) {
    alloc_slot = 1,
    free_slot = 2,
    reset_slot = 3,
    run = 4,
    commit = 5,
    shutdown = 6,
};

const Status = enum(u8) {
    ok = 0,
    bad_device = 1,
    same_device = 2,
    failed = 3,
};

const InitReq = extern struct {
    from: u32,
    last: u32,
    capacity: u32,
    prompt_rows: u32,
    held_first: u32,
    held_count: u32,
    held_total: u32,
    rank: u32,
    world: u32,
    hop_bytes: u64,
    tiled: u8,
    prompt_fixed_k: u8,
    moe_direct: u8,
    kda_wide: u8,
    split: u8,
    ring: u8,
    tp_direct: u8,
    _pad2: u8 = 0,
    device_ordinal: u32,
    primary_uuid: [16]u8,
    checkpoint_len: u32,
    shm_path_len: u32,
};

const InitReply = extern struct {
    status: u8,
    _pad: [3]u8 = .{ 0, 0, 0 },
    sm: u32 = 0,
    resident_bytes: u64 = 0,
    name_len: u32 = 0,
    name: [256]u8 = @splat(0),
};

const Cmd = extern struct {
    op: u8,
    flag: u8 = 0,
    _pad: [2]u8 = .{ 0, 0 },
    slot: u32 = 0,
    arg0: u32 = 0,
    arg1: u32 = 0,
};

fn writeAllFd(fd: std.c.fd_t, data: []const u8) !void {
    if (comptime builtin.os.tag == .windows) return error.TailIncompatible;
    var off: usize = 0;
    while (off < data.len) {
        const rc = std.c.write(fd, data.ptr + off, data.len - off);
        if (rc < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return error.BrokenPipe;
        }
        if (rc == 0) return error.BrokenPipe;
        off += @intCast(rc);
    }
}

fn readExactFd(fd: std.c.fd_t, out: []u8) !void {
    if (comptime builtin.os.tag == .windows) return error.TailIncompatible;
    var off: usize = 0;
    while (off < out.len) {
        const rc = std.c.read(fd, out.ptr + off, out.len - off);
        if (rc < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return error.EndOfStream;
        }
        if (rc == 0) return error.EndOfStream;
        off += @intCast(rc);
    }
}

fn readStatus(fd: std.c.fd_t) !Status {
    var b: [1]u8 = .{0};
    try readExactFd(fd, &b);
    return std.enums.fromInt(Status, b[0]) orelse .failed;
}

fn writeStatus(fd: std.c.fd_t, s: Status) void {
    const b = [1]u8{@intFromEnum(s)};
    writeAllFd(fd, &b) catch {};
}

pub const Tail = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    child: std.process.Child,
    req_fd: std.c.fd_t,
    rep_fd: std.c.fd_t,
    shm: []align(std.heap.page_size_min) u8,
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
        kda_wide: bool,
        split: bool,
        ring: bool,
        rank: usize,
        world: usize,
        tp_direct: bool,
        parent_lib: ?*const cuda.nccl.Library,
        parent_comm: cuda.nccl.Comm,
        parent_stream: cuda.Stream,
        spec: Spec,
    ) !*Tail {
        if (comptime builtin.os.tag != .linux) return error.TailIncompatible;
        const primary_uuid = try primary_ctx.uuid();
        const hop_bytes = prompt_rows * @as(usize, c.hidden) * 2;
        if (hop_bytes == 0) return error.BadTailConfig;

        var hop = try cuda.HostBuffer.alloc(d, hop_bytes);
        errdefer hop.free();

        // Create shared memory file in /dev/shm (unlinked immediately after worker maps it).
        var shm_path_buf: [128]u8 = @splat(0);
        const pid = std.c.getpid();
        const now: u64 = @truncate(@as(u96, @bitCast(std.Io.Clock.awake.now(io).toNanoseconds())));
        const shm_path = std.fmt.bufPrint(shm_path_buf[0..127], "/dev/shm/tf-glm-tail-{d}-{x}.bin", .{ pid, now }) catch return error.BadTailConfig;
        const shm_path_z: [*:0]const u8 = @ptrCast(shm_path.ptr);
        const shm_fd = std.c.open(shm_path_z, .{ .ACCMODE = .RDWR, .CREAT = true, .EXCL = true }, @as(std.c.mode_t, 0o600));
        if (shm_fd < 0) return error.BadTailConfig;
        defer _ = std.c.close(shm_fd);
        errdefer _ = std.c.unlink(shm_path_z);

        if (std.c.ftruncate(shm_fd, @intCast(hop_bytes)) != 0) return error.BadTailConfig;
        const shm = try std.posix.mmap(null, hop_bytes, .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED }, shm_fd, 0);
        errdefer std.posix.munmap(shm);

        const exe_path = try std.process.executablePathAlloc(io, gpa);
        defer gpa.free(exe_path);
        var dev_env_buf: [64]u8 = undefined;
        const dev_env = std.fmt.bufPrint(&dev_env_buf, "CUDA_VISIBLE_DEVICES={d}", .{spec.device}) catch return error.BadTailConfig;
        var argv_buf: [12][]const u8 = undefined;
        var argc: usize = 0;
        argv_buf[argc] = "/usr/bin/env";
        argc += 1;
        argv_buf[argc] = "-u";
        argc += 1;
        argv_buf[argc] = env_device;
        argc += 1;
        argv_buf[argc] = "-u";
        argc += 1;
        argv_buf[argc] = env_from;
        argc += 1;
        if (world > 1) {
            argv_buf[argc] = "-u";
            argc += 1;
            argv_buf[argc] = "NCCL_COMM_ID";
            argc += 1;
        }
        argv_buf[argc] = "CUDA_DEVICE_ORDER=PCI_BUS_ID";
        argc += 1;
        argv_buf[argc] = dev_env;
        argc += 1;
        argv_buf[argc] = exe_path;
        argc += 1;
        argv_buf[argc] = worker_arg;
        argc += 1;
        var child = try std.process.spawn(io, .{ .argv = argv_buf[0..argc], .stdin = .pipe, .stdout = .pipe });
        errdefer {
            if (child.stdin) |f| f.close(io);
            if (child.stdout) |f| f.close(io);
            if (child.id) |cid| {
                std.posix.kill(cid, .KILL) catch {};
                _ = child.wait(io) catch {};
            }
        }
        const req_fd = child.stdin.?.handle;
        const rep_fd = child.stdout.?.handle;

        const init_req: InitReq = .{
            .from = tail_layers[0],
            .last = tail_layers[tail_layers.len - 1] + 1,
            .capacity = @intCast(capacity),
            .prompt_rows = @intCast(prompt_rows),
            .held_first = @intCast(held.first),
            .held_count = @intCast(held.count),
            .held_total = @intCast(held.total),
            .rank = @intCast(rank),
            .world = @intCast(world),
            .hop_bytes = hop_bytes,
            .tiled = @intFromBool(tiled),
            .prompt_fixed_k = @intFromBool(prompt_fixed_k),
            .moe_direct = @intFromBool(moe_direct),
            .kda_wide = @intFromBool(kda_wide),
            .split = @intFromBool(split),
            .ring = @intFromBool(ring),
            .tp_direct = @intFromBool(tp_direct),
            .device_ordinal = spec.device,
            .primary_uuid = primary_uuid,
            .checkpoint_len = @intCast(checkpoint.len),
            .shm_path_len = @intCast(shm_path.len),
        };
        try writeAllFd(req_fd, std.mem.asBytes(&init_req));
        try writeAllFd(req_fd, checkpoint);
        try writeAllFd(req_fd, shm_path);

        if (world > 1) {
            const plib = parent_lib orelse return error.BadTailConfig;
            const pst = readStatus(rep_fd) catch return error.BadTailDevice;
            switch (pst) {
                .ok => {},
                .bad_device => return error.BadTailDevice,
                .same_device => return error.TailSameDevice,
                .failed => return error.BadTailConfig,
            }
            var uid: cuda.nccl.UniqueId = .{ .internal = @splat(0) };
            if (rank == 0) readExactFd(rep_fd, &uid.internal) catch return error.BadTailConfig;
            var dev_uid = try cuda.DeviceBuffer.alloc(d, uid.internal.len);
            defer dev_uid.free();
            if (rank == 0) try dev_uid.upload(0, &uid.internal);
            try plib.check(plib.api.ncclBroadcast(dev_uid.ptr, dev_uid.ptr, uid.internal.len, .u8, 0, parent_comm, parent_stream.handle), "tail ncclBroadcast");
            try parent_stream.synchronize();
            if (rank > 0) {
                try dev_uid.download(0, &uid.internal);
                try writeAllFd(req_fd, &uid.internal);
            }
        }

        var reply: InitReply = .{ .status = @intFromEnum(Status.failed) };
        readExactFd(rep_fd, std.mem.asBytes(&reply)) catch return error.BadTailDevice;
        _ = std.c.unlink(shm_path_z); // both processes hold active mmaps now

        const st = std.enums.fromInt(Status, reply.status) orelse .failed;
        switch (st) {
            .ok => {},
            .bad_device => return error.BadTailDevice,
            .same_device => return error.TailSameDevice,
            .failed => return error.BadTailConfig,
        }

        const gib: f64 = 1 << 30;
        const prim_gib = @as(f64, @floatFromInt(cuda.usage(false).device)) / gib;
        const tail_gib = @as(f64, @floatFromInt(reply.resident_bytes)) / gib;
        const tail_name = reply.name[0..@min(reply.name_len, reply.name.len)];
        std.log.info(
            "glm: 2-stage pipeline resident: primary GPU (layers 0..{d} + head/MTP) {d:.2} GiB; tail worker device {d} ({s}, sm_{d}, layers {d}..{d}) {d:.2} GiB",
            .{ spec.from - 1, prim_gib, spec.device, tail_name, reply.sm, tail_layers[0], tail_layers[tail_layers.len - 1], tail_gib },
        );

        const t = try gpa.create(Tail);
        t.* = .{
            .gpa = gpa,
            .io = io,
            .d = d,
            .child = child,
            .req_fd = req_fd,
            .rep_fd = rep_fd,
            .shm = shm,
            .hop = hop,
            .device_ordinal = spec.device,
            .from = spec.from,
            .last = tail_layers[tail_layers.len - 1] + 1,
            .hidden = c.hidden,
            .max_rows = prompt_rows,
        };
        return t;
    }

    pub fn deinit(t: *Tail) void {
        const gpa = t.gpa;
        const cmd: Cmd = .{ .op = @intFromEnum(Op.shutdown) };
        writeAllFd(t.req_fd, std.mem.asBytes(&cmd)) catch {};
        _ = readStatus(t.rep_fd) catch .ok;
        if (t.child.stdin) |f| f.close(t.io);
        if (t.child.stdout) |f| f.close(t.io);
        if (t.child.id != null) _ = t.child.wait(t.io) catch {};
        if (comptime builtin.os.tag == .linux) std.posix.munmap(t.shm);
        t.hop.free();
        gpa.destroy(t);
    }

    fn sendCmd(t: *Tail, cmd: Cmd) !void {
        try writeAllFd(t.req_fd, std.mem.asBytes(&cmd));
        const st = try readStatus(t.rep_fd);
        if (st != .ok) return error.BadTailConfig;
    }

    /// Allocates one sequence's KV states for every tail share on the tail worker GPU (no MTP cache).
    pub fn allocSlot(t: *Tail, slot: u32, capacity: usize, kv8: bool) !void {
        try t.sendCmd(.{ .op = @intFromEnum(Op.alloc_slot), .flag = @intFromBool(kv8), .slot = slot, .arg0 = @intCast(capacity) });
    }

    pub fn freeSlot(t: *Tail, slot: u32) void {
        t.sendCmd(.{ .op = @intFromEnum(Op.free_slot), .slot = slot }) catch {};
    }

    pub fn resetSlot(t: *Tail, slot: u32) !void {
        try t.sendCmd(.{ .op = @intFromEnum(Op.reset_slot), .slot = slot });
    }

    /// Ensures every sequence created before Tail.init receives its tail KV states.
    pub fn fill(t: *Tail, e: anytype) !void {
        for (e.seqs.items, 0..) |q, slot| if (q) |x| if (!x.has_tail) {
            try t.allocSlot(@intCast(slot), e.capacity, e.settings.kv8);
            x.has_tail = true;
        };
    }

    /// Executes layers `from..last-1` on the tail worker GPU, hopping bf16 [R][hidden] through POSIX shared memory.
    pub fn run(t: *Tail, primary: *const fw.Forward, slot: u32, prefill: bool, R: usize) !void {
        if (R == 0 or R > t.max_rows) return error.BadWindow;
        const bytes = R * @as(usize, t.hidden) * 2;

        // 1. Primary GPU -> pinned host hop buffer -> shared memory.
        try t.d.check(t.d.api.cuMemcpyDtoHAsync_v2(t.hop.bytes.ptr, primary.ranks[0].b.hidden, bytes, primary.stream.handle), "tail DtoH");
        try primary.stream.synchronize();
        @memcpy(t.shm[0..bytes], t.hop.bytes[0..bytes]);

        // 2. Worker runs layers `from..last-1` on tail GPU and writes output back to shared memory.
        try t.sendCmd(.{ .op = @intFromEnum(Op.run), .flag = @intFromBool(prefill), .slot = slot, .arg0 = @intCast(R) });

        // 3. Shared memory -> pinned host hop buffer -> every primary share's b.hidden.
        @memcpy(t.hop.bytes[0..bytes], t.shm[0..bytes]);
        for (primary.ranks) |r| {
            try t.d.check(t.d.api.cuMemcpyHtoDAsync_v2(r.b.hidden, t.hop.bytes.ptr, bytes, primary.stream.handle), "tail return HtoD");
        }
    }

    /// Commits `keep` rows on every tail share's KV state.
    pub fn commitSlot(t: *Tail, slot: u32, keep: usize) !void {
        try t.sendCmd(.{ .op = @intFromEnum(Op.commit), .slot = slot, .arg0 = @intCast(keep) });
    }
};

const WorkerShare = struct {
    w: weights.Weights,
    bp: fw.Buffers,
    bd: fw.Buffers,
};

fn deinitWorkerShare(s: *WorkerShare) void {
    s.bd.deinit();
    s.bp.deinit();
    s.w.deinit();
}

/// Entry point for the isolated tail-GPU child worker process (`--glm-tail-worker`).
pub fn runWorker(gpa: std.mem.Allocator, io: std.Io) noreturn {
    if (comptime builtin.os.tag != .linux) std.process.exit(1);
    workerMain(gpa, io) catch |err| {
        std.log.err("glm tail worker failed: {s}", .{@errorName(err)});
        std.process.exit(1);
    };
    std.process.exit(0);
}

fn sendInitError(rep_fd: std.c.fd_t, status: Status) void {
    var reply: InitReply = .{ .status = @intFromEnum(status) };
    writeAllFd(rep_fd, std.mem.asBytes(&reply)) catch {};
}

fn workerMain(gpa: std.mem.Allocator, io: std.Io) !void {
    const req_fd: std.c.fd_t = std.c.STDIN_FILENO;
    const rep_fd: std.c.fd_t = std.c.STDOUT_FILENO;

    var req: InitReq = undefined;
    readExactFd(req_fd, std.mem.asBytes(&req)) catch return;
    const ck_path = try gpa.alloc(u8, req.checkpoint_len);
    defer gpa.free(ck_path);
    try readExactFd(req_fd, ck_path);
    const shm_path = try gpa.allocSentinel(u8, req.shm_path_len, 0);
    defer gpa.free(shm_path);
    try readExactFd(req_fd, shm_path);

    const sendStageErr = struct {
        fn send(fd: std.c.fd_t, world: u32, st: Status) void {
            if (world > 1) writeStatus(fd, st) else sendInitError(fd, st);
        }
    }.send;

    const shm_fd = std.c.open(shm_path.ptr, .{ .ACCMODE = .RDWR }, @as(std.c.mode_t, 0));
    if (shm_fd < 0) {
        sendStageErr(rep_fd, req.world, .failed);
        return error.BadTailConfig;
    }
    const shm = std.posix.mmap(null, @intCast(req.hop_bytes), .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED }, shm_fd, 0) catch |err| {
        _ = std.c.close(shm_fd);
        sendStageErr(rep_fd, req.world, .failed);
        return err;
    };
    _ = std.c.close(shm_fd);
    defer std.posix.munmap(shm);

    const d = cuda.Driver.open() catch |err| {
        sendStageErr(rep_fd, req.world, .bad_device);
        return err;
    };
    const count = d.deviceCount() catch {
        sendStageErr(rep_fd, req.world, .bad_device);
        return error.BadTailDevice;
    };
    if (count <= 0) {
        sendStageErr(rep_fd, req.world, .bad_device);
        return error.BadTailDevice;
    }
    var ctx = cuda.Context.init(&d, 0) catch |err| {
        sendStageErr(rep_fd, req.world, .bad_device);
        return err;
    };
    defer ctx.deinit();

    const tail_uuid = try ctx.uuid();
    if (std.mem.eql(u8, &tail_uuid, &req.primary_uuid)) {
        sendStageErr(rep_fd, req.world, .same_device);
        return;
    }

    const tail_sm = try ctx.capability();
    var name_buf: [256]u8 = undefined;
    const tail_name = ctx.name(&name_buf) catch "GPU";
    const mem0 = try ctx.memInfo();
    const gib: f64 = 1 << 30;
    std.log.info(
        "glm: tail worker opened physical device {d} ({s}, sm_{d}, {d:.1}/{d:.1} GiB free) for layers {d}..{d}",
        .{ req.device_ordinal, tail_name, tail_sm, @as(f64, @floatFromInt(mem0.free)) / gib, @as(f64, @floatFromInt(mem0.total)) / gib, req.from, req.last - 1 },
    );

    var tail_lib: ?cuda.nccl.Library = null;
    var tail_comm: cuda.nccl.Comm = null;
    if (req.world > 1) {
        var lib = cuda.nccl.Library.open() catch |err| {
            writeStatus(rep_fd, .failed);
            return err;
        };
        errdefer lib.close();
        lib.requireSupportedVersion() catch |err| {
            writeStatus(rep_fd, .failed);
            return err;
        };
        var uid: cuda.nccl.UniqueId = undefined;
        if (req.rank == 0) {
            lib.check(lib.api.ncclGetUniqueId(&uid), "tail ncclGetUniqueId") catch |err| {
                writeStatus(rep_fd, .failed);
                return err;
            };
            writeStatus(rep_fd, .ok);
            try writeAllFd(rep_fd, &uid.internal);
        } else {
            writeStatus(rep_fd, .ok);
            readExactFd(req_fd, &uid.internal) catch |err| {
                sendInitError(rep_fd, .failed);
                return err;
            };
        }
        var comm: cuda.nccl.Comm = null;
        lib.check(lib.api.ncclCommInitRank(&comm, @intCast(req.world), uid, @intCast(req.rank)), "tail ncclCommInitRank") catch |err| {
            sendInitError(rep_fd, .failed);
            return err;
        };
        std.log.info("glm: tail worker rank {d}/{d} NCCL communicator initialized", .{ req.rank, req.world });
        tail_lib = lib;
        tail_comm = comm;
    }
    defer if (tail_lib) |*lib| {
        if (tail_comm != null) _ = lib.api.ncclCommDestroy(tail_comm);
        lib.close();
    };

    const cfg_path = try std.fs.path.join(gpa, &.{ ck_path, "config.json" });
    defer gpa.free(cfg_path);
    const cfg_text = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(1 << 24));
    defer gpa.free(cfg_text);
    var c = try config_dsa.of(gpa, cfg_text);
    if (req.tp_direct != 0 and req.world > 1) c.shares = 0;

    var stream = try cuda.Stream.init(&d, false);
    defer stream.deinit();

    const exl3_mod = @import("cuda_exl3.zig");
    const block32 = if (exl3_mod.isExl3(gpa, cfg_text)) null else try @import("cuda_experts.zig").wantsBlock32(gpa, cfg_text);
    var m = try fw.Modules.load(gpa, &d, &ctx, block32, c.rope != 0, false);
    defer m.deinit();
    m.tiled = req.tiled != 0;
    m.mm.prompt_fixed_k = req.prompt_fixed_k != 0;
    m.moe_direct = req.moe_direct != 0;

    const tail_layers = try gpa.alloc(u32, req.last - req.from);
    defer gpa.free(tail_layers);
    for (tail_layers, 0..) |*l, i| l.* = req.from + @as(u32, @intCast(i));

    const shares = try gpa.alloc(WorkerShare, req.held_count);
    var loaded: usize = 0;
    defer {
        for (shares[0..loaded]) |*s| deinitWorkerShare(s);
        gpa.free(shares);
    }
    var packs: mm_mod.Packed = .{};
    defer {
        gpa.free(packs.ptrs);
        gpa.free(packs.bits);
    }
    const no_spill: host_experts_mod.Plan = .{};
    const tiler: tile.Tiler = .{ .gpa = gpa, .mk = &m.mm, .s = stream, .d = &d, .enabled = m.tiled, .dense = 16, .head = 16, .packs = &packs };

    for (shares, 0..) |*s, j| {
        const sh = try shard.Share.of(&c, req.held_first + j, req.held_total);
        const raw_w = try weights.load(gpa, io, &d, stream, m.tools(), ck_path, c, sh, tail_layers, false, &no_spill, .tail);
        s.w = try @import("cuda_load_owner.zig").finish(raw_w, tiler, tile.Tiler.apply);
        errdefer s.w.deinit();
        s.bp = try fw.Buffers.init(&d, &s.w, req.prompt_rows, true, req.capacity);
        errdefer s.bp.deinit();
        s.bd = try fw.Buffers.init(&d, &s.w, fw.window_rows, false, req.capacity);
        loaded += 1;
    }
    if (m.tiled) m.packs = &packs;
    try stream.synchronize();

    var hop = try cuda.HostBuffer.alloc(&d, @intCast(req.hop_bytes));
    defer hop.free();

    var slots: std.ArrayList(?[]fw.State) = .empty;
    defer {
        stream.synchronize() catch {};
        for (slots.items) |maybe| if (maybe) |sts| {
            for (sts) |*st| st.deinit();
            gpa.free(sts);
        };
        slots.deinit(gpa);
    }

    var reply: InitReply = .{
        .status = @intFromEnum(Status.ok),
        .sm = tail_sm,
        .resident_bytes = cuda.usage(false).device,
        .name_len = @intCast(@min(tail_name.len, 256)),
    };
    @memcpy(reply.name[0..reply.name_len], tail_name[0..reply.name_len]);
    try writeAllFd(rep_fd, std.mem.asBytes(&reply));

    while (true) {
        var cmd: Cmd = undefined;
        readExactFd(req_fd, std.mem.asBytes(&cmd)) catch break;
        const op = std.enums.fromInt(Op, cmd.op) orelse {
            writeStatus(rep_fd, .failed);
            break;
        };
        switch (op) {
            .alloc_slot => {
                if (cmd.slot >= slots.items.len) try slots.appendNTimes(gpa, null, cmd.slot + 1 - slots.items.len);
                if (slots.items[cmd.slot] == null) {
                    const out = try gpa.alloc(fw.State, shares.len);
                    var made: usize = 0;
                    errdefer {
                        for (out[0..made]) |*s| s.deinit();
                        gpa.free(out);
                    }
                    for (out, shares) |*st, *sh| {
                        st.* = try fw.State.initTail(gpa, &d, &sh.w, cmd.arg0, cmd.flag != 0);
                        made += 1;
                    }
                    slots.items[cmd.slot] = out;
                }
                writeStatus(rep_fd, .ok);
            },
            .free_slot => {
                if (cmd.slot < slots.items.len) if (slots.items[cmd.slot]) |sts| {
                    cuda.completion.drain(&d, stream, "GLM tail worker sequence release did not drain");
                    for (sts) |*st| st.deinit();
                    gpa.free(sts);
                    slots.items[cmd.slot] = null;
                };
                writeStatus(rep_fd, .ok);
            },
            .reset_slot => {
                if (cmd.slot >= slots.items.len or slots.items[cmd.slot] == null) {
                    writeStatus(rep_fd, .failed);
                    continue;
                }
                for (slots.items[cmd.slot].?) |*st| try st.reset(stream);
                try stream.synchronize();
                writeStatus(rep_fd, .ok);
            },
            .run => {
                if (cmd.slot >= slots.items.len or slots.items[cmd.slot] == null) {
                    writeStatus(rep_fd, .failed);
                    continue;
                }
                const sts = slots.items[cmd.slot].?;
                const R: usize = cmd.arg0;
                const prefill = cmd.flag != 0;
                const bytes = R * @as(usize, c.hidden) * 2;
                @memcpy(hop.bytes[0..bytes], shm[0..bytes]);
                var rank_buf: [held_shares.max_held]fw.Rank = undefined;
                for (shares, sts, 0..) |*sh, *st, j| {
                    const buf = if (prefill) &sh.bp else &sh.bd;
                    try st.ready(stream, R);
                    st.pending = R;
                    st.prompt = prefill;
                    try d.check(d.api.cuMemcpyHtoDAsync_v2(buf.x, hop.bytes.ptr, bytes, stream.handle), "tail worker HtoD");
                    rank_buf[j] = .{ .w = &sh.w, .st = st, .b = buf };
                }
                const ex: fw.Exchange = if (tail_lib) |*lib|
                    .{ .nccl = .{ .lib = lib, .comm = tail_comm, .collective = null, .gather_post = null } }
                else
                    .local;
                const tf: fw.Forward = .{
                    .d = &d,
                    .m = &m,
                    .stream = stream,
                    .ranks = rank_buf[0..shares.len],
                    .exchange = ex,
                    .kda_wide = req.kda_wide != 0,
                    .split = req.split != 0,
                    .ring = req.ring != 0,
                };
                try tf.whole(R);
                try d.check(d.api.cuMemcpyDtoHAsync_v2(hop.bytes.ptr, rank_buf[0].b.hidden, bytes, stream.handle), "tail worker DtoH");
                try stream.synchronize();
                @memcpy(shm[0..bytes], hop.bytes[0..bytes]);
                writeStatus(rep_fd, .ok);
            },
            .commit => {
                if (cmd.slot >= slots.items.len or slots.items[cmd.slot] == null) {
                    writeStatus(rep_fd, .failed);
                    continue;
                }
                const keep: usize = cmd.arg0;
                for (slots.items[cmd.slot].?) |*st| {
                    if (keep == 0 or keep > st.pending or (st.prompt and keep != st.pending)) {
                        writeStatus(rep_fd, .failed);
                        return error.BadCommit;
                    }
                    st.pending = 0;
                    try st.setPos(stream, st.pos + keep);
                }
                try stream.synchronize();
                writeStatus(rep_fd, .ok);
            },
            .shutdown => {
                writeStatus(rep_fd, .ok);
                break;
            },
        }
    }
}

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
    const json = try config_dsa.dsaConfig(a, 78, 3, 256, 154880);
    defer a.free(json);
    const c = try config_dsa.parse(a, json);

    // Valid indexer-computing boundaries: 58, 62, 66, 70, 74
    for ([_]u32{ 6, 58, 62, 66, 70, 74 }) |from| {
        try validateSpec(&c, 78, 1, false, .{ .device = 0, .from = from });
        try validateSpec(&c, 78, 2, true, .{ .device = 0, .from = from });
    }
    // Invalid: layers sharing a prior indexer (59, 60, 61, 63), dense layers (0..2), out of range, or world > 1 without tp_direct
    for ([_]u32{ 0, 2, 3, 59, 60, 61, 63, 78 }) |bad_from| {
        try std.testing.expectError(error.BadTailLayer, validateSpec(&c, 78, 1, false, .{ .device = 0, .from = bad_from }));
    }
    try std.testing.expectError(error.TailIncompatible, validateSpec(&c, 78, 2, false, .{ .device = 0, .from = 62 }));
    try std.testing.expectError(error.TailIncompatible, validateSpec(&c, 78, 3, false, .{ .device = 0, .from = 62 }));

    // Non-DSA (Flash) is refused in Phase 1.
    const flash: config.Config = .{};
    try std.testing.expectError(error.TailIncompatible, validateSpec(&flash, 45, 1, false, .{ .device = 0, .from = 30 }));

    var buf: [64]u8 = undefined;
    try std.testing.expectEqualStrings("10.1.2.3:29600", try bumpCommPort("10.1.2.3:29500", 100, &buf));
    try std.testing.expectEqualStrings("[::1]:29600", try bumpCommPort("[::1]:29500", 100, &buf));
    try std.testing.expectError(error.BadTailConfig, bumpCommPort("10.1.2.3", 100, &buf));
}

test "cache Shape.ofLayers maps tail layers 62..77 to pooled keys at offsets 0, 4, 8, 12" {
    const a = std.testing.allocator;
    const json = try config_dsa.dsaConfig(a, 78, 3, 256, 154880);
    defer a.free(json);
    const c = try config_dsa.parse(a, json);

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
        var sec = try cuda.DeviceBuffer.alloc(&d, 4096);
        defer sec.free();
        try std.testing.expectEqual(usage0.device + 1024, cuda.usage(false).device);
        try std.testing.expectEqual(sec0 + 4096, cuda.memory.secondaryDeviceBytes());
    }
    try std.testing.expectEqual(sec0, cuda.memory.secondaryDeviceBytes());
}
