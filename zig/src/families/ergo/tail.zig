//! Stage 6A isolated GPU tail worker for Amazon Ergo 1.1T:
//! Runs layers [TF_ERGO_TAIL_FROM .. 64) on TF_ERGO_TAIL_DEVICE (e.g., RTX PRO 6000 sm_120)
//! in a dedicated child OS process (required on CDMM DGX Station GB300).
//! Uses POSIX shared memory for F32 residual activation hops (~32 KiB per C1 token, ~16 MiB prefill)
//! and bootstraps the tail workers' TP=2/EP=2 NCCL communicator over the parent's ncclBroadcast.
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const wts = @import("weights.zig");
const kern = @import("kernels.zig");
const fwd = @import("forward.zig");

pub const env_device = "TF_ERGO_TAIL_DEVICE";
pub const env_from = "TF_ERGO_TAIL_FROM";
pub const worker_arg = "--ergo-tail-worker";

pub const Spec = struct { device: u32, from: u32 };

pub fn parseSpec() !?Spec {
    const dev = try @import("sys").environment.read(?u32, env_device, null);
    const from = try @import("sys").environment.read(?u32, env_from, null);
    if (dev == null and from == null) return null;
    if (dev == null or from == null) return error.BadErgoTailConfig;
    return .{ .device = dev.?, .from = from.? };
}

const Op = enum(u8) { run = 1, shutdown = 2 };
const Status = enum(u8) { ok = 0, bad_device = 1, same_device = 2, failed = 3 };

const InitReq = extern struct {
    from: u32,
    last: u32,
    context: u32,
    slots: u32,
    rank: u32,
    world: u32,
    hop_bytes: u64,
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
};

const RunReq = extern struct {
    op: u8,
    prompt: u8,
    _pad: [2]u8 = .{ 0, 0 },
    n_chains: u32,
    n_rows: u32,
};

const WireChain = extern struct {
    slot: u32,
    p0: u32,
    len: u32,
};

fn writeAllFd(fd: std.c.fd_t, data: []const u8) !void {
    if (comptime builtin.os.tag == .windows) return error.UnsupportedPlatform;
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
    if (comptime builtin.os.tag == .windows) return error.UnsupportedPlatform;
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
    hidden: usize,
    from: u32,
    last: u32,

    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        d: *const cuda.Driver,
        primary_ctx: *const cuda.Context,
        checkpoint: []const u8,
        hidden: usize,
        context: usize,
        slots: usize,
        rank: usize,
        world: usize,
        parent_lib: ?*const cuda.nccl.Library,
        parent_comm: cuda.nccl.Comm,
        parent_stream: cuda.Stream,
        spec: Spec,
        total_layers: usize,
    ) !*Tail {
        if (comptime builtin.os.tag != .linux) return error.UnsupportedPlatform;
        const primary_uuid = try primary_ctx.uuid();
        const hop_bytes = fwd.prompt_rows * hidden * 4; // F32 residual stream

        var hop = try cuda.HostBuffer.alloc(d, hop_bytes);
        errdefer hop.free();

        var shm_path_buf: [128]u8 = @splat(0);
        const pid = std.c.getpid();
        const now: u64 = @truncate(@as(u96, @bitCast(std.Io.Clock.awake.now(io).toNanoseconds())));
        const shm_path = std.fmt.bufPrint(shm_path_buf[0..127], "/dev/shm/tf-ergo-tail-{d}-{x}.bin", .{ pid, now }) catch return error.BadErgoTailConfig;
        const shm_path_z: [*:0]const u8 = @ptrCast(shm_path.ptr);
        const shm_fd = std.c.open(shm_path_z, .{ .ACCMODE = .RDWR, .CREAT = true, .EXCL = true }, @as(std.c.mode_t, 0o600));
        if (shm_fd < 0) return error.BadErgoTailConfig;
        defer _ = std.c.close(shm_fd);
        errdefer _ = std.c.unlink(shm_path_z);

        if (std.c.ftruncate(shm_fd, @intCast(hop_bytes)) != 0) return error.BadErgoTailConfig;
        const shm = try std.posix.mmap(null, hop_bytes, .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED }, shm_fd, 0);
        errdefer std.posix.munmap(shm);

        const exe_path = try std.process.executablePathAlloc(io, gpa);
        defer gpa.free(exe_path);
        var dev_env_buf: [64]u8 = undefined;
        const dev_env = std.fmt.bufPrint(&dev_env_buf, "CUDA_VISIBLE_DEVICES={d}", .{spec.device}) catch return error.BadErgoTailConfig;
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
            .from = spec.from,
            .last = @intCast(total_layers),
            .context = @intCast(context),
            .slots = @intCast(slots),
            .rank = @intCast(rank),
            .world = @intCast(world),
            .hop_bytes = hop_bytes,
            .device_ordinal = spec.device,
            .primary_uuid = primary_uuid,
            .checkpoint_len = @intCast(checkpoint.len),
            .shm_path_len = @intCast(shm_path.len),
        };
        try writeAllFd(req_fd, std.mem.asBytes(&init_req));
        try writeAllFd(req_fd, checkpoint);
        try writeAllFd(req_fd, shm_path);

        if (world > 1) {
            const plib = parent_lib orelse return error.BadErgoTailConfig;
            const pst = readStatus(rep_fd) catch return error.BadTailDevice;
            switch (pst) {
                .ok => {},
                .bad_device => return error.BadTailDevice,
                .same_device => return error.TailSameDevice,
                .failed => return error.BadErgoTailConfig,
            }
            var uid: cuda.nccl.UniqueId = .{ .internal = @splat(0) };
            if (rank == 0) readExactFd(rep_fd, &uid.internal) catch return error.BadErgoTailConfig;
            var dev_uid = try cuda.DeviceBuffer.alloc(d, uid.internal.len);
            defer dev_uid.free();
            if (rank == 0) try dev_uid.upload(0, &uid.internal);
            try plib.check(plib.api.ncclBroadcast(dev_uid.ptr, dev_uid.ptr, uid.internal.len, .u8, 0, parent_comm, parent_stream.handle), "ergo tail ncclBroadcast");
            try parent_stream.synchronize();
            if (rank > 0) {
                try dev_uid.download(0, &uid.internal);
                try writeAllFd(req_fd, &uid.internal);
            }
        }

        var reply: InitReply = .{ .status = @intFromEnum(Status.failed) };
        readExactFd(rep_fd, std.mem.asBytes(&reply)) catch return error.BadTailDevice;
        _ = std.c.unlink(shm_path_z);
        if (reply.status != @intFromEnum(Status.ok)) return error.TailWorkerInitFailed;

        std.log.info("ergo tail worker ready: device={d} sm_{d} layers={d}..{d} resident={d:.2} GiB", .{ spec.device, reply.sm, spec.from, total_layers, @as(f64, @floatFromInt(reply.resident_bytes)) / (1024.0 * 1024.0 * 1024.0) });

        const self = try gpa.create(Tail);
        self.* = .{
            .gpa = gpa,
            .io = io,
            .d = d,
            .child = child,
            .req_fd = req_fd,
            .rep_fd = rep_fd,
            .shm = shm,
            .hop = hop,
            .hidden = hidden,
            .from = spec.from,
            .last = @intCast(total_layers),
        };
        return self;
    }

    pub fn deinit(t: *Tail) void {
        const cmd: RunReq = .{ .op = @intFromEnum(Op.shutdown), .prompt = 0, .n_chains = 0, .n_rows = 0 };
        writeAllFd(t.req_fd, std.mem.asBytes(&cmd)) catch {};
        if (t.child.stdin) |f| f.close(t.io);
        if (t.child.stdout) |f| f.close(t.io);
        _ = t.child.wait(t.io) catch {};
        std.posix.munmap(t.shm);
        t.hop.free();
        t.gpa.destroy(t);
    }

    pub fn hook(t: *Tail) fwd.TailHook {
        return .{ .ctx = t, .run = runHook };
    }

    fn runHook(ctx: *anyopaque, s: cuda.Stream, res_dev: u64, chains: []const fwd.Chain, prompt: bool) anyerror!void {
        const t: *Tail = @ptrCast(@alignCast(ctx));
        var n_rows: usize = 0;
        for (chains) |ch| n_rows += ch.tokens.len;
        const bytes = n_rows * t.hidden * 4;
        try t.d.check(t.d.api.cuMemcpyDtoHAsync_v2(t.hop.bytes.ptr, res_dev, bytes, s.handle), "tail DtoH");
        try s.synchronize();
        @memcpy(t.shm[0..bytes], t.hop.bytes[0..bytes]);

        const req: RunReq = .{
            .op = @intFromEnum(Op.run),
            .prompt = @intFromBool(prompt),
            .n_chains = @intCast(chains.len),
            .n_rows = @intCast(n_rows),
        };
        try writeAllFd(t.req_fd, std.mem.asBytes(&req));
        for (chains) |ch| {
            const wc: WireChain = .{ .slot = @intCast(ch.slot), .p0 = @intCast(ch.p0), .len = @intCast(ch.tokens.len) };
            try writeAllFd(t.req_fd, std.mem.asBytes(&wc));
        }

        const st = try readStatus(t.rep_fd);
        if (st != .ok) return error.TailWorkerFailed;

        @memcpy(t.hop.bytes[0..bytes], t.shm[0..bytes]);
        try t.d.check(t.d.api.cuMemcpyHtoDAsync_v2(res_dev, t.hop.bytes.ptr, bytes, s.handle), "tail HtoD");
    }
};

/// Entrypoint for `--ergo-tail-worker` child process.
pub fn runWorker(gpa: std.mem.Allocator, io: std.Io) noreturn {
    runWorkerInner(gpa, io) catch |e| {
        std.log.err("ergo tail worker fatal: {s}", .{@errorName(e)});
        std.process.exit(1);
    };
    std.process.exit(0);
}

fn runWorkerInner(gpa: std.mem.Allocator, io: std.Io) !void {
    if (comptime builtin.os.tag != .linux) return error.UnsupportedPlatform;
    const req_fd: std.c.fd_t = 0; // stdin
    const rep_fd: std.c.fd_t = 1; // stdout

    var init_req: InitReq = undefined;
    try readExactFd(req_fd, std.mem.asBytes(&init_req));
    const checkpoint = try gpa.alloc(u8, init_req.checkpoint_len);
    defer gpa.free(checkpoint);
    try readExactFd(req_fd, checkpoint);
    const shm_path = try gpa.alloc(u8, init_req.shm_path_len + 1);
    defer gpa.free(shm_path);
    try readExactFd(req_fd, shm_path[0..init_req.shm_path_len]);
    shm_path[init_req.shm_path_len] = 0;

    var drv = try cuda.Driver.open();
    defer drv.close();
    var ctx = cuda.Context.init(&drv, 0) catch {
        if (init_req.world > 1) writeStatus(rep_fd, .bad_device) else {
            var rep: InitReply = .{ .status = @intFromEnum(Status.bad_device) };
            writeAllFd(rep_fd, std.mem.asBytes(&rep)) catch {};
        }
        return error.BadTailDevice;
    };
    defer ctx.deinit();

    const my_uuid = try ctx.uuid();
    if (std.mem.eql(u8, &my_uuid, &init_req.primary_uuid)) {
        if (init_req.world > 1) writeStatus(rep_fd, .same_device) else {
            var rep: InitReply = .{ .status = @intFromEnum(Status.same_device) };
            writeAllFd(rep_fd, std.mem.asBytes(&rep)) catch {};
        }
        return error.TailSameDevice;
    }

    var tail_group: ?cuda.tp_group.Group = null;
    defer if (tail_group) |*g| g.close();

    if (init_req.world > 1) {
        var lib = try cuda.nccl.Library.open();
        errdefer lib.close();
        writeStatus(rep_fd, .ok);
        var uid: cuda.nccl.UniqueId = .{ .internal = @splat(0) };
        if (init_req.rank == 0) {
            try lib.check(lib.api.ncclGetUniqueId(&uid), "tail ncclGetUniqueId");
            try writeAllFd(rep_fd, &uid.internal);
        } else {
            try readExactFd(req_fd, &uid.internal);
        }
        var comm: cuda.nccl.Comm = null;
        try lib.check(lib.api.ncclCommInitRank(&comm, @intCast(init_req.world), uid, @intCast(init_req.rank)), "tail ncclCommInitRank");
        tail_group = .{ .lib = lib, .comm = comm, .rank = init_req.rank, .world = init_req.world };
    }

    const shm_fd = std.c.open(@ptrCast(shm_path.ptr), .{ .ACCMODE = .RDWR }, @as(std.c.mode_t, 0));
    if (shm_fd < 0) return error.BadErgoTailConfig;
    defer _ = std.c.close(shm_fd);
    const shm = try std.posix.mmap(null, init_req.hop_bytes, .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED }, shm_fd, 0);
    defer std.posix.munmap(shm);

    var hop = try cuda.HostBuffer.alloc(&drv, init_req.hop_bytes);
    defer hop.free();

    var w = try wts.load(gpa, io, &drv, checkpoint, .{
        .rank = init_req.rank,
        .world = init_req.world,
        .first_layer = init_req.from,
        .last_layer = init_req.last,
        .load_embed = false,
        .load_head = false,
    });
    defer w.deinit();

    var k = try kern.Kernels.load(&ctx);
    defer k.deinit();
    var stream = try cuda.Stream.init(&drv, false);
    defer stream.deinit();

    var m = try fwd.Model.init(gpa, &drv, stream, &w, &k, init_req.context, init_req.slots);
    defer m.deinit();
    m.graphs_enabled = !(try @import("sys").environment.read(bool, "TF_ERGO_NO_GRAPHS", false));
    if (tail_group) |*g| {
        g.openRoce(gpa, io, &drv, stream, 1024 * 1024) catch |e| {
            std.log.warn("ergo tail[rank={d}/{d}]: RoCE fast gather unavailable ({s}), using NCCL", .{ init_req.rank, init_req.world, @errorName(e) });
        };
        if (g.fast != null) {
            std.log.info("ergo tail[rank={d}/{d}]: RoCE fast gather active (<= 1 MiB, graphs={})", .{ init_req.rank, init_req.world, m.graphs_enabled });
        }
        m.nccl_lib = &g.lib;
        m.nccl_comm = g.comm;
        m.group = g;
    }

    const reply: InitReply = .{
        .status = @intFromEnum(Status.ok),
        .sm = @intCast(try ctx.capability()),
        .resident_bytes = w.bytes,
    };
    try writeAllFd(rep_fd, std.mem.asBytes(&reply));

    var dummy_tokens: [fwd.prompt_rows]u32 = @splat(0);
    var chains_buf: [fwd.round_rows]fwd.Chain = undefined;
    const ops: kern.Ops = .{ .k = &k, .s = stream };

    while (true) {
        var req: RunReq = undefined;
        readExactFd(req_fd, std.mem.asBytes(&req)) catch break;
        if (req.op == @intFromEnum(Op.shutdown)) break;
        if (req.op != @intFromEnum(Op.run)) {
            writeStatus(rep_fd, .failed);
            break;
        }
        const nc: usize = req.n_chains;
        for (0..nc) |i| {
            var wc: WireChain = undefined;
            try readExactFd(req_fd, std.mem.asBytes(&wc));
            chains_buf[i] = .{ .slot = wc.slot, .p0 = wc.p0, .tokens = dummy_tokens[0..wc.len] };
        }
        const bytes = @as(usize, req.n_rows) * w.config.hidden * 4;
        @memcpy(hop.bytes[0..bytes], shm[0..bytes]);
        try drv.check(drv.api.cuMemcpyHtoDAsync_v2(m.s.res, hop.bytes.ptr, bytes, stream.handle), "worker HtoD");
        m.runLocalLayers(ops, chains_buf[0..nc], req.prompt != 0) catch |e| {
            std.log.err("ergo tail worker run error: {s}", .{@errorName(e)});
            writeStatus(rep_fd, .failed);
            continue;
        };
        try drv.check(drv.api.cuMemcpyDtoHAsync_v2(hop.bytes.ptr, m.s.res, bytes, stream.handle), "worker DtoH");
        try stream.synchronize();
        @memcpy(shm[0..bytes], hop.bytes[0..bytes]);
        writeStatus(rep_fd, .ok);
    }
}
