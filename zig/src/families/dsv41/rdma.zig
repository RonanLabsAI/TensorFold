//! The family's one-hop RDMA all-gather of small fp32 slices (TP decode on GB10), host half: the Python build's
//! cuda/rdma_gather.cu v7 in Zig. The staging kernel copies this rank's slice into a slot of pinned host memory and
//! rings a doorbell; the proxy thread routes the slot over one or more RDMA devices and writes the parts, with an
//! immediate, into every peer's receive slot for this rank; a peer's proxy sees each part's receive completion and,
//! once all of a sequence's parts are in, publishes it in that peer's flag; the collecting kernel waits for the flags
//! and copies the slots out in rank order (or straight into the caller's views). The kernel pair is rdma_gather.cu's
//! and runs in graphs like any other kernel; a failed write or `abort` sets an abort word every wait also reads.
const std = @import("std");
const cuda = @import("cuda");
const fabric = @import("fabric");
const seqs = @import("rdma_seq.zig");

const vabi = fabric.verbs_abi;
const Verbs = fabric.verbs.Verbs;
const DevicePtr = cuda.abi.DevicePtr;

pub const max_ranks = seqs.max_ranks;
pub const max_devices = seqs.max_devices;
const recv_depth = 256; // receive requests kept posted on every QP (a write with immediate consumes one)
const send_depth = 512;
const cq_depth = 4096;
const inline_request = 256;
// The 224-256-byte inline writes were slower on the GB300 ring.
const inline_limit: u32 = 208;
const send_inline = 1 << 3; // IBV_SEND_INLINE
const collect_threads = 256;
const chunk_min_bytes = 320 * 1024;
const chunk4_min_bytes = 640 * 1024;
const default_chunks = 2;
const mtu_4096 = 5;
const wc_recv_rdma_with_imm = 129;
const host_register_portable = 0x01;
const host_register_devicemap = 0x02;

pub const Error = error{ VerbsFailed, PostFailed, BadInfo, TooLarge, Failed, NoHostRegister } || cuda.Error || fabric.verbs.Error || std.posix.MMapError || std.Thread.SpawnError;

pub const Settings = struct {
    slots: u32 = 0, // auto: 8 on GB300 TP2, 4 elsewhere; TF_RDMA_SLOTS overrides
    max_bytes: usize,
    gid_index: u8 = 5,
    stage_blocks: u32 = 0, // auto: architecture-specific cap
    collect_blocks: u32 = 0,
    collect_grain: u32 = 4,
    single_rail_max: u32 = 256 * 1024, // TF_RDMA_SINGLE_RAIL_BYTES=0 keeps striping
    chunk: ?bool = null, // TF_RDMA_CHUNK=0 disables, =1 enables at 320 KiB
    pdl: bool = true,
    own_early: bool = true,
    unroll: bool = true,
    fence: bool = true,
    probing: bool = false,
};

/// QPs are indexed by device. With two rails, indices 2 and 3 describe the devices' whole-slot QPs.
pub const Info = extern struct {
    devices: u32,
    qpn: [max_devices]u32,
    psn: [max_devices]u32,
    rkey: [max_devices]u32,
    gid: [max_devices][16]u8,
    layout: u32, // protocol version, chunking and slot count, in the old alignment gap
    recv: u64,
};

/// The kernel pair, from the family's rdma_gather fatbin.
pub const Kernels = struct {
    stage: cuda.Function,
    collect: cuda.Function,
    collect_into: cuda.Function,
    stage_bf16: cuda.Function,
    collect_into_bf16: cuda.Function,
    chunks: ?ChunkKernels = null,

    const ChunkKernels = struct {
        stage: cuda.Function,
        stage_bf16: cuda.Function,
        collect: cuda.Function,
        collect_bf16: cuda.Function,
    };

    pub fn load(m: cuda.Module) cuda.Error!Kernels {
        var chunk_stage: cuda.abi.Function = null;
        const rc = m.d.api.cuModuleGetFunction(&chunk_stage, m.handle, "dsv41_rdma_stage_chunk");
        const chunks: ?ChunkKernels = if (rc == cuda.abi.error_not_found) null else blk: {
            try m.d.check(rc, "cuModuleGetFunction");
            break :blk .{
                .stage = .{ .d = m.d, .handle = chunk_stage },
                .stage_bf16 = try m.function("dsv41_rdma_stage_bf16_chunk"),
                .collect = try m.function("dsv41_rdma_collect_chunk"),
                .collect_bf16 = try m.function("dsv41_rdma_collect_bf16_chunk"),
            };
        };
        return .{
            .stage = try m.function("dsv41_rdma_stage"),
            .collect = try m.function("dsv41_rdma_collect"),
            .collect_into = try m.function("dsv41_rdma_collect_into"),
            .stage_bf16 = try m.function("dsv41_rdma_stage_bf16"),
            .collect_into_bf16 = try m.function("dsv41_rdma_collect_into_bf16"),
            .chunks = chunks,
        };
    }
};

/// cuMemHostRegister / cuMemHostUnregister, which the runtime's driver table does not hold.
const HostReg = struct {
    lib: std.DynLib,
    register: *const fn (?*anyopaque, usize, c_uint) callconv(.c) cuda.abi.Result,
    unregister: *const fn (?*anyopaque) callconv(.c) cuda.abi.Result,

    fn open() Error!HostReg {
        var lib = std.DynLib.open("libcuda.so.1") catch return error.NoHostRegister;
        errdefer lib.close();
        return .{
            .lib = lib,
            .register = lib.lookup(*const fn (?*anyopaque, usize, c_uint) callconv(.c) cuda.abi.Result, "cuMemHostRegister_v2") orelse return error.NoHostRegister,
            .unregister = lib.lookup(*const fn (?*anyopaque) callconv(.c) cuda.abi.Result, "cuMemHostUnregister") orelse return error.NoHostRegister,
        };
    }
};

extern "c" fn mlock(addr: *const anyopaque, len: usize) c_int;

/// Zeroed pages registered with CUDA (mapped, portable). On GB10 the GPU reaches them over the coherent path of its own
/// memory, where cuMemHostAlloc memory goes through an uncached one; mlock keeps them resident (best effort).
const Pinned = struct {
    mem: []align(std.heap.page_size_min) u8,
    dev: DevicePtr,

    fn alloc(d: *const cuda.Driver, hr: *const HostReg, len: usize) Error!Pinned {
        const n = std.mem.alignForward(usize, len, 1 << 16);
        const mem = try std.posix.mmap(null, n, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
        errdefer std.posix.munmap(mem);
        @memset(mem, 0);
        _ = mlock(mem.ptr, mem.len);
        try d.check(hr.register(mem.ptr, mem.len, host_register_portable | host_register_devicemap), "cuMemHostRegister");
        var dev: DevicePtr = 0;
        try d.check(d.api.cuMemHostGetDevicePointer_v2(&dev, mem.ptr, 0), "cuMemHostGetDevicePointer");
        return .{ .mem = mem, .dev = dev };
    }

    fn free(p: *Pinned, hr: *const HostReg) void {
        _ = hr.unregister(p.mem.ptr);
        std.posix.munmap(p.mem);
    }
};

/// One RDMA device and CQ. A two-rail ring uses separate QPs for striped writes and whole-slot writes, so the
/// receiver can distinguish them by QP while keeping the sequence immediate unchanged.
const Nic = struct {
    ctx: *vabi.Context,
    pd: *vabi.Pd,
    cq: *vabi.Cq,
    mr_send: *vabi.Mr,
    mr_recv: *vabi.Mr,
    gid: [16]u8,
    qps: [2][max_ranks]?*vabi.Qp = @splat(@splat(null)),
    inline_max: [2][max_ranks]u32 = @splat(@splat(0)),
    psns: [2][max_ranks]u32 = @splat(@splat(0)),
};

const Peer = struct {
    qpn: [max_devices]u32 = @splat(0),
    psn: [max_devices]u32 = @splat(0),
    rkey: [max_devices]u32 = @splat(0),
    gid: [max_devices][16]u8 = @splat(@splat(0)),
    recv: u64 = 0,
};

pub const Ring = struct {
    d: *const cuda.Driver,
    verbs: Verbs,
    v: *const Verbs = undefined,
    k: Kernels,
    s: Settings,
    gb300: bool,
    chunks: u32,
    chunks_auto: bool,
    rank: u32,
    world: u32,
    hr: HostReg,
    send: Pinned,
    recv: Pinned,
    meta: Pinned,
    scalars: cuda.DeviceBuffer, // seq (u64), staged (u32), optional probe (4 counters + timestamp per slot)
    nics: [max_devices]Nic = undefined,
    nd: u32 = 0,
    peers: [max_ranks]Peer = @splat(.{}),
    proxy: ?std.Thread = null,
    failure_peer: ?*Ring = null,
    running: std.atomic.Value(bool) = .init(false),
    failed: std.atomic.Value(bool) = .init(false),
    why: [128]u8 = @splat(0),

    // the metadata block: flags [slots][world], doorbell, sizes [slots], sent [slots], abort word
    fn flags(r: *const Ring) [*]u64 {
        return @ptrCast(@alignCast(r.meta.mem.ptr));
    }
    fn doorbell(r: *const Ring) *u64 {
        return &r.flags()[r.s.slots * r.world];
    }
    fn sizes(r: *const Ring) [*]u64 {
        return r.flags() + r.s.slots * r.world + 1;
    }
    fn sent(r: *const Ring) [*]u64 {
        return r.sizes() + r.s.slots;
    }
    fn abortWord(r: *const Ring) *u64 {
        return &r.sent()[r.s.slots];
    }
    fn metaDev(r: *const Ring, p: anytype) DevicePtr {
        return r.meta.dev + (@intFromPtr(p) - @intFromPtr(r.meta.mem.ptr));
    }

    /// Rings, metadata and queue pairs (in INIT, receives posted) on `devices`; `connect` with every rank's `info` next.
    pub fn create(gpa: std.mem.Allocator, d: *const cuda.Driver, k: Kernels, devices: []const []const u8, rank: u32, world: u32, settings: Settings) Error!*Ring {
        if (world < 2 or world > max_ranks or rank >= world or devices.len == 0 or devices.len > max_devices) return error.BadInfo;
        const gb300 = k.chunks != null and try k.stage.attribute(.binary_version) == 103;
        var s = settings;
        s.slots = try envInt("TF_RDMA_SLOTS", if (s.slots != 0) s.slots else if (gb300 and world == 2) 8 else 4);
        s.single_rail_max = try envInt("TF_RDMA_SINGLE_RAIL_BYTES", s.single_rail_max);
        if (std.c.getenv("TF_RDMA_CHUNK")) |value| {
            const mode = std.fmt.parseInt(u1, std.mem.span(value), 10) catch return error.BadInfo;
            s.chunk = mode != 0;
        }
        const env_chunks = std.c.getenv("TF_RDMA_CHUNKS") != null;
        const requested_chunks = try envInt("TF_RDMA_CHUNKS", default_chunks);
        if (requested_chunks < 2 or requested_chunks > 4) return error.BadInfo;
        // Both ranks can stage a full gather before either begins collecting; keep two gathers' slots.
        const chunks = if (k.chunks == null or world != 2 or devices.len != 2 or s.slots < 2 * requested_chunks)
            0
        else if (s.chunk orelse gb300)
            requested_chunks
        else
            0;
        const chunks_auto = chunks != 0 and !env_chunks and s.slots >= 8;
        if (s.stage_blocks == 0) s.stage_blocks = if (gb300) 64 else 16;
        if (s.collect_blocks == 0) s.collect_blocks = if (gb300) 96 else 48;
        if (s.slots < 2 or s.slots > seqs.max_slots or s.max_bytes == 0 or s.max_bytes % 64 != 0) return error.BadInfo;
        const r = try gpa.create(Ring);
        errdefer gpa.destroy(r);
        var verbs = try Verbs.open(null);
        errdefer verbs.close();
        var hr = try HostReg.open();
        errdefer hr.lib.close();
        var send = try Pinned.alloc(d, &hr, s.slots * s.max_bytes);
        errdefer send.free(&hr);
        var recv = try Pinned.alloc(d, &hr, s.slots * world * s.max_bytes);
        errdefer recv.free(&hr);
        var meta = try Pinned.alloc(d, &hr, (s.slots * world + 1 + 2 * s.slots + 1) * 8);
        errdefer meta.free(&hr);
        var scalars = try cuda.DeviceBuffer.alloc(d, if (s.probing) 16 + (4 + @as(usize, s.slots)) * 8 else 16);
        errdefer scalars.free();
        try scalars.fill8(0, null);
        r.* = .{ .d = d, .verbs = verbs, .k = k, .s = s, .gb300 = gb300, .chunks = chunks, .chunks_auto = chunks_auto, .rank = rank, .world = world, .hr = hr, .send = send, .recv = recv, .meta = meta, .scalars = scalars };
        r.v = &r.verbs;
        errdefer for (r.nics[0..r.nd]) |*n| r.closeNic(n);
        for (devices) |name| {
            r.nics[r.nd] = try r.openNic(name, devices.len == 2);
            r.nd += 1;
        }
        return r;
    }

    fn openNic(r: *Ring, name: []const u8, whole_slot: bool) Error!Nic {
        const api = r.v.api;
        const ctx = try r.v.openDevice(name);
        errdefer _ = api.ibv_close_device(ctx);
        const pd = api.ibv_alloc_pd(ctx) orelse return error.VerbsFailed;
        errdefer _ = api.ibv_dealloc_pd(pd);
        const cq = api.ibv_create_cq(ctx, cq_depth, null, null, 0) orelse return error.VerbsFailed;
        errdefer _ = api.ibv_destroy_cq(cq);
        const access = vabi.access_local_write | vabi.access_remote_write;
        const mr_send = api.ibv_reg_mr(pd, r.send.mem.ptr, r.send.mem.len, access) orelse return error.VerbsFailed;
        errdefer _ = api.ibv_dereg_mr(mr_send);
        const mr_recv = api.ibv_reg_mr(pd, r.recv.mem.ptr, r.recv.mem.len, access) orelse return error.VerbsFailed;
        errdefer _ = api.ibv_dereg_mr(mr_recv);
        const gid = try r.v.gid(ctx, 1, r.s.gid_index);
        var nic: Nic = .{ .ctx = ctx, .pd = pd, .cq = cq, .mr_send = mr_send, .mr_recv = mr_recv, .gid = gid.raw };
        errdefer closeQps(r.v, &nic);
        for (0..if (whole_slot) @as(usize, 2) else 1) |kind| {
            for (0..r.world) |p| {
                if (p == r.rank) continue;
                const request: vabi.QpInitAttr = .{ .send_cq = cq, .recv_cq = cq, .cap = .{ .max_send_wr = send_depth, .max_recv_wr = recv_depth, .max_send_sge = 1, .max_recv_sge = 1, .max_inline_data = if (r.gb300) inline_request else 0 }, .qp_type = vabi.qpt_rc };
                var init = request;
                const qp = api.ibv_create_qp(pd, &init) orelse blk: {
                    if (request.cap.max_inline_data == 0) return error.VerbsFailed;
                    init = request;
                    init.cap.max_inline_data = 0;
                    break :blk api.ibv_create_qp(pd, &init) orelse return error.VerbsFailed;
                };
                nic.qps[kind][p] = qp;
                nic.inline_max[kind][p] = @min(init.cap.max_inline_data, if (request.cap.max_inline_data != 0) inline_limit else 0);
                var a: vabi.QpAttr = .{ .qp_state = vabi.qps_init, .port_num = 1, .qp_access_flags = vabi.access_remote_write };
                const m = vabi.mask;
                if (api.ibv_modify_qp(qp, &a, m.state | m.pkey_index | m.port | m.access_flags) != 0) return error.VerbsFailed;
                for (0..recv_depth) |_| try postRecv(ctx, qp);
                nic.psns[kind][p] = (qp.qp_num *% 2654435761) & 0xFF_FFFF;
            }
        }
        return nic;
    }

    fn closeNic(r: *Ring, n: *Nic) void {
        const api = r.v.api;
        closeQps(r.v, n);
        _ = api.ibv_dereg_mr(n.mr_recv);
        _ = api.ibv_dereg_mr(n.mr_send);
        _ = api.ibv_destroy_cq(n.cq);
        _ = api.ibv_dealloc_pd(n.pd);
        _ = api.ibv_close_device(n.ctx);
    }

    fn closeQps(v: *const Verbs, nic: *const Nic) void {
        for (nic.qps) |qs| for (qs) |q| {
            if (q) |qp| _ = v.api.ibv_destroy_qp(qp);
        };
    }

    pub fn destroy(r: *Ring, gpa: std.mem.Allocator) void {
        r.stop();
        for (r.nics[0..r.nd]) |*n| r.closeNic(n);
        r.scalars.free();
        r.meta.free(&r.hr);
        r.recv.free(&r.hr);
        r.send.free(&r.hr);
        r.hr.lib.close();
        r.verbs.close();
        gpa.destroy(r);
    }

    /// What peer `p`'s queue pairs toward this rank need.
    pub fn info(r: *const Ring, p: u32) Info {
        var out: Info = std.mem.zeroes(Info);
        out.devices = r.nd;
        out.layout = r.layout();
        out.recv = @intFromPtr(r.recv.mem.ptr);
        for (r.nics[0..r.nd], 0..) |n, d| {
            for (0..r.qpKinds()) |kind| {
                const i = d + kind * r.nd;
                out.qpn[i] = if (n.qps[kind][p]) |qp| qp.qp_num else 0;
                out.psn[i] = n.psns[kind][p];
            }
            out.rkey[d] = n.mr_recv.rkey;
            out.gid[d] = n.gid;
        }
        return out;
    }

    fn layout(r: *const Ring) u32 {
        // Encode chunk crossover + chunking mode (auto 2/4-chunk vs fixed N-chunk) so peers must agree.
        const chunk_min: u32 = if (r.chunks != 0) chunk_min_bytes else 0;
        const mode: u32 = if (r.chunks == 0) 0 else if (r.chunks_auto) 3 else (r.chunks -| default_chunks);
        return (chunk_min << 6) | (mode << 6) | 0x20 | r.s.slots;
    }

    fn qpKinds(r: *const Ring) usize {
        return if (r.nd == 2) 2 else 1;
    }

    /// `remote[p]`: what rank p's `info(rank)` gave. Moves every QP to RTR and RTS (the Python build's attributes).
    pub fn connect(r: *Ring, remote: []const Info) Error!void {
        if (remote.len != r.world) return error.BadInfo;
        const api = r.v.api;
        const m = vabi.mask;
        for (remote, 0..) |ri, p| {
            if (p == r.rank) continue;
            if (ri.devices != r.nd or ri.layout != r.layout()) return error.BadInfo;
            const peer = &r.peers[p];
            peer.* = .{ .qpn = ri.qpn, .psn = ri.psn, .rkey = ri.rkey, .gid = ri.gid, .recv = ri.recv };
            for (r.nics[0..r.nd], 0..) |n, d| {
                for (0..r.qpKinds()) |kind| {
                    const i = d + kind * r.nd;
                    const qp = n.qps[kind][p].?;
                    var a: vabi.QpAttr = .{ .qp_state = vabi.qps_rtr, .path_mtu = mtu_4096, .dest_qp_num = ri.qpn[i], .rq_psn = ri.psn[i], .max_dest_rd_atomic = 1, .min_rnr_timer = 12 };
                    a.ah_attr = .{ .grh = .{ .dgid = .{ .raw = ri.gid[d] }, .sgid_index = r.s.gid_index, .hop_limit = 64 }, .is_global = 1, .port_num = 1 };
                    if (api.ibv_modify_qp(qp, &a, m.state | m.av | m.path_mtu | m.dest_qpn | m.rq_psn | m.max_dest_rd_atomic | m.min_rnr_timer) != 0) return error.VerbsFailed;
                    a = .{ .qp_state = vabi.qps_rts, .timeout = 14, .retry_cnt = 7, .rnr_retry = 7, .sq_psn = n.psns[kind][p], .max_rd_atomic = 1 };
                    if (api.ibv_modify_qp(qp, &a, m.state | m.timeout | m.retry_cnt | m.rnr_retry | m.sq_psn | m.max_qp_rd_atomic) != 0) return error.VerbsFailed;
                }
            }
        }
    }

    pub fn start(r: *Ring) Error!void {
        if (r.running.swap(true, .acq_rel)) return;
        r.proxy = try std.Thread.spawn(.{}, proxyLoop, .{r});
    }

    pub fn stop(r: *Ring) void {
        if (r.running.swap(false, .acq_rel)) if (r.proxy) |t| t.join();
        r.proxy = null;
    }

    /// Every wait on this rank gives up from now on (a watchdog lost a peer); `failure` says why.
    pub fn abort(r: *Ring, why: []const u8) void {
        r.fail(why);
    }

    pub fn failure(r: *const Ring) ?[]const u8 {
        if (!r.failed.load(.acquire)) return null;
        return std.mem.sliceTo(&r.why, 0);
    }

    fn fail(r: *Ring, why: []const u8) void {
        r.failLocal(why);
        if (r.failure_peer) |peer| peer.failLocal(why);
    }

    fn failLocal(r: *Ring, why: []const u8) void {
        if (!r.failed.swap(true, .acq_rel)) {
            const n = @min(why.len, r.why.len - 1);
            @memcpy(r.why[0..n], why[0..n]);
        }
        @atomicStore(u64, r.abortWord(), 1, .release);
    }

    fn proxyLoop(r: *Ring) void {
        const nd = r.nd;
        var sends: seqs.Sends = .{ .slots = r.s.slots };
        var arrivals: seqs.Arrivals = .{ .nd = nd, .slots = r.s.slots };
        var posted: u64 = 0;
        var wc: [64]vabi.Wc = undefined;
        while (r.running.load(.monotonic)) {
            const ring = @atomicLoad(u64, r.doorbell(), .acquire);
            while (posted < ring) {
                const q = posted + 1;
                const slot: usize = @intCast(q % r.s.slots);
                const size = @atomicLoad(u64, &r.sizes()[slot], .acquire);
                const n = size & ~seqs.force_stripe;
                const single = seqs.singleRail(size, r.s.single_rail_max, nd, q);
                const rail_count: u32 = if (single != null) 1 else nd;
                const first = single orelse 0;
                const qp_kind = @intFromBool(single != null);
                sends.post(q, (r.world - 1) * rail_count);
                for (r.nics[first..][0..rail_count], 0..) |nic, i| {
                    const d = first + i;
                    const pt = seqs.part(n, rail_count, @intCast(i));
                    const off: usize = @intCast(pt.off);
                    const len: usize = @intCast(pt.len);
                    for (0..r.world) |p| {
                        if (p == r.rank) continue;
                        const local = r.send.mem[slot * r.s.max_bytes + off ..][0..len];
                        const at: u64 = @intCast((slot * r.world + r.rank) * r.s.max_bytes + off);
                        postWrite(nic.ctx, nic.qps[qp_kind][p].?, local, nic.mr_send.lkey, r.peers[p].recv + at, r.peers[p].rkey[d], q, nic.inline_max[qp_kind][p]) catch {
                            r.fail("ibv_post_send failed");
                            return;
                        };
                    }
                }
                posted = q;
            }
            for (r.nics[0..nd], 0..) |*nic, d| {
                const k = nic.ctx.ops.poll_cq(nic.cq, wc.len, &wc);
                if (k < 0) {
                    r.fail("ibv_poll_cq failed");
                    return;
                }
                for (wc[0..@intCast(k)]) |w| {
                    if (w.status != vabi.wc_success) {
                        r.fail(r.v.statusText(w.status));
                        return;
                    }
                    if (w.opcode == wc_recv_rdma_with_imm) {
                        const lane = r.peerQp(nic, w.qp_num) orelse {
                            r.fail("receive completion on an unknown QP");
                            return;
                        };
                        const got = arrivals.arrive(lane.peer, d, w.imm_data, lane.single) orelse {
                            r.fail("unexpected RDMA sequence or rail");
                            return;
                        };
                        var q = got.from;
                        while (q <= got.to) : (q += 1) @atomicStore(u64, r.flagAt(q, lane.peer), q, .release);
                        postRecv(nic.ctx, lane.qp) catch {
                            r.fail("ibv_post_recv failed");
                            return;
                        };
                    } else if (sends.complete(w.wr_id)) |q| {
                        @atomicStore(u64, &r.sent()[@as(usize, @intCast(q % r.s.slots))], q, .release);
                    }
                }
            }
        }
    }

    fn flagAt(r: *const Ring, q: u64, p: usize) *u64 {
        const slot: usize = @intCast(q % r.s.slots);
        return &r.flags()[slot * r.world + p];
    }

    fn peerQp(r: *const Ring, nic: *const Nic, qpn: u32) ?struct { peer: usize, qp: *vabi.Qp, single: bool } {
        for (0..r.qpKinds()) |kind| {
            for (nic.qps[kind][0..r.world], 0..) |entry, p| {
                if (entry) |qp| {
                    if (qp.qp_num == qpn) return .{ .peer = p, .qp = qp, .single = kind == 1 };
                }
            }
        }
        return null;
    }

    fn scalar(r: *const Ring, offset: usize) DevicePtr {
        return r.scalars.ptr + offset;
    }

    /// recv [world x n4 float4] <- every rank's send [n4 float4] (fp32, 16-byte aligned), on `stream`.
    pub fn gather(r: *Ring, stream: cuda.Stream, send: DevicePtr, n4: u32, recv: DevicePtr) Error!void {
        return r.gatherPacked(stream, send, n4, recv, false);
    }

    /// Gather 16-byte-aligned fp32 slices through the ring in BF16, widening directly into [world, count].
    pub fn gatherBf16(r: *Ring, stream: cuda.Stream, send: DevicePtr, count: usize, recv: DevicePtr) Error!void {
        if (count % 8 != 0) return error.BadInfo;
        return r.gatherPacked(stream, send, std.math.cast(u32, count / 8) orelse return error.TooLarge, recv, true);
    }

    fn gatherPacked(r: *Ring, stream: cuda.Stream, send: DevicePtr, vectors: u32, recv: DevicePtr, bf16: bool) Error!void {
        if (r.failure() != null) return error.Failed;
        const wire_bytes = @as(usize, vectors) * 16;
        if (wire_bytes > r.s.max_bytes) return error.TooLarge;
        const vector_bytes: u64 = if (bf16) 32 else 16;
        const own_bytes = @as(u64, vectors) * vector_bytes;
        const own: DevicePtr = if (r.s.own_early) recv + r.rank * own_bytes else 0;
        const n_chunks: u32 = if (r.chunks == 0 or wire_bytes < chunk_min_bytes)
            0
        else if (r.chunks_auto and wire_bytes >= chunk4_min_bytes)
            4
        else
            r.chunks;
        if (n_chunks != 0) {
            switch (n_chunks) {
                2 => try r.gatherChunks(2, stream, send, recv, own, vectors, vector_bytes, bf16),
                3 => try r.gatherChunks(3, stream, send, recv, own, vectors, vector_bytes, bf16),
                4 => try r.gatherChunks(4, stream, send, recv, own, vectors, vector_bytes, bf16),
                else => unreachable,
            }
        } else {
            try r.stage(stream, send, vectors, own, vectors, vectors, bf16, false);
            try r.collectPacked(stream, send, recv, vectors, vectors, bf16, false, 0);
        }
    }

    fn gatherChunks(r: *Ring, comptime count: u32, stream: cuda.Stream, send: DevicePtr, recv: DevicePtr, own: DevicePtr, vectors: u32, vector_bytes: u64, bf16: bool) Error!void {
        const chunks = chunkPlan(count, vectors);
        var offset: u32 = 0;
        inline for (0..count) |i| {
            const n = chunks[i];
            const at = @as(u64, offset) * vector_bytes;
            try r.stage(stream, send + at, n, if (own != 0) own + at else 0, n, n, bf16, true);
            offset += n;
        }
        offset = 0;
        inline for (0..count) |i| {
            const at = @as(u64, offset) * vector_bytes;
            try r.collectPacked(stream, send + at, recv + at, chunks[i], vectors, bf16, true, count - 1 - i);
            offset += chunks[i];
        }
    }

    fn collectPacked(r: *Ring, stream: cuda.Stream, send: DevicePtr, recv: DevicePtr, vectors: u32, rank_vectors: u32, bf16: bool, chunk: bool, seq_back: c_int) Error!void {
        var a: cuda.Args = .{};
        a.add(send);
        a.add(recv);
        a.add(@as(c_int, @intCast(vectors)));
        a.add(r.recv.dev);
        a.add(r.metaDev(r.flags()));
        a.add(r.scalar(0));
        a.add(@as(c_int, @intCast(r.rank)));
        a.add(@as(c_int, @intCast(r.world)));
        a.add(@as(c_int, @intCast(r.s.slots)));
        a.add(@as(u64, r.s.max_bytes));
        a.add(r.probe());
        a.add(r.metaDev(r.abortWord()));
        a.add(@as(c_int, @intFromBool(r.s.own_early)));
        a.add(@as(c_int, @intFromBool(r.s.unroll)));
        a.add(@as(c_int, @intFromBool(r.s.pdl)));
        const kernel = if (chunk) blk: {
            a.add(@as(c_int, @intCast(rank_vectors)));
            a.add(seq_back);
            const k = r.k.chunks.?;
            break :blk if (bf16) k.collect_bf16 else k.collect;
        } else if (bf16) r.k.collect_into_bf16 else r.k.collect;
        const blocks = r.collectBlocks(@as(u64, vectors) * r.world);
        try cuda.launch.launch(kernel, .{ .grid = .{ .x = @intCast(blocks), .y = 1, .z = 1 }, .block = .{ .x = collect_threads, .y = 1, .z = 1 }, .pdl = r.s.pdl }, stream, &a);
    }

    /// A rank's slice in `dsts` (its rows `row4` float4 wide, `stride4` apart; ptr 0: not copied out).
    pub const Dst = struct { ptr: DevicePtr = 0, row4: u32 = 0, stride4: u64 = 0 };

    /// Every rank's [rows, w_p] fp32 slice straight into dsts[p]; `send` is this rank's slice, contiguous. Every rank
    /// names the same widths, so each peer's ring slot holds rows x w_p floats.
    pub fn gatherInto(r: *Ring, stream: cuda.Stream, send: DevicePtr, rows: u32, own_row4: u32, dsts: []const Dst) Error!void {
        if (r.failure() != null) return error.Failed;
        if (dsts.len != r.world) return error.BadInfo;
        const n4 = rows * own_row4;
        if (@as(usize, n4) * 16 > r.s.max_bytes) return error.TooLarge;
        const D = extern struct { ptr: [8]u64, stride4: [8]i64, row4: [8]c_int };
        var dd: D = std.mem.zeroes(D);
        var copy4: u64 = 0;
        for (dsts, 0..) |t, p| {
            if (t.ptr == 0) continue;
            if (@as(usize, rows) * t.row4 * 16 > r.s.max_bytes) return error.TooLarge;
            dd.ptr[p] = t.ptr;
            dd.row4[p] = @intCast(t.row4);
            dd.stride4[p] = @intCast(t.stride4);
            if (p != r.rank) copy4 += @as(u64, rows) * t.row4;
        }
        const mine = dsts[r.rank];
        try r.stage(stream, send, n4, mine.ptr, if (mine.ptr != 0) mine.row4 else n4, if (mine.ptr != 0) mine.stride4 else n4, false, false);
        var a: cuda.Args = .{};
        a.add(dd);
        a.add(@as(c_int, @intCast(rows)));
        a.add(r.recv.dev);
        a.add(r.metaDev(r.flags()));
        a.add(r.scalar(0));
        a.add(@as(c_int, @intCast(r.rank)));
        a.add(@as(c_int, @intCast(r.world)));
        a.add(@as(c_int, @intCast(r.s.slots)));
        a.add(@as(u64, r.s.max_bytes));
        a.add(r.probe());
        a.add(r.metaDev(r.abortWord()));
        a.add(@as(c_int, @intFromBool(r.s.pdl)));
        const blocks = r.collectBlocks(copy4);
        try cuda.launch.launch(r.k.collect_into, .{ .grid = .{ .x = @intCast(blocks), .y = 1, .z = 1 }, .block = .{ .x = collect_threads, .y = 1, .z = 1 }, .pdl = r.s.pdl }, stream, &a);
    }

    fn probe(r: *const Ring) DevicePtr {
        return if (r.s.probing) r.scalar(16) else 0;
    }

    fn collectBlocks(r: *const Ring, vectors: u64) u32 {
        const per = collect_threads * (if (r.gb300) @max(1, r.s.collect_grain / 2) else r.s.collect_grain);
        return @intCast(std.math.clamp((vectors + per - 1) / per, 1, r.s.collect_blocks));
    }

    fn stage(r: *Ring, stream: cuda.Stream, send: DevicePtr, n4: u32, own: DevicePtr, own_row4: u32, own_stride4: u64, bf16: bool, chunk: bool) Error!void {
        var a: cuda.Args = .{};
        a.add(send);
        a.add(@as(c_int, @intCast(n4)));
        a.add(r.send.dev);
        a.add(r.metaDev(r.sizes()));
        a.add(r.metaDev(r.doorbell()));
        a.add(r.metaDev(r.sent()));
        a.add(r.scalar(0));
        a.add(@as(c_int, @intCast(r.s.slots)));
        a.add(@as(u64, r.s.max_bytes));
        a.add(r.probe());
        a.add(r.metaDev(r.abortWord()));
        a.add(r.scalar(8));
        a.add(@as(c_int, @intFromBool(r.s.fence)));
        a.add(own);
        if (!bf16) {
            a.add(@as(c_int, @intCast(own_row4)));
            a.add(@as(c_longlong, @intCast(own_stride4)));
        }
        a.add(@as(c_int, @intFromBool(r.s.pdl)));
        const stage_threads: u32 = if (r.gb300) 256 else 512;
        const stage_grain: u32 = if (r.gb300 and n4 <= 256 * 1024 / 16) 1 else 2;
        const per = stage_grain * stage_threads;
        const blocks = std.math.clamp((@as(u64, n4) + per - 1) / per, 1, r.s.stage_blocks);
        const kernel = if (chunk) (if (bf16) r.k.chunks.?.stage_bf16 else r.k.chunks.?.stage) else if (bf16) r.k.stage_bf16 else r.k.stage;
        try cuda.launch.launch(kernel, .{ .grid = .{ .x = @intCast(blocks), .y = 1, .z = 1 }, .block = .{ .x = stage_threads, .y = 1, .z = 1 }, .pdl = r.s.pdl }, stream, &a);
    }

    /// Mean ns for stage, doorbell to every flag and copy-out, followed by count. Each chunk counts as a sample.
    pub fn probes(r: *Ring) Error![4]f64 {
        if (!r.s.probing) return @splat(0);
        var host: [4]u64 = undefined;
        try r.scalars.download(16, std.mem.sliceAsBytes(&host));
        try r.d.check(r.d.api.cuMemsetD8_v2(r.scalar(16), 0, @sizeOf(@TypeOf(host))), "cuMemsetD8");
        const n: f64 = if (host[3] > 0) @floatFromInt(host[3]) else 1;
        return .{ @as(f64, @floatFromInt(host[0])) / n, @as(f64, @floatFromInt(host[1])) / n, @as(f64, @floatFromInt(host[2])) / n, @floatFromInt(host[3]) };
    }
};

fn chunkPlan(count: u32, vectors: u32) [4]u32 {
    // Even vector boundaries keep later FP32 chunks 32-byte aligned. The last owns any remainder.
    const step = std.mem.alignForward(u32, vectors / count, 2);
    var sizes: [4]u32 = undefined;
    @memset(sizes[0 .. count - 1], step);
    sizes[count - 1] = vectors - step * (count - 1);
    return sizes;
}

fn envInt(name: [:0]const u8, fallback: u32) Error!u32 {
    const value = std.c.getenv(name) orelse return fallback;
    return std.fmt.parseInt(u32, std.mem.span(value), 10) catch error.BadInfo;
}

fn postRecv(ctx: *vabi.Context, qp: *vabi.Qp) Error!void {
    var wr: vabi.RecvWr = .{};
    var bad: ?*vabi.RecvWr = null;
    if (ctx.ops.post_recv(qp, &wr, &bad) != 0) return error.PostFailed;
}

fn postWrite(ctx: *vabi.Context, qp: *vabi.Qp, local: []const u8, lkey: u32, remote: u64, rkey: u32, q: u64, inline_max: u32) Error!void {
    var sge: vabi.Sge = .{ .addr = @intFromPtr(local.ptr), .length = @intCast(local.len), .lkey = lkey };
    var wr: vabi.SendWr = .{ .wr_id = q, .sg_list = @ptrCast(&sge), .num_sge = @intFromBool(local.len > 0), .opcode = vabi.wr_rdma_write_imm, .send_flags = vabi.send_signaled, .imm_data = seqs.immediate(q), .remote_addr = remote, .rkey = rkey };
    if (local.len > 0 and local.len <= inline_max) wr.send_flags |= send_inline;
    var bad: ?*vabi.SendWr = null;
    if (ctx.ops.post_send(qp, &wr, &bad) != 0) return error.PostFailed;
}

test "every declaration compiles (the GPU and verbs paths run only on the nodes)" {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(Ring);
    std.testing.refAllDecls(Kernels);
}

test "the info a peer reads is a plain extern struct (it crosses the link as bytes)" {
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(Info));
    try std.testing.expectEqual(@as(usize, 120), @offsetOf(Info, "recv"));
}

test "chunk plans cover every eligible row and preserve even vector starts" {
    for (2..5) |count| {
        for (1..129) |rows| {
            for ([_]u32{ 4, 8 }) |floats_per_vector| {
                const vectors: u32 = @intCast(rows * 2560 / floats_per_vector);
                if (vectors * 16 < chunk_min_bytes) continue;
                const sizes = chunkPlan(@intCast(count), vectors);
                var total: u32 = 0;
                for (sizes[0..count]) |size| {
                    try std.testing.expect(total % 2 == 0);
                    try std.testing.expect(size > 0);
                    total += size;
                }
                try std.testing.expectEqual(vectors, total);
            }
        }
    }
    const odd = chunkPlan(3, chunk_min_bytes / 16 + 1);
    try std.testing.expectEqualSlices(u32, &.{ 6828, 6828, 6825 }, odd[0..3]);
}

test "a failed neighbor stage releases both local stages' device waits" {
    var first: Ring = undefined;
    var second: Ring = undefined;
    var first_meta: [32]u64 align(std.heap.page_size_min) = @splat(0);
    var second_meta: [32]u64 align(std.heap.page_size_min) = @splat(0);
    for ([_]*Ring{ &first, &second }, [_][]u64{ &first_meta, &second_meta }) |r, meta| {
        r.s.slots = 4;
        r.world = 2;
        r.meta.mem = @alignCast(std.mem.sliceAsBytes(meta));
        r.failed = .init(false);
        r.why = @splat(0);
    }
    first.failure_peer = &second;
    second.failure_peer = &first;
    first.abort("peer failed");
    try std.testing.expectEqualStrings("peer failed", first.failure().?);
    try std.testing.expectEqualStrings("peer failed", second.failure().?);
    try std.testing.expectEqual(@as(u64, 1), first.abortWord().*);
    try std.testing.expectEqual(@as(u64, 1), second.abortWord().*);
}
