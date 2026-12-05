//! Amazon Ergo 1.1T lanes.Backend + TP=2 NCCL broadcast lockstep coordinator/follower.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const fwd = @import("forward.zig");
const kern = @import("kernels.zig");

const be = lanes.backend;
const Stream = lanes.Stream;

pub const prompt_rows = fwd.prompt_rows;
pub const round_rows = fwd.round_rows;
pub const max_window = fwd.max_window;
const tok_ring: usize = 1024;

/// Control header broadcast from rank 0 -> rank 1 before every forward pass.
const StepHdr = extern struct {
    op: u32, // 0 = shutdown, 1 = forward
    prompt: u32,
    n_chains: u32,
    n_tokens: u32,
    n_pick: u32,
    _pad: u32 = 0,
};

const WireChain = extern struct {
    slot: u32,
    p0: u32,
    len: u32,
};

const Lane = struct {
    slot: usize,
    len: u64 = 0,
    base: u64 = 0,
    rows: std.ArrayList(u32) = .empty,
    last: u64, // fp32 [V]
    rule: u64,
    sampled: bool = false,
    fill: ?usize = null,
};

pub const Ergo = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    m: *fwd.Model,
    k: *const kern.Kernels,
    s: cuda.Stream,
    lanes: std.AutoHashMapUnmanaged(*const Stream, Lane) = .empty,
    free: []bool,
    logits: cuda.DeviceBuffer, // fp32 [round_rows, V]
    logits16: cuda.DeviceBuffer, // bf16 [round_rows, V]
    tok: cuda.DeviceBuffer, // u32 [tok_ring + round_rows]
    meta: cuda.DeviceBuffer, // i32 [round_rows * 4]
    slot_bufs: []cuda.DeviceBuffer, // 2 per slot: last logits [V] f32 + rule
    next: u64 = 0,
    /// Device buffer for rank 0 -> rank 1 ncclBroadcast step sync (64 KiB).
    sync_dev: cuda.DeviceBuffer,
    sync_host: []u8,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, m: *fwd.Model, k: *const kern.Kernels, s: cuda.Stream) !Ergo {
        const v = m.c.vocab;
        const free = try gpa.alloc(bool, m.slots);
        errdefer gpa.free(free);
        @memset(free, true);
        var logits = try cuda.DeviceBuffer.alloc(d, round_rows * v * 4);
        errdefer logits.free();
        var logits16 = try cuda.DeviceBuffer.alloc(d, round_rows * v * 2);
        errdefer logits16.free();
        var tok = try cuda.DeviceBuffer.alloc(d, (tok_ring + round_rows) * 4);
        errdefer tok.free();
        var meta = try cuda.DeviceBuffer.alloc(d, round_rows * 16);
        errdefer meta.free();
        const bufs = try gpa.alloc(cuda.DeviceBuffer, 2 * m.slots);
        errdefer gpa.free(bufs);
        var made: usize = 0;
        errdefer for (bufs[0..made]) |*b| b.free();
        for (bufs, 0..) |*b, i| {
            b.* = try cuda.DeviceBuffer.alloc(d, if (i % 2 == 0) v * 4 else @sizeOf(cuda.sample.Rule));
            made += 1;
        }
        const sync_bytes: usize = 65536;
        var sync_dev = try cuda.DeviceBuffer.alloc(d, sync_bytes);
        errdefer sync_dev.free();
        const sync_host = try gpa.alloc(u8, sync_bytes);
        @memset(sync_host, 0);
        return .{
            .gpa = gpa,
            .d = d,
            .m = m,
            .k = k,
            .s = s,
            .free = free,
            .logits = logits,
            .logits16 = logits16,
            .tok = tok,
            .meta = meta,
            .slot_bufs = bufs,
            .sync_dev = sync_dev,
            .sync_host = sync_host,
        };
    }

    pub fn deinit(x: *Ergo) void {
        if (x.m.world > 1 and x.m.rank == 0) {
            x.broadcastShutdown();
        }
        var it = x.lanes.valueIterator();
        while (it.next()) |l| l.rows.deinit(x.gpa);
        x.lanes.deinit(x.gpa);
        for (x.slot_bufs) |*b| b.free();
        x.gpa.free(x.slot_bufs);
        x.gpa.free(x.free);
        x.gpa.free(x.sync_host);
        x.sync_dev.free();
        x.logits.free();
        x.logits16.free();
        x.tok.free();
        x.meta.free();
    }

    pub fn backend(x: *Ergo) be.Backend {
        return .{ .ptr = x, .vtable = &vtable };
    }

    const vtable: be.Backend.VTable = .{
        .prefill = prefill,
        .prefill_step = prefillStep,
        .cancel_prefill = cancelPrefill,
        .first = first,
        .queue = queue,
        .read = read,
        .verify = verify,
        .keep = keep,
        .draft = draft,
        .release = release,
        .reports_fill = true,
    };

    pub fn facts(x: *const Ergo) lanes.Model {
        return .{
            .root_copies = false,
            .context_copies = false,
            .copy_match = 8,
            .exact_width = max_window,
            .gpu_tokens = false,
            .mtp = false,
            .speculate = false,
            .hidden_rows = true,
            .batch_rows = round_rows,
            .max_streams = @intCast(@min(x.m.slots, round_rows)),
        };
    }

    fn self(ptr: *anyopaque) *Ergo {
        return @ptrCast(@alignCast(ptr));
    }

    fn ops(x: *const Ergo) kern.Ops {
        return .{ .k = x.k, .s = x.s };
    }

    fn upload(x: *Ergo, dst: u64, bytes: []const u8) !void {
        try x.d.check(x.d.api.cuMemcpyHtoDAsync_v2(dst, bytes.ptr, bytes.len, x.s.handle), "cuMemcpyHtoDAsync");
    }

    fn broadcastShutdown(x: *Ergo) void {
        const lib = x.m.nccl_lib orelse return;
        const hdr: StepHdr = .{ .op = 0, .prompt = 0, .n_chains = 0, .n_tokens = 0, .n_pick = 0 };
        @memcpy(x.sync_host[0..@sizeOf(StepHdr)], std.mem.asBytes(&hdr));
        x.sync_dev.upload(0, x.sync_host[0..@sizeOf(StepHdr)]) catch return;
        _ = lib.api.ncclBroadcast(x.sync_dev.ptr, x.sync_dev.ptr, @sizeOf(StepHdr), .u8, 0, x.m.nccl_comm, x.s.handle);
        x.s.synchronize() catch {};
    }

    /// Rank 0 broadcasts the step payload to follower rank(s), then runs forward locally.
    fn runCoordinatedForward(x: *Ergo, chains: []const fwd.Chain, prompt: bool, pick_opt: ?[]const usize, logits_out: u64) !void {
        if (x.m.world > 1) {
            const lib = x.m.nccl_lib orelse return error.MissingNccl;
            var n_tok: usize = 0;
            for (chains) |ch| n_tok += ch.tokens.len;
            const n_pick: usize = if (pick_opt) |pk| pk.len else 0;
            const hdr: StepHdr = .{
                .op = 1,
                .prompt = @intFromBool(prompt),
                .n_chains = @intCast(chains.len),
                .n_tokens = @intCast(n_tok),
                .n_pick = @intCast(n_pick),
            };
            var off: usize = 0;
            @memcpy(x.sync_host[off..][0..@sizeOf(StepHdr)], std.mem.asBytes(&hdr));
            off += @sizeOf(StepHdr);
            for (chains) |ch| {
                const wc: WireChain = .{ .slot = @intCast(ch.slot), .p0 = @intCast(ch.p0), .len = @intCast(ch.tokens.len) };
                @memcpy(x.sync_host[off..][0..@sizeOf(WireChain)], std.mem.asBytes(&wc));
                off += @sizeOf(WireChain);
            }
            for (chains) |ch| {
                const tb = std.mem.sliceAsBytes(ch.tokens);
                @memcpy(x.sync_host[off..][0..tb.len], tb);
                off += tb.len;
            }
            if (pick_opt) |pk| {
                for (pk) |r| {
                    const rv: u32 = @intCast(r);
                    @memcpy(x.sync_host[off..][0..4], std.mem.asBytes(&rv));
                    off += 4;
                }
            }
            try x.upload(x.sync_dev.ptr, x.sync_host[0..off]);
            try lib.check(lib.api.ncclBroadcast(x.sync_dev.ptr, x.sync_dev.ptr, @sizeOf(StepHdr), .u8, 0, x.m.nccl_comm, x.s.handle), "ergo bcast hdr");
            if (off > @sizeOf(StepHdr)) {
                try lib.check(lib.api.ncclBroadcast(x.sync_dev.ptr + @sizeOf(StepHdr), x.sync_dev.ptr + @sizeOf(StepHdr), off - @sizeOf(StepHdr), .u8, 0, x.m.nccl_comm, x.s.handle), "ergo bcast body");
            }
        }
        try x.m.forward(x.ops(), chains, prompt, pick_opt, logits_out);
    }

    /// Rank 1 follower loop: receives step broadcasts from rank 0 and executes forward in lockstep.
    pub fn follow(x: *Ergo) !void {
        const lib = x.m.nccl_lib orelse return error.MissingNccl;
        std.log.info("ergo[rank={d}/{d}]: follower loop ready", .{ x.m.rank, x.m.world });
        var chains_buf: [round_rows]fwd.Chain = undefined;
        var tok_buf: [prompt_rows]u32 = undefined;
        var pick_buf: [round_rows]usize = undefined;

        while (true) {
            try lib.check(lib.api.ncclBroadcast(x.sync_dev.ptr, x.sync_dev.ptr, @sizeOf(StepHdr), .u8, 0, x.m.nccl_comm, x.s.handle), "ergo follow hdr");
            try x.s.synchronize();
            try x.sync_dev.download(0, x.sync_host[0..@sizeOf(StepHdr)]);
            const hdr: StepHdr = std.mem.bytesToValue(StepHdr, x.sync_host[0..@sizeOf(StepHdr)]);
            if (hdr.op == 0) break;
            if (hdr.op != 1) return error.BadFollowerOp;

            const body_len = @as(usize, hdr.n_chains) * @sizeOf(WireChain) + @as(usize, hdr.n_tokens) * 4 + @as(usize, hdr.n_pick) * 4;
            if (body_len > 0) {
                try lib.check(lib.api.ncclBroadcast(x.sync_dev.ptr + @sizeOf(StepHdr), x.sync_dev.ptr + @sizeOf(StepHdr), body_len, .u8, 0, x.m.nccl_comm, x.s.handle), "ergo follow body");
                try x.s.synchronize();
                try x.sync_dev.download(@sizeOf(StepHdr), x.sync_host[@sizeOf(StepHdr)..][0..body_len]);
            }

            var off: usize = @sizeOf(StepHdr);
            var wc_buf: [round_rows]WireChain = undefined;
            for (0..hdr.n_chains) |i| {
                wc_buf[i] = std.mem.bytesToValue(WireChain, x.sync_host[off..][0..@sizeOf(WireChain)]);
                off += @sizeOf(WireChain);
            }
            const tok_bytes = @as(usize, hdr.n_tokens) * 4;
            @memcpy(std.mem.sliceAsBytes(tok_buf[0..hdr.n_tokens]), x.sync_host[off..][0..tok_bytes]);
            off += tok_bytes;

            var t_at: usize = 0;
            for (0..hdr.n_chains) |i| {
                const len = wc_buf[i].len;
                chains_buf[i] = .{ .slot = wc_buf[i].slot, .p0 = wc_buf[i].p0, .tokens = tok_buf[t_at..][0..len] };
                t_at += len;
            }
            var pick_opt: ?[]const usize = null;
            if (hdr.n_pick > 0) {
                for (0..hdr.n_pick) |i| {
                    pick_buf[i] = std.mem.readInt(u32, x.sync_host[off..][0..4], .little);
                    off += 4;
                }
                pick_opt = pick_buf[0..hdr.n_pick];
            }

            try x.m.forward(x.ops(), chains_buf[0..hdr.n_chains], hdr.prompt != 0, pick_opt, x.logits.ptr);
        }
    }

    fn drawRows(x: *Ergo, l: *const Lane, logits: u64, row0: usize, rows: usize, position0: u64, at: usize, meta_at: usize) !void {
        const v = x.m.c.vocab;
        const o = x.ops();
        const src = logits + row0 * v * 4;
        if (!l.sampled) return o.argmax(src, rows, v, x.tok.ptr + at * 4);
        try o.toBf16(src, x.logits16.ptr, rows * v);
        const meta = [4]i32{ @intCast(position0 - 1), 0, 0, 0 };
        const mp = x.meta.ptr + meta_at * 16;
        try x.upload(mp, std.mem.asBytes(&meta));
        try x.k.draws.draw(x.s, x.logits16.ptr, v, l.rule, mp, 0, x.tok.ptr + at * 4, rows, null, null);
    }

    fn freeSlot(x: *const Ergo) ?usize {
        return std.mem.indexOfScalar(bool, x.free[0..x.m.slots], true);
    }

    fn opening(x: *Ergo, s: *Stream) !*Lane {
        const p = s.prompt();
        if (p.len == 0) return error.EmptyPrompt;
        if (p.len + s.max_new + max_window > x.m.context) return error.PastContext;
        const got = try x.lanes.getOrPut(x.gpa, s);
        if (!got.found_existing) {
            const slot = x.freeSlot() orelse {
                x.lanes.removeByPtr(got.key_ptr);
                return error.NoFreeSlot;
            };
            x.free[slot] = false;
            got.value_ptr.* = .{
                .slot = slot,
                .last = x.slot_bufs[2 * slot].ptr,
                .rule = x.slot_bufs[2 * slot + 1].ptr,
            };
        }
        const l = got.value_ptr;
        l.sampled = false;
        if (cuda.sample.ruleFor(s.sampling)) |r| {
            try x.upload(l.rule, std.mem.asBytes(&r));
            l.sampled = true;
        }
        s.cached = 0;
        l.fill = 0;
        s.fill_at.store(0, .monotonic);
        return l;
    }

    fn chunk(x: *Ergo, s: *Stream, l: *Lane) !bool {
        const p = s.prompt();
        const at = l.fill.?;
        if (s.isCancelled()) return error.Cancelled;
        const end = @min(p.len, at + prompt_rows);
        try x.runCoordinatedForward(&.{.{ .slot = l.slot, .p0 = at, .tokens = p[at..end] }}, true, null, l.last);
        s.fill_at.store(@intCast(end), .monotonic);
        const done = end == p.len;
        l.fill = if (done) null else end;
        if (done) l.len = p.len;
        return done;
    }

    fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        const x = self(ptr);
        const l = try x.opening(s);
        errdefer x.dropLane(s);
        while (!try x.chunk(s, l)) {}
    }

    fn prefillStep(ptr: *anyopaque, s: *Stream, _: u32) anyerror!bool {
        const x = self(ptr);
        const going = if (x.lanes.getPtr(s)) |l| l.fill != null else false;
        const l = if (going) x.lanes.getPtr(s).? else try x.opening(s);
        errdefer x.dropLane(s);
        return x.chunk(s, l);
    }

    fn cancelPrefill(_: *anyopaque, _: *Stream) !void {}

    fn nextHandle(x: *Ergo) usize {
        const h = x.next;
        x.next += 1;
        return @intCast(h % tok_ring);
    }

    fn first(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        if (position != l.len or l.fill != null) return error.PositionMismatch;
        const h = x.next;
        try x.drawRows(l, l.last, 0, 1, position, x.nextHandle(), 0);
        return h;
    }

    fn value(x: *Ergo, feed: be.Feed) !u32 {
        return switch (feed) {
            .value => |v| v,
            .handle => |h| read(x, h),
        };
    }

    fn queue(ptr: *anyopaque, s: *Stream, feed: be.Feed, position: u64) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        const t = try x.value(feed);
        if (position != l.len + 1) return error.PositionMismatch;
        try x.runCoordinatedForward(&.{.{ .slot = l.slot, .p0 = l.len, .tokens = &.{t} }}, false, null, x.logits.ptr);
        l.len += 1;
        const h = x.next;
        try x.drawRows(l, x.logits.ptr, 0, 1, position, x.nextHandle(), 0);
        return h;
    }

    fn read(ptr: *anyopaque, h: u64) anyerror!u32 {
        const x = self(ptr);
        if (h >= x.next or x.next - h > tok_ring) return error.NoSuchToken;
        var out: [1]u32 = undefined;
        try x.s.synchronize();
        try x.tok.download(@intCast((h % tok_ring) * 4), std.mem.sliceAsBytes(&out));
        return out[0];
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const x = self(ptr);
        const chains = try x.gpa.alloc(fwd.Chain, windows.len);
        defer x.gpa.free(chains);
        var total: usize = 0;
        for (windows, chains) |w, *c| {
            if (w.held != 0) return error.NoHeldDrafts;
            if (w.parents != null) return error.ChainsOnly;
            if (w.masks.len != 0) return error.StructuresUnsupported;
            const l = x.lanes.getPtr(w.stream) orelse return error.UnknownStream;
            if (w.rows() > max_window) return error.WindowTooWide;
            l.base = l.len;
            l.rows.clearRetainingCapacity();
            try l.rows.append(x.gpa, w.pending);
            try l.rows.appendSlice(x.gpa, w.tokens);
            for (w.positions, 0..) |pos, r| if (pos != l.base + r + 1) return error.PositionMismatch;
            c.* = .{ .slot = l.slot, .p0 = l.base, .tokens = l.rows.items };
            total += l.rows.items.len;
        }
        if (total > round_rows) return error.RoundTooWide;
        const rows = try x.gpa.alloc(usize, total);
        defer x.gpa.free(rows);
        for (rows, 0..) |*r, i| r.* = i;
        try x.runCoordinatedForward(chains, false, rows, x.logits.ptr);

        var at: usize = 0;
        for (windows, 0..) |w, i| {
            const l = x.lanes.getPtr(w.stream).?;
            try x.drawRows(l, x.logits.ptr, at, l.rows.items.len, w.positions[0], tok_ring + at, i);
            at += l.rows.items.len;
        }
        const got = try x.gpa.alloc(u32, total);
        defer x.gpa.free(got);
        try x.s.synchronize();
        try x.tok.download(tok_ring * 4, std.mem.sliceAsBytes(got));
        at = 0;
        for (windows, out) |w, o| {
            const l = x.lanes.getPtr(w.stream).?;
            const n = l.rows.items.len;
            @memcpy(o.sampled[0..n], got[at..][0..n]);
            @memcpy(o.drafts[0 .. n - 1], l.rows.items[1..]);
            l.len = l.base + n;
            at += n;
        }
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const x = self(ptr);
        for (windows, paths) |w, path| {
            const l = x.lanes.getPtr(w.stream) orelse return error.UnknownStream;
            if (path.len == 0 or path.len > l.rows.items.len) return error.EmptyPath;
            for (path, 0..) |r, i| if (r != i) return error.ChainsOnly;
            l.len = l.base + path.len;
        }
    }

    fn draft(_: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        for (requests) |r| if (r.depth != 0 or r.lanes != null) return error.NoDraftHead;
    }

    fn dropLane(x: *Ergo, s: *const Stream) void {
        if (x.lanes.fetchRemove(s)) |entry| {
            var l = entry.value;
            x.free[l.slot] = true;
            l.rows.deinit(x.gpa);
        }
    }

    fn release(ptr: *anyopaque, s: *Stream) void {
        self(ptr).dropLane(s);
    }
};
