//! The shared lane core schedules native forwards; this adapter owns only stable stream slots and draw handles.
const std = @import("std");
const cfg = @import("config.zig");
pub fn Adapter(comptime E: type, comptime D: type, comptime L: type) type {
    const be = L.backend;
    const B = E.Storage;
    return struct {
        const Self = @This();
        pub const Stream = L.Stream;
        pub const Snap = @import("snapshot.zig").Snapshot(B);
        pub const Lane = struct { stream: ?*L.Stream = null, slot: ?*E.Slot = null, filled: usize = 0, handle: u64 = 0, value: ?u32 = null };
        a: std.mem.Allocator,
        e: *E,
        d: *D,
        lanes: []Lane,
        next_handle: u64 = 1,
        mtp_drafts: u32 = 0,
        key: [32]u8,
        pub fn init(a: std.mem.Allocator, e: *E, d: *D) !Self {
            const lanes = try a.alloc(Lane, e.o.streams);
            @memset(lanes, .{});
            var h: std.crypto.hash.sha2.Sha256 = .init(.{});
            h.update("qwen4-bf16-hf-v1\x00");
            h.update(e.config_text);
            return .{ .a = a, .e = e, .d = d, .lanes = lanes, .key = h.finalResult() };
        }
        pub fn deinitDrained(l: *Self) void {
            l.a.free(l.lanes);
            l.* = undefined;
        }
        const gb300_window_costs = [_]L.config.Cost{
            .{ .width = 1, .ms = 5.2 },
            .{ .width = 2, .ms = 5.25 },
            .{ .width = 3, .ms = 5.3 },
            .{ .width = 4, .ms = 5.38 },
            .{ .width = 5, .ms = 5.48 },
            .{ .width = 6, .ms = 5.60 },
            .{ .width = 7, .ms = 5.75 },
        };
        fn activeCount(l: *const Self) usize {
            var n: usize = 0;
            for (l.lanes) |lane| if (lane.stream != null) {
                n += 1;
            };
            return n;
        }
        pub fn facts(l: *const Self) L.Model {
            const mtp_on = l.mtp_drafts > 0 and @hasDecl(E, "hasMtp") and l.e.hasMtp();
            return .{
                .exact_width = @intCast(l.e.o.window),
                .hidden_rows = true,
                .batch_rows = @intCast(l.e.plan.rows),
                .max_streams = @intCast(l.lanes.len),
                .streams_exact = true,
                .copy_drafts = true,
                .plain_share = true,
                .mtp = mtp_on,
                .speculate = mtp_on,
                .speculate_early = false,
                .drafts = if (mtp_on) l.mtp_drafts else 1,
                .window_costs = if (mtp_on) &gb300_window_costs else &.{},
                .mtp_step_ms = if (mtp_on) 0.25 else 0.0,
                .plain_streams = if (mtp_on) blk: {
                    if (std.c.getenv("TF_QWEN4_PLAIN_STREAMS")) |v| {
                        break :blk std.fmt.parseInt(u32, std.mem.span(v), 10) catch 2;
                    }
                    break :blk 2;
                } else 0,
            };
        }
        pub fn backend(l: *Self) be.Backend {
            return .{ .ptr = l, .vtable = &.{ .prefill = prefill, .prefill_step = step, .cancel_prefill = cancelPrefill, .first = first, .first_masked = firstMasked, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .held = heldFn, .release = release, .reports_fill = true } };
        }
        fn self(p: *anyopaque) *Self {
            return @ptrCast(@alignCast(p));
        }
        pub fn find(l: *Self, s: *L.Stream) !*Lane {
            for (l.lanes) |*lane| if (lane.stream == s) return lane;
            return error.Qwen4ForeignStream;
        }
        pub fn last(l: *Self, lane: *Lane) E.Tensor {
            return .{ .buffer = lane.slot.?.last, .offset = 0, .rows = 1, .width = l.e.c.vocab, .kind = .bf16 };
        }
        pub fn acquire(l: *Self, s: *L.Stream) !*Lane {
            if (!l.e.healthy()) return error.Qwen4EngineFailed;
            if (s.prompt_len == 0 or s.prompt_len > l.e.o.capacity or s.max_new > l.e.o.capacity - s.prompt_len) return error.Qwen4Context;
            if (s.images.len > 0 or s.embedding != null) return error.Qwen4TextOnly;
            if (s.logprobs != null or s.prompt_logprobs != null) return error.Qwen4LogprobsUnsupported;
            for (s.prompt()) |token| if (token >= l.e.c.vocab) return error.TokenOutOfRange;
            for (l.lanes) |*lane| if (lane.stream == null) {
                const slot = try l.e.lease();
                lane.* = .{ .stream = s, .slot = slot };
                if (s.reuse.saved) |ptr| {
                    const snap: *Snap = @ptrCast(@alignCast(ptr));
                    l.restore(lane, snap) catch |err| {
                        if (!l.e.healthy()) return err;
                        s.reuse_failed = true;
                        s.reuse_error = err;
                        try slot.state.reset();
                        slot.has_logits = false;
                    };
                }
                lane.filled = slot.state.pos;
                s.cached = @intCast(lane.filled);
                s.fill_at.store(@intCast(lane.filled), .release);
                return lane;
            };
            return error.Qwen4NoStreamSlot;
        }
        pub fn restore(l: *Self, lane: *Lane, snap: *Snap) !void {
            const mtp_on = l.mtp_drafts > 0 and @hasDecl(E, "hasMtp") and l.e.hasMtp();
            const want_mtp = mtp_on and l.activeCount() <= 1;
            if (want_mtp and !snap.hasMtp()) return error.Qwen4SnapshotPrefix;
            const slot = lane.slot.?;
            slot.mtp_ready = false;
            slot.mtp_len = 0;
            slot.mtp_drafted = 0;
            const s = lane.stream.?;
            try snap.admitRestore(&slot.state, l.key);
            if (!snap.last_valid or snap.at != s.reuse.at or snap.at > s.prompt_len or !std.mem.eql(u32, snap.tokens, s.prompt()[0..snap.at])) return error.Qwen4SnapshotPrefix;
            try l.e.gpu.begin();
            errdefer {
                l.e.fail();
                slot.state.poison();
                l.e.gpu.discard();
            }
            try snap.restoreWithLogits(&slot.state, l.key, l.last(lane));
            if (want_mtp) {
                try snap.restoreMtp(slot.mtp_kv.?, l.e.mtp_layout.?);
                slot.mtp_len = snap.at -| 1;
                slot.mtp_ready = (snap.at == s.prompt_len);
            }
            try l.e.gpu.submit();
            slot.has_logits = true;
        }
        fn prefill(p: *anyopaque, s: *L.Stream) !void {
            while (!try step(p, s, 0)) {}
        }
        /// One prompt-pass chunk of the engine's own window. `_: u32` keeps that window's grid.
        fn step(p: *anyopaque, s: *L.Stream, _: u32) !bool {
            const l = self(p);
            const lane = l.find(s) catch try l.acquire(s);
            if (s.isCancelled()) {
                s.keepInterruptedPrefill(@intCast(lane.filled));
                return error.Cancelled;
            }
            if (lane.filled == s.prompt_len) return true;
            const prefill_limit: usize = if (std.c.getenv("TF_QWEN4_PREFILL_CHUNK")) |v|
                @max(@as(usize, 16), @min(@as(usize, 1024), std.fmt.parseInt(usize, std.mem.span(v), 10) catch 1024))
            else
                1024;
            const prefill_chunk = @min(prefill_limit, l.e.plan.rows);
            var end = @min(s.prompt_len, lane.filled + prefill_chunk);
            for (s.chunks) |cut| if (cut > lane.filled) {
                end = @min(end, cut);
                break;
            };
            for (s.reuse.marks) |cut| if (cut > lane.filled) {
                end = @min(end, cut);
                break;
            };
            var problem: cfg.Problem = .{};
            try l.e.forward(&.{.{ .state = &lane.slot.?.state, .tokens = s.prompt()[lane.filled..end] }}, E.NoDraw{}, &problem);
            try l.e.keep(lane.slot.?, end - lane.filled);
            if (comptime @hasDecl(E, "mtpPrefillChunk")) {
                if (l.mtp_drafts > 0 and l.e.hasMtp()) {
                    if (l.activeCount() <= 1) {
                        try l.e.mtpPrefillChunk(lane.slot.?, s.prompt(), lane.filled, end, &problem);
                    } else {
                        lane.slot.?.mtp_ready = false;
                    }
                }
            }
            l.e.backend.drain() catch |err| {
                l.e.fail();
                return err;
            };
            if (comptime E.Gpu.kind == .metal) L.prefill_widths.completed(l.a, s, end - lane.filled);
            lane.filled = end;
            s.fill_at.store(@intCast(end), .release);
            for (s.reuse.marks) |cut| if (cut == end) {
                if (s.reuse.hook) |hook| hook.at(hook.ptr, s, @intCast(end));
                break;
            };
            return end == s.prompt_len;
        }
        fn cancelPrefill(p: *anyopaque, s: *L.Stream) !void {
            const l = self(p);
            const lane = try l.find(s);
            s.keepInterruptedPrefill(@intCast(lane.filled));
        }
        fn allocateHandle(l: *Self, lane: *Lane) !u64 {
            if (l.next_handle == std.math.maxInt(u64)) return error.Qwen4DrawHandleExhausted;
            lane.handle = l.next_handle;
            l.next_handle += 1;
            lane.value = null;
            return lane.handle;
        }
        fn outputOffset(l: *Self, lane: *Lane) usize {
            return (l.d.rows + (@intFromPtr(lane) - @intFromPtr(l.lanes.ptr)) / @sizeOf(Lane)) * 4;
        }
        fn first(p: *anyopaque, s: *L.Stream, pos: u64) !u64 {
            return firstMasked(p, s, pos, &.{});
        }
        fn firstMasked(p: *anyopaque, s: *L.Stream, pos: u64, bits: []const u32) !u64 {
            const l = self(p);
            const lane = try l.find(s);
            const slot = lane.slot.?;
            if (!l.e.healthy()) return error.Qwen4EngineFailed;
            if (!slot.has_logits or slot.state.pos != s.prompt_len or pos != s.prompt_len) return error.Qwen4FirstPosition;
            try @import("draw_inputs.zig").check(l.e.c.vocab, &.{pos}, s.sampling, bits);
            const handle = try l.allocateHandle(lane);
            try l.e.gpu.begin();
            errdefer {
                l.e.fail();
                l.e.gpu.discard();
            }
            try l.e.scratch.rewind(0);
            const x = try l.e.scratch.take(1, l.e.c.vocab, .bf16);
            try l.e.backend.copy(x.buffer, x.offset, slot.last, 0, try x.bytes());
            try l.d.draw(x, l.outputOffset(lane), &.{pos}, s.sampling, bits);
            try l.e.gpu.submit();
            return handle;
        }
        fn queue(p: *anyopaque, s: *L.Stream, feed: be.Feed, pos: u64) !u64 {
            const l = self(p);
            const lane = try l.find(s);
            const value = switch (feed) {
                .value => |v| v,
                .handle => |h| try read(p, h),
            };
            const tokens = [_]u32{value};
            var problem: cfg.Problem = .{};
            if (pos != lane.slot.?.state.pos + 1) return error.Qwen4DrawPosition;
            const handle = try l.allocateHandle(lane);
            const Draw = struct {
                l: *Self,
                lane: *Lane,
                position: u64,
                pub fn encode(c: @This(), _: *E.Gpu, x: E.Tensor, _: []const E.Segment) !void {
                    try c.l.d.draw(x, c.l.outputOffset(c.lane), &.{c.position}, c.lane.stream.?.sampling, &.{});
                }
            };
            try l.e.forward(&.{.{ .state = &lane.slot.?.state, .tokens = &tokens }}, Draw{ .l = l, .lane = lane, .position = pos }, &problem);
            try l.e.keep(lane.slot.?, 1);
            return handle;
        }
        fn read(p: *anyopaque, h: u64) !u32 {
            const l = self(p);
            if (!l.e.healthy()) return error.Qwen4EngineFailed;
            for (l.lanes) |*lane| if (lane.stream != null and lane.handle == h and h != 0) {
                if (lane.value) |v| return v;
                var out: [1]u32 = undefined;
                l.d.read(l.outputOffset(lane), &out) catch |err| {
                    l.e.fail();
                    return err;
                };
                lane.value = out[0];
                return out[0];
            };
            return error.Qwen4StaleDrawHandle;
        }
        fn verify(p: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
            const l = self(p);
            if (windows.len == 0 or windows.len != out.len or windows.len > l.lanes.len) return error.Qwen4VerifyShape;
            var segments: [128]E.Segment = undefined;
            var tokens: [128]u32 = undefined;
            var count: usize = 0;
            for (windows, out, 0..) |w, result, i| {
                const lane = try l.find(w.stream);
                const n = w.rows();
                for (windows[0..i]) |prior| if (prior.stream == w.stream) return error.Qwen4DuplicateStream;
                const state = &lane.slot.?.state;
                if (state.phase != .ready and state.phase != .verified) return error.Qwen4StatePhase;
                if (n > state.layout.capacity - state.pos) return error.Qwen4StateCapacity;
                if (w.pending >= l.e.c.vocab) return error.TokenOutOfRange;
                for (w.tokens) |token| if (token >= l.e.c.vocab) return error.TokenOutOfRange;
                const mtp_on = l.mtp_drafts > 0 and @hasDecl(E, "hasMtp") and l.e.hasMtp();
                if (w.early) return error.Qwen4NoDraftHead;
                if (w.held != 0) {
                    if (!mtp_on or w.tokens.len != 0 or w.held > lane.slot.?.held_count) return error.Qwen4NoDraftHead;
                }
                const draft_len: usize = if (w.held > 0) @intCast(w.held) else w.tokens.len;
                if (n > l.e.o.window or n > tokens.len - count or w.positions.len != n or result.sampled.len != n or result.drafts.len != draft_len or result.rows.len != 0) return error.Qwen4VerifyShape;
                if (w.parents) |parents| {
                    if (parents.len != n) return error.Qwen4VerifyShape;
                    for (parents, 0..) |parent, r| if (parent != @as(i32, @intCast(r)) - 1) return error.Qwen4TreeUnsupported;
                }
                for (w.positions, 0..) |pos, r| if (pos != lane.slot.?.state.pos + r + 1) return error.Qwen4DrawPosition;
                try @import("draw_inputs.zig").check(l.e.c.vocab, w.positions, w.stream.sampling, w.masks);
                tokens[count] = w.pending;
                if (w.held > 0) {
                    @memcpy(tokens[count + 1 ..][0..draft_len], lane.slot.?.held_drafts[0..draft_len]);
                } else {
                    @memcpy(tokens[count + 1 ..][0..w.tokens.len], w.tokens);
                }
                segments[i] = .{ .state = &lane.slot.?.state, .tokens = tokens[count..][0..n] };
                count += n;
            }
            const Draw = struct {
                l: *Self,
                windows: []const be.Window,
                pub fn encode(c: @This(), _: *E.Gpu, x: E.Tensor, _: []const E.Segment) !void {
                    var i: usize = 0;
                    var off: usize = 0;
                    while (i < c.windows.len) {
                        const w = c.windows[i];
                        if (w.masks.len == 0 and w.stream.sampling == null) {
                            var run_rows: usize = 0;
                            var pos_buf: [128]u64 = undefined;
                            var j = i;
                            while (j < c.windows.len and c.windows[j].masks.len == 0 and c.windows[j].stream.sampling == null) : (j += 1) {
                                const wr = c.windows[j].rows();
                                if (run_rows + wr > pos_buf.len) break;
                                @memcpy(pos_buf[run_rows..][0..wr], c.windows[j].positions);
                                run_rows += wr;
                            }
                            try c.l.d.draw(try x.subRows(off, run_rows), off * 4, pos_buf[0..run_rows], null, &.{});
                            off += run_rows;
                            i = j;
                        } else {
                            try c.l.d.draw(try x.subRows(off, w.rows()), off * 4, w.positions, w.stream.sampling, w.masks);
                            off += w.rows();
                            i += 1;
                        }
                    }
                }
            };
            // A lone fully accepted window needs no keep callback; settle it before reusing its saved row frames.
            for (segments[0..windows.len]) |seg| if (seg.state.phase == .verified) try l.e.keep((try l.e.slotOf(seg.state)), seg.state.rows);
            var problem: cfg.Problem = .{};
            try l.e.forward(segments[0..windows.len], Draw{ .l = l, .windows = windows }, &problem);
            var sampled: [128]u32 = undefined;
            l.d.read(0, sampled[0..count]) catch |err| {
                l.e.fail();
                return err;
            };
            var off: usize = 0;
            for (windows, out) |w, result| {
                const lane = try l.find(w.stream);
                @memcpy(result.sampled, sampled[off..][0..w.rows()]);
                if (w.held > 0) {
                    const h: usize = @intCast(w.held);
                    @memcpy(result.drafts, lane.slot.?.held_drafts[0..h]);
                } else {
                    @memcpy(result.drafts, w.tokens);
                }
                off += w.rows();
            }
        }
        fn keep(p: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
            const l = self(p);
            if (windows.len != paths.len) return error.Qwen4VerifyShape;
            for (windows, paths) |w, path| {
                if (path.len > w.rows()) return error.Qwen4KeepPath;
                for (path, 0..) |row, i| if (row != i) return error.Qwen4KeepPath;
                _ = try l.find(w.stream);
            }
            for (windows, paths) |w, path| try l.e.keep((try l.find(w.stream)).slot.?, path.len);
        }
        fn heldFn(p: *anyopaque, s: *L.Stream, out: []u32) !void {
            const l = self(p);
            const lane = try l.find(s);
            const slot = lane.slot.?;
            if (out.len > slot.held_count) return error.Qwen4VerifyShape;
            @memcpy(out, slot.held_drafts[0..out.len]);
        }
        fn draft(p: *anyopaque, requests: []const be.DraftRequest) !void {
            const l = self(p);
            const mtp_on = l.mtp_drafts > 0 and @hasDecl(E, "hasMtp") and l.e.hasMtp();
            for (requests) |r| {
                if (r.lanes != null or r.early) return error.Qwen4NoDraftHead;
                if (!mtp_on) {
                    if (r.depth != 0) return error.Qwen4NoDraftHead;
                    continue;
                }
                if (comptime @hasDecl(E, "mtpRunRows")) {
                    const lane = try l.find(r.stream);
                    const slot = lane.slot.?;
                    if (r.depth == 0) {
                        slot.mtp_ready = false;
                        slot.held_count = 0;
                        continue;
                    }
                    if (!slot.mtp_ready) {
                        @memset(slot.held_drafts[0..r.depth], 0);
                        slot.held_count = r.depth;
                        continue;
                    }
                    const ml = l.e.mtp_layout orelse return error.Qwen4NoDraftHead;
                    const mkv = slot.mtp_kv orelse return error.Qwen4NoDraftHead;
                    if (r.depth > slot.held_drafts.len) return error.Qwen4VerifyShape;
                    if (slot.mtp_drafted > 0) {
                        slot.mtp_len -= slot.mtp_drafted;
                        slot.mtp_drafted = 0;
                    }
                    var problem: cfg.Problem = .{};
                    var first_tok: [1]u32 = undefined;
                    const want_score = r.depth > 0;
                    const from_prompt = r.rows == null;
                    const follow_slice: []const u32 = if (from_prompt) blk: {
                        if (r.first) |feed| {
                            first_tok[0] = switch (feed) {
                                .value => |v| v,
                                .handle => |h| try read(p, h),
                            };
                            break :blk &first_tok;
                        } else if (r.follow.len > 0) {
                            break :blk r.follow[0..1];
                        } else return error.Qwen4VerifyShape;
                    } else blk: {
                        if (r.follow.len == 0) {
                            slot.held_count = 0;
                            continue;
                        }
                        break :blk r.follow;
                    };
                    if (comptime @hasDecl(E, "mtpDraftChainGpu")) {
                        if (r.stream.sampling == null and r.depth >= 1 and r.depth <= 8 and follow_slice.len <= 8) {
                            if (try l.e.mtpDraftChainGpu(slot, from_prompt, follow_slice, r.depth, slot.held_drafts[0..r.depth], &problem)) {
                                slot.held_count = r.depth;
                                slot.mtp_drafted = r.depth - 1;
                                continue;
                            }
                        }
                    }
                    const logits0 = try l.e.mtpRunRows(slot, mkv, if (from_prompt) ml.last_off else ml.hid_off, follow_slice, false, want_score, false, &problem);
                    if (r.depth == 0) {
                        slot.held_count = 0;
                        continue;
                    }
                    var tok_buf: [1]u32 = undefined;
                    try l.d.draw(logits0.?, 0, &.{r.position}, r.stream.sampling, &.{});
                    try l.e.gpu.submit();
                    try l.d.read(0, &tok_buf);
                    slot.held_drafts[0] = tok_buf[0];
                    var j: usize = 1;
                    while (j < r.depth) : (j += 1) {
                        const prev = [_]u32{slot.held_drafts[j - 1]};
                        const logits_j = (try l.e.mtpRunRows(slot, mkv, ml.out_off, &prev, false, true, true, &problem)).?;
                        try l.d.draw(logits_j, 0, &.{r.position + j}, r.stream.sampling, &.{});
                        try l.e.gpu.submit();
                        try l.d.read(0, &tok_buf);
                        slot.held_drafts[j] = tok_buf[0];
                    }
                    slot.held_count = r.depth;
                    slot.mtp_drafted = r.depth - 1;
                }
            }
        }
        fn release(p: *anyopaque, s: *L.Stream) void {
            const l = self(p);
            const lane = l.find(s) catch return;
            l.e.release(lane.slot.?) catch {
                l.e.fail();
            };
            lane.* = .{};
        }
    };
}
