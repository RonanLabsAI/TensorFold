//! One stream owns its KV prefix and recurrent frames; queue-ordered copies commit exactly the accepted row.
const std = @import("std");
const cfg = @import("config.zig");
const layout_ = @import("state_layout.zig");
pub fn State(comptime B: type) type {
    return struct {
        const Self = @This();
        pub const View = struct { buffer: B.Buffer, offset: usize, len: usize };
        const Phase = enum { empty, ready, working, verified, poisoned };
        a: std.mem.Allocator,
        backend: *B,
        c: *const cfg.Config,
        layout: layout_.Layout,
        buffer: B.Buffer,
        tokens: []u32,
        window: usize,
        bytes: usize,
        pos: usize = 0,
        base_pos: usize = 0,
        rows: usize = 0,
        current_slot: usize = 0,
        write_base: usize = 1,
        final_only: bool = false,
        phase: Phase = .empty,
        base_valid: bool = false,
        recorded: [cfg.max_layers]bool = @splat(false),
        /// Allocation alone queues no writes; reset initializes the frame after ownership has transferred.
        pub fn open(a: std.mem.Allocator, backend: *B, c: *const cfg.Config, capacity: usize, window: usize, budget: u64) !Self {
            const layout = try layout_.Layout.of(c, capacity);
            const n = try layout.deviceBytes(window);
            if (try B.allocationBytes(n) > budget) return error.Qwen4StateBudget;
            const tokens = try a.alloc(u32, capacity);
            errdefer a.free(tokens);
            return .{ .a = a, .backend = backend, .c = c, .layout = layout, .buffer = try backend.allocate(n), .tokens = tokens, .window = window, .bytes = n };
        }
        pub fn close(s: *Self) !void {
            try s.backend.drain();
            s.deinitDrained();
        }
        /// The engine may drain all its slots once; a failed drain must retain every slot instead.
        pub fn deinitDrained(s: *Self) void {
            s.backend.release(s.buffer);
            s.a.free(s.tokens);
            s.* = undefined;
        }
        /// A failed queued write poisons this stream, while retaining every resource until a successful drain.
        pub fn poison(s: *Self) void {
            s.phase = .poisoned;
        }
        pub fn reset(s: *Self) !void {
            s.poison();
            try s.backend.zero(s.buffer, 0, s.bytes);
            s.pos = 0;
            s.base_pos = 0;
            s.rows = 0;
            s.current_slot = 0;
            s.write_base = 1;
            s.final_only = false;
            s.base_valid = false;
            s.phase = .ready;
        }
        pub fn layers(s: *const Self) usize {
            return s.layout.count;
        }
        pub fn history(s: *const Self) []const u32 {
            return s.tokens[0..s.pos];
        }
        pub fn currentOffset(s: *const Self) usize {
            return s.layout.kv_bytes + s.current_slot * s.layout.state_bytes;
        }
        fn frame(s: *const Self, slot: usize, range: layout_.Range) !View {
            if (slot > s.window + 1 or range.offset > s.layout.state_bytes or range.bytes > s.layout.state_bytes - range.offset) return error.Qwen4StateRange;
            return .{ .buffer = s.buffer, .offset = s.layout.kv_bytes + slot * s.layout.state_bytes + range.offset, .len = range.bytes };
        }
        pub fn current(s: *const Self, range: layout_.Range) !View {
            return s.frame(s.current_slot, range);
        }
        pub fn base(s: *const Self, range: layout_.Range) !View {
            return s.frame(s.current_slot, range);
        }
        pub fn row(s: *const Self, index: usize, range: layout_.Range) !View {
            if ((s.phase != .working and s.phase != .verified) or index >= s.rows) return error.Qwen4StateRow;
            if (s.final_only) return s.frame(s.write_base, range);
            return s.frame(s.write_base + index, range);
        }
        /// One layer's outputs occupy the same range in each complete kept frame, separated by the frame stride.
        pub fn rowSpan(s: *const Self, range: layout_.Range) !View {
            if (s.final_only) return s.frame(s.write_base, range);
            var out = try s.row(0, range);
            out.len = try std.math.add(usize, try std.math.mul(usize, s.rows - 1, s.layout.state_bytes), range.bytes);
            if (out.offset > s.bytes or out.len > s.bytes - out.offset) return error.Qwen4StateRange;
            return out;
        }
        pub fn kv(s: *const Self, range: layout_.Range) !View {
            if (range.offset > s.layout.kv_bytes or range.bytes > s.layout.kv_bytes - range.offset) return error.Qwen4StateRange;
            return .{ .buffer = s.buffer, .offset = range.offset, .len = range.bytes };
        }
        pub fn canBegin(s: *const Self, rows: usize) !void {
            if (s.phase != .ready) return error.Qwen4StatePhase;
            if (rows == 0 or rows > @max(s.window, @as(usize, 1024)) or rows > s.layout.capacity - s.pos) return error.Qwen4StateCapacity;
        }
        pub fn begin(s: *Self, rows: usize) !void {
            try s.canBegin(rows);
            s.base_valid = false;
            s.poison();
            if (rows > s.window) {
                s.final_only = true;
                s.write_base = if (s.current_slot == 0) 1 else 0;
            } else {
                s.final_only = false;
                // Ping-pong among the window+2 frames so current_slot is never overwritten: zero state copy in begin/keep/abort.
                const total_slots = s.window + 2;
                if (rows == 1) {
                    s.write_base = if (s.current_slot == 0) 1 else 0;
                } else if (rows <= s.current_slot) {
                    s.write_base = 0;
                } else if (s.current_slot + 1 + rows <= total_slots) {
                    s.write_base = s.current_slot + 1;
                } else {
                    try s.backend.copy(s.buffer, s.layout.kv_bytes, s.buffer, s.currentOffset(), s.layout.state_bytes);
                    s.current_slot = 0;
                    s.write_base = 1;
                }
            }
            s.base_pos = s.pos;
            s.rows = rows;
            s.base_valid = true;
            s.recorded = @splat(false);
            s.phase = .working;
        }
        pub fn admit(s: *const Self, rows: usize) !void {
            if (s.phase != .working or rows != s.rows or rows > s.layout.capacity - s.base_pos) return error.Qwen4StatePhase;
        }
        /// The forward calls this only after its layer's convolution, recurrence and lexical row writes were queued.
        pub fn captured(s: *Self, layer: usize) !void {
            if (s.phase != .working or layer >= s.layout.count or s.recorded[layer]) return error.Qwen4StatePhase;
            s.recorded[layer] = true;
        }
        pub fn advanced(s: *Self, tokens: []const u32) !void {
            try s.admit(tokens.len);
            for (s.layout.layers[0..s.layout.count], 0..) |layer, i| {
                if ((layer.conv.bytes != 0 or layer.ple.bytes != 0) and !s.recorded[i]) return error.Qwen4StateMissingRow;
            }
            for (tokens) |token| if (token >= s.c.vocab) return error.TokenOutOfRange;
            @memcpy(s.tokens[s.base_pos..][0..tokens.len], tokens);
            s.pos = s.base_pos + tokens.len;
            s.phase = .verified;
        }
        /// The shared lane verifier passes a prefix count; no discarded row's recurrent state is replayed or reused.
        pub fn keep(s: *Self, count: usize) !void {
            if (s.phase != .verified or count > s.rows) return error.Qwen4StatePhase;
            const was_spec = !s.final_only and s.rows > 1;
            if (s.final_only) {
                if (count != 0 and count != s.rows) return error.Qwen4StatePhase;
                if (count == s.rows) {
                    if (s.write_base != 0) {
                        try s.backend.copy(s.buffer, s.layout.kv_bytes, s.buffer, s.layout.kv_bytes + s.write_base * s.layout.state_bytes, s.layout.state_bytes);
                    }
                    s.current_slot = 0;
                }
                s.final_only = false;
            } else if (count > 0) {
                const next_slot = s.write_base + count - 1;
                // Pin speculative verify's committed frame back to slot 0 so CUDA Graphs only need
                // 6 keys (rows 1..6, cur_slot=0) instead of thrashing 18*6 = 108 ring-position keys.
                if (was_spec and next_slot != 0) {
                    try s.backend.copy(s.buffer, s.layout.kv_bytes, s.buffer, s.layout.kv_bytes + next_slot * s.layout.state_bytes, s.layout.state_bytes);
                    s.current_slot = 0;
                } else {
                    s.current_slot = next_slot;
                }
            }
            s.pos = s.base_pos + count;
            s.rows = 0;
            s.base_valid = false;
            s.phase = .ready;
        }
        /// An interrupted forward rolls back to its untouched base; a failed base copy requires reset instead.
        pub fn abort(s: *Self) !void {
            if (!s.base_valid) return error.Qwen4StateMissingBase;
            s.pos = s.base_pos;
            s.rows = 0;
            s.final_only = false;
            s.base_valid = false;
            s.phase = .ready;
        }
    };
}
