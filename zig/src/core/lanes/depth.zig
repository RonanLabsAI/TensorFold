//! Draft depth by expected tokens a millisecond (Python family_depth.py DraftDepth and FamilyRounds._head_depth).
const std = @import("std");
const Allocator = std.mem.Allocator;
const Table = @import("table.zig").Table;
const alloc = @import("allocate.zig");

pub const Constants = struct {
    depth_rate: f64 = 0.15, // weight of the newest round in a depth's acceptance
    depth_probe_every: u64 = 8, // rounds between probes one depth deeper
    cost_rate: f64 = 0.2, // weight of the newest round in a depth's measured time
    plain_margin: f64 = 1.05, // a drafted depth must beat plain rounds' tokens a ms by this much
    plain_wait_most: u64 = 128, // plain rounds between probes at most
    draft_slack: i64 = 2, // drafts a stream offers past what its last shared round granted it
};

/// A stream's acceptance by depth and probe counters (Python `_depth_state[stream]`).
pub const State = struct {
    p: []f64,
    rounds: u64 = 0,
    plain: ?u64 = null,
    wait: ?u64 = null,
    ms: ?Table = null, // plain_guard: the stream's own round times

    pub fn deinit(st: *State, gpa: Allocator) void {
        gpa.free(st.p);
        if (st.ms) |*t| t.deinit(gpa);
    }
};

/// What the rule reads of a stream when it decides.
pub const Who = struct {
    state: *?State,
    draft_room: i64,
    finished: bool,
    forced: bool,
    granted: ?u32 = null,
    stream: ?*anyopaque = null,
    sampled: bool = false, // keyed draws: host work a row that a greedy round does not have
};

/// Whether a copied continuation is ahead of a stream (the round loop proposes; Python `_copy_proposal`).
pub const Probe = struct {
    ptr: *anyopaque,
    copy: *const fn (ptr: *anyopaque, who: *const Who) bool,
};

/// A shared round's time past its forward: `ms` without its head steps, `head` the steps' modeled time.
pub const Overhead = struct { streams: u32, ms: f64, head: f64 = 0.0 };

pub const Rule = struct {
    gpa: Allocator,
    k: Constants = .{},
    prior: []const f64,
    most_drafts: u32,
    family_costs: *const Table,
    shared_costs: *const Table,
    mtp_step_ms: f64,
    plain_guard: bool,
    node_probabilities: bool,
    batch_rows: u32,
    batched_heads: bool = false, // one batch drafts every stream of a shared round (its steps: the deepest stream's)
    round_ms: Table = .{}, // a round's wall time by drafts, every stream's: what sampled streams price by
    overhead: std.ArrayList(Overhead) = .empty, // a shared round's ms past its forward, by streams (insertion order)
    greedy_ms: Table = .{}, // round_ms from greedy rounds alone: what greedy streams price by
    greedy_overhead: std.ArrayList(Overhead) = .empty, // overhead from rounds without a sampled stream
    plain_overhead: std.ArrayList(Overhead) = .empty, // overhead from rounds that drafted nothing: what plain batches price by
    greedy_plain_overhead: std.ArrayList(Overhead) = .empty, // plain_overhead from rounds without a sampled stream

    pub fn deinit(r: *Rule) void {
        r.round_ms.deinit(r.gpa);
        r.overhead.deinit(r.gpa);
        r.greedy_ms.deinit(r.gpa);
        r.greedy_overhead.deinit(r.gpa);
        r.plain_overhead.deinit(r.gpa);
        r.greedy_plain_overhead.deinit(r.gpa);
    }

    pub fn rates(r: *Rule, who: Who) ![]f64 {
        if (who.state.* == null) {
            const n = @min(r.prior.len, @max(1, r.most_drafts));
            who.state.* = .{ .p = try r.gpa.dupe(f64, r.prior[0..n]) };
        }
        return who.state.*.?.p;
    }

    /// Draft j was tried when drafts 1 .. j - 1 were kept; its estimate moves toward whether it was kept.
    pub fn observeDepth(r: *Rule, who: Who, proposed: i64, accepted: i64) !void {
        const p = try r.rates(who);
        const n = @min(@max(proposed, 0), @as(i64, @intCast(p.len)));
        var j: i64 = 0;
        while (j < n) : (j += 1) {
            if (accepted < j) break;
            const hit: f64 = if (accepted > j) 1.0 else 0.0;
            const at: usize = @intCast(j);
            p[at] += r.k.depth_rate * (hit - p[at]);
        }
    }

    /// Round times by depth: the stream's own under `plain_guard`, else greedy rounds' for a greedy stream.
    fn costs(r: *Rule, who: ?Who) !*Table {
        const w = who orelse return &r.round_ms;
        if (!r.plain_guard) return if (w.sampled) &r.round_ms else &r.greedy_ms;
        _ = try r.rates(w);
        const st = &w.state.*.?;
        if (st.ms == null) st.ms = .{};
        return &st.ms.?;
    }

    /// A stream's first round carries the prefill-to-decode switch: its time stays out of the costs.
    pub fn observeCost(r: *Rule, drafts: i64, ms: f64, initializing: bool, who: ?Who) !void {
        if (drafts < 0 or (drafts == 0 and !r.plain_guard) or initializing) return;
        const table = try r.costs(who);
        try r.blend(table, drafts, ms);
        if (table == &r.greedy_ms) try r.blend(&r.round_ms, drafts, ms); // a greedy round counts for every stream too
    }

    fn blend(r: *Rule, table: *Table, drafts: i64, ms: f64) !void {
        const before = table.get(drafts);
        try table.put(r.gpa, drafts, if (before) |b| b + r.k.cost_rate * (ms - b) else ms);
    }

    /// Measured round time when there is one, else the load-time forward cost plus head steps.
    pub fn roundCost(r: *Rule, drafts: i64, who: ?Who) !?f64 {
        const table = try r.costs(who);
        if (table.get(drafts)) |v| return v;
        const forward = r.family_costs.get(drafts + 1) orelse return null;
        var modeled = forward + r.mtp_step_ms * @as(f64, @floatFromInt(drafts));
        if (r.plain_guard) {
            // untimed: its model plus the least time a row of a timed round took beyond its model
            var least: ?f64 = null;
            for (table.slots, 0..) |slot, d| {
                const ms = slot orelse continue;
                const fc = r.family_costs.get(@intCast(d + 1)) orelse continue;
                const beyond = (ms - fc - r.mtp_step_ms * @as(f64, @floatFromInt(d))) / @as(f64, @floatFromInt(d + 1));
                least = if (least) |l| (if (beyond < l) beyond else l) else beyond;
            }
            const floor = least orelse 0.0;
            modeled += @as(f64, @floatFromInt(drafts + 1)) * (if (floor > 0.0) floor else 0.0);
        }
        return modeled;
    }

    /// The most expected tokens a ms, probing one depth farther every `depth_probe_every` rounds.
    pub fn depth(r: *Rule, who: Who) !i64 {
        const most = @min(@as(i64, r.most_drafts), @max(1, who.draft_room - 1));
        if (most <= 0) return 0;
        const p = try r.rates(who);
        if (r.family_costs.empty()) {
            const want: i64 = if (p[0] < 0.8) 1 else if (p[0] < 0.9) 2 else 3;
            return @max(1, @min(most, want));
        }
        var best: i64 = 1;
        var best_rate: f64 = -1.0;
        if (r.plain_guard) {
            if (try r.roundCost(0, who)) |plain| {
                if (plain != 0.0) { // a draft must beat plain by plain_margin: estimates near the line are noise
                    best = 0;
                    best_rate = r.k.plain_margin / plain;
                }
            }
        }
        var expected: f64 = 1.0;
        var run: f64 = 1.0;
        var d: i64 = 1;
        while (d <= most) : (d += 1) {
            const cost = (try r.roundCost(d, who)) orelse break;
            const at: usize = @intCast(d - 1);
            run *= if (at < p.len) p[at] else p[p.len - 1];
            expected += run;
            if (expected / cost > best_rate) {
                best = d;
                best_rate = expected / cost;
            }
        }
        const st = &who.state.*.?;
        st.rounds += 1;
        if (best == 0) return @intFromBool(r.probePlain(st));
        st.plain = 0;
        st.wait = r.k.depth_probe_every;
        if (best < most and st.rounds % r.k.depth_probe_every == 0) best += 1;
        return best;
    }

    /// One draft after `wait` plain rounds in a row; each probe doubles the wait until drafting wins again.
    fn probePlain(r: *Rule, st: *State) bool {
        st.plain = (st.plain orelse 0) + 1;
        const wait = st.wait orelse r.k.depth_probe_every;
        if (st.plain.? < wait) return false;
        st.plain = 0;
        st.wait = @min(2 * wait, r.k.plain_wait_most);
        return true;
    }

    /// Python `_head_depth`: the next round's head drafts for a stream (0 when forced, 1 with a copy ahead).
    /// Under `plain_guard` a node-probability head prices its lone depth like any other (depth: plain rounds
    /// compete, probes included) instead of always drafting at least one; the node's chances still trim the
    /// verify rows. Without the guard the node shortcut is unchanged.
    pub fn headDepth(r: *Rule, who: *const Who, budget: ?i64, probe: Probe) !i64 {
        const d: i64 = if (who.finished) 0 else if (budget) |b| b else if (r.node_probabilities and !r.plain_guard)
            @min(@as(i64, r.most_drafts), @max(1, who.draft_room - 1))
        else
            try r.depth(who.*);
        if (who.forced) return 0;
        if (d != 0 and probe.copy(probe.ptr, who)) return 1;
        return d;
    }

    /// Head drafts for the streams of a shared round, sized by allocation over their chain chances.
    pub fn budgets(r: *Rule, whos: []Who, probe: Probe, sampled: bool, out: []i64) !void {
        if (r.node_probabilities and !r.plain_guard) {
            for (whos, out) |*w, *o| {
                const inner = try r.headDepth(w, null, probe);
                const granted: i64 = if (w.granted) |g| g else r.most_drafts;
                o.* = try r.headDepth(w, @min(inner, granted + r.k.draft_slack), probe);
            }
            return;
        }
        const most = try r.gpa.alloc(i64, whos.len);
        defer r.gpa.free(most);
        const probs = try r.gpa.alloc([]f64, whos.len);
        defer r.gpa.free(probs);
        var made: usize = 0;
        defer for (probs[0..made]) |p| r.gpa.free(p);
        for (whos, most, probs) |w, *m, *p| {
            m.* = @min(@as(i64, r.most_drafts), @max(1, w.draft_room - 1));
            p.* = try alloc.chainProbabilities(r.gpa, try r.rates(w), @intCast(m.*));
            made += 1;
        }
        const ones = try r.gpa.alloc(u32, whos.len);
        defer r.gpa.free(ones);
        @memset(ones, 1);
        // drafts priced by their head steps: an overhead that held them would favour the depths it was measured at
        const head: alloc.HeadCost = .{ .step_ms = r.mtp_step_ms, .batched = r.batched_heads };
        const counts = try alloc.allocateDrafts(r.gpa, ones, probs, r.shared_costs, r.fixedMs(whos.len, sampled), @max(whos.len, r.batch_rows), head);
        defer r.gpa.free(counts);
        if (r.node_probabilities) {
            // plain_guard with a node head (the path above took the guard off): allocation priced the verify
            // rows, but its overhead is the drafted rounds' own (the draft pass inside it), which plain rounds
            // do not pay. Price the batch plain against the batch drafted and draft nothing when plain wins:
            // every stream at depth 0 but a probePlain probe now and then, so the round loop asks for no drafts
            // and the backend runs no draft pass at all. When drafting pays, streams allocation left at 0 stay
            // out (probes rejoin them) and the rest take the node's full depth as without the guard; their
            // chances still trim the verify rows.
            if (r.plainBatch(counts, probs, sampled)) {
                for (whos, out) |*w, *o| {
                    const st = &w.state.*.?;
                    st.rounds += 1;
                    o.* = try r.headDepth(w, @intFromBool(r.probePlain(st)), probe);
                }
                return;
            }
            for (whos, most, counts, out) |*w, m, c, *o| {
                const st = &w.state.*.?;
                st.rounds += 1;
                if (c == 0) {
                    o.* = try r.headDepth(w, @intFromBool(r.probePlain(st)), probe);
                    continue;
                }
                st.plain = 0;
                st.wait = r.k.depth_probe_every;
                const granted: i64 = if (w.granted) |g| g else r.most_drafts;
                o.* = try r.headDepth(w, @min(m, granted + r.k.draft_slack), probe); // m: the node's full depth
            }
            return;
        }
        if (r.plain_guard) {
            // no draft where none pays; a probe after a growing run of plain rounds
            for (whos, counts) |w, *c| {
                const st = &w.state.*.?;
                st.rounds += 1;
                if (c.* != 0) {
                    st.plain = 0;
                    st.wait = r.k.depth_probe_every;
                } else c.* = @intFromBool(r.probePlain(st));
            }
            for (whos, most, counts, out) |*w, m, c, *o| o.* = try r.headDepth(w, @min(m, @as(i64, c)), probe);
            return;
        }
        for (whos, most, counts, out) |*w, m, c, *o| o.* = try r.headDepth(w, @min(m, @max(1, @as(i64, c))), probe);
    }

    /// A shared round's ms beyond its forward at this many streams (the nearest measured count, first seen on ties).
    pub fn overheadMs(r: *const Rule, streams: usize, sampled: bool) f64 {
        const o = r.nearest(streams, sampled) orelse return 8.0;
        return o.ms + o.head;
    }

    /// overheadMs without the head steps the measured rounds drafted.
    pub fn fixedMs(r: *const Rule, streams: usize, sampled: bool) f64 {
        const o = r.nearest(streams, sampled) orelse return 8.0;
        return o.ms;
    }

    /// A plain batch's ms beyond its forward at exactly this many streams, from rounds that drafted nothing
    /// (null: none measured yet at this count). Exact counts only: a lone stream's round reports no head time
    /// apart from its forward, so its plain entry may carry a drafted round's head ms and must not price a
    /// shared batch.
    pub fn plainFixedMs(r: *const Rule, streams: usize, sampled: bool) ?f64 {
        const list = if (sampled) r.plain_overhead.items else r.greedy_plain_overhead.items;
        for (list) |o| if (o.streams == streams) return o.ms;
        return null;
    }

    /// Whether a shared batch of node-probability streams runs plain: allocation's drafted batch (its counts'
    /// expected tokens over the drafted rounds' measured overhead, draft pass included) fails to beat the
    /// plain batch (the same streams' rows over a plain round's overhead) by plain_margin. Until a plain
    /// round at this stream count is measured its overhead prices as 0, so a batch whose drafted margin is
    /// thinner than its own overhead runs one plain round and measures it; from then on both sides are
    /// measured. Allocation finding no paying draft is plain at any overhead.
    fn plainBatch(r: *const Rule, counts: []const u32, probs: []const []const f64, sampled: bool) bool {
        const n = counts.len;
        if (n == 0) return true;
        var rows: u64 = n;
        var expected: f64 = @floatFromInt(n);
        var steps: u64 = 0;
        var deepest: u32 = 0;
        var any = false;
        for (counts, probs) |c, p| {
            rows += c;
            steps += c;
            deepest = @max(deepest, c);
            if (c > 0) any = true;
            for (p[0..@min(c, p.len)]) |x| expected += x;
        }
        if (!any) return true;
        const plain_fwd = r.shared_costs.get(@intCast(n)) orelse return false;
        const draft_fwd = r.shared_costs.get(@intCast(rows)) orelse return false;
        const head_ms = r.mtp_step_ms * @as(f64, @floatFromInt(if (r.batched_heads) deepest else steps));
        const draft_ms = draft_fwd + r.fixedMs(n, sampled) + head_ms;
        const plain_ms = plain_fwd + (r.plainFixedMs(n, sampled) orelse 0.0);
        return expected / draft_ms <= r.k.plain_margin * (@as(f64, @floatFromInt(n)) / plain_ms);
    }

    fn nearest(r: *const Rule, streams: usize, sampled: bool) ?Overhead {
        const list = if (sampled) r.overhead.items else r.greedy_overhead.items;
        if (list.len == 0) return null;
        var best = list[0];
        for (list[1..]) |o| {
            if (distance(o.streams, streams) < distance(best.streams, streams)) best = o;
        }
        return best;
    }

    /// The modeled time of a shared round's head steps for the depths it drafted.
    pub fn headMs(r: *const Rule, depths: []const i64) f64 {
        var steps: i64 = 0;
        for (depths) |d| steps = if (r.batched_heads) @max(steps, d) else steps + d;
        return r.mtp_step_ms * @as(f64, @floatFromInt(steps));
    }

    /// `sampled`: the round drew keyed samples, so it counts for sampled streams' overhead alone; `head_ms` its drafts.
    pub fn observeOverhead(r: *Rule, streams: u32, rows: u64, ms: f64, sampled: bool, head_ms: f64) !void {
        const forward = r.shared_costs.get(@intCast(rows)) orelse return;
        const extra = if (ms - forward > 0.0) ms - forward else 0.0;
        const fixed = if (extra - head_ms > 0.0) extra - head_ms else 0.0;
        try r.addOverhead(&r.overhead, streams, fixed, extra - fixed);
        if (!sampled) try r.addOverhead(&r.greedy_overhead, streams, fixed, extra - fixed);
        if (head_ms == 0.0) {
            // a round that drafted nothing (its budgets were all 0): its fixed ms prices plain batches
            try r.addOverhead(&r.plain_overhead, streams, fixed, 0.0);
            if (!sampled) try r.addOverhead(&r.greedy_plain_overhead, streams, fixed, 0.0);
        }
    }

    fn addOverhead(r: *Rule, list: *std.ArrayList(Overhead), streams: u32, fixed: f64, head: f64) !void {
        for (list.items) |*o| {
            if (o.streams == streams) {
                o.ms = o.ms + 0.2 * (fixed - o.ms);
                o.head = o.head + 0.2 * (head - o.head);
                return;
            }
        }
        try list.append(r.gpa, .{ .streams = streams, .ms = fixed, .head = head });
    }
};

fn distance(a: u32, b: usize) usize {
    const x: usize = a;
    return if (x > b) x - b else b - x;
}

test "a depth's acceptance estimate moves by the configured weight of the newest round" {
    const gpa = std.testing.allocator;
    const empty: Table = .{};
    var rule: Rule = .{ .gpa = gpa, .k = .{ .depth_rate = 0.08 }, .prior = &.{ 0.5, 0.5 }, .most_drafts = 2, .family_costs = &empty, .shared_costs = &empty, .mtp_step_ms = 0.5, .plain_guard = true, .node_probabilities = false, .batch_rows = 8 };
    defer rule.deinit();
    var st: ?State = null;
    defer if (st) |*s| s.deinit(gpa);
    const who: Who = .{ .state = &st, .draft_room = 100, .finished = false, .forced = false };
    try rule.observeDepth(who, 2, 1); // the first draft landed, the second did not
    try std.testing.expectApproxEqAbs(@as(f64, 0.54), st.?.p[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.46), st.?.p[1], 1e-12);
}

test "depth picks the most tokens a ms and probes deeper" {
    const gpa = std.testing.allocator;
    var fc: Table = .{};
    defer fc.deinit(gpa);
    for (1..5) |w| try fc.put(gpa, @intCast(w), 5.0 + @as(f64, @floatFromInt(w)));
    const shared: Table = .{};
    var rule: Rule = .{ .gpa = gpa, .prior = &.{ 0.9, 0.9, 0.9 }, .most_drafts = 3, .family_costs = &fc, .shared_costs = &shared, .mtp_step_ms = 0.5, .plain_guard = false, .node_probabilities = false, .batch_rows = 8 };
    defer rule.deinit();
    var st: ?State = null;
    defer if (st) |*s| s.deinit(gpa);
    const who: Who = .{ .state = &st, .draft_room = 100, .finished = false, .forced = false };
    try std.testing.expectEqual(@as(i64, 3), try rule.depth(who));
}

test "a shared round's drafts come out the same whichever depths its overhead was measured at" {
    const gpa = std.testing.allocator;
    var shared: Table = .{};
    defer shared.deinit(gpa);
    for (1..17) |w| try shared.put(gpa, @intCast(w), 10.0 + 2.0 * @as(f64, @floatFromInt(w)));
    const empty: Table = .{};
    const No = struct {
        fn copy(_: *anyopaque, _: *const Who) bool {
            return false;
        }
    };
    var unused: u8 = 0;
    const probe: Probe = .{ .ptr = &unused, .copy = No.copy };
    var got: [2][2]i64 = undefined;
    for ([_][2]i64{ .{ 1, 1 }, .{ 3, 3 } }, &got) |measured, *out| {
        var rule: Rule = .{ .gpa = gpa, .prior = &.{ 0.9, 0.8, 0.7, 0.6 }, .most_drafts = 4, .family_costs = &empty, .shared_costs = &shared, .mtp_step_ms = 3.0, .plain_guard = false, .node_probabilities = false, .batch_rows = 16 };
        defer rule.deinit();
        // two streams' round: their pending rows and the drafts verified, 3 ms of its own, then each drafted step
        const rows: u64 = @intCast(2 + measured[0] + measured[1]);
        const head = rule.headMs(&measured);
        try rule.observeOverhead(2, rows, shared.get(@intCast(rows)).? + 3.0 + head, false, head);
        var states: [2]?State = .{ null, null };
        defer for (&states) |*s| if (s.*) |*x| x.deinit(gpa);
        var whos = [_]Who{ .{ .state = &states[0], .draft_room = 100, .finished = false, .forced = false }, .{ .state = &states[1], .draft_room = 100, .finished = false, .forced = false } };
        try rule.budgets(&whos, probe, false, out);
    }
    try std.testing.expectEqualSlices(i64, &got[0], &got[1]);
}

// The GB300 lane's measured forward tables (dsv41: weights.tp1_round_ms on one station, draft.gb300_fp8_round_ms
// on two), copied so the saturated-batch pricing below is checked against the served numbers, not a sketch.
const tp1_ms = [_]f64{
    9.4,  10.4, 11.1, 11.8, 12.8, 13.7, 14.6, 15.6, 16.5, 17.4, 18.4, 19.3, 20.2, 21.1, 22.1, 23.0,
    23.7, 24.4, 25.1, 25.8, 26.4, 27.1, 27.8, 28.5, 29.2, 29.9, 30.6, 31.3, 31.9, 32.6, 33.3, 34.0,
    34.7, 35.6, 36.5, 37.4, 38.3, 39.2, 40.1, 41.0, 41.8, 42.7, 43.6, 44.5, 45.4, 46.3, 47.2, 48.1,
    49.0, 49.9, 50.8, 51.7, 52.6, 53.5, 54.4, 55.3, 56.1, 57.0, 57.9, 58.8, 59.7, 60.6, 61.5, 62.4,
};
const tp2_ms = [_]f64{
    6.50,  6.80,  7.10,  7.40,  7.70,  8.00,  8.30,  8.60,  8.92,  9.25,  9.57,  9.90,  10.22, 10.55, 10.88, 11.20,
    11.59, 11.99, 12.38, 12.77, 13.17, 13.56, 13.96, 14.35, 14.74, 15.14, 15.53, 15.93, 16.32, 16.71, 17.11, 17.50,
    17.84, 18.19, 18.53, 18.88, 19.22, 19.56, 19.91, 20.25, 20.59, 20.94, 21.28, 21.62, 21.97, 22.31, 22.66, 23.00,
    23.34, 23.69, 24.03, 24.38, 24.72, 25.06, 25.41, 25.75, 26.09, 26.44, 26.78, 27.12, 27.47, 27.81, 28.16, 28.50,
    28.84, 29.19, 29.53, 29.88, 30.22, 30.56, 30.91, 31.25, 31.59, 31.94, 32.28, 32.62, 32.97, 33.31, 33.66, 34.00,
    34.34, 34.69, 35.03, 35.38, 35.72, 36.06, 36.41, 36.75, 37.09, 37.44, 37.78, 38.12, 38.47, 38.81, 39.16, 39.50,
    39.86, 40.22, 40.58, 40.94, 41.30, 41.66, 42.02, 42.38, 42.73, 43.09, 43.45, 43.81, 44.17, 44.53, 44.89, 45.25,
    45.61, 45.97, 46.33, 46.69, 47.05, 47.41, 47.77, 48.12, 48.48, 48.84, 49.20, 49.56, 49.92, 50.28, 50.64, 51.00,
};

/// A node-probability rule on a GB300 table with measured plain and drafted overheads at `n` streams.
const Gb300 = struct {
    shared: Table = .{},
    family: Table = .{},
    rule: Rule = undefined,

    fn setup(g: *Gb300, gpa: Allocator, table: []const f64, step_ms: f64) !void {
        g.* = .{};
        errdefer g.shared.deinit(gpa);
        for (table, 1..) |ms, w| try g.shared.put(gpa, @intCast(w), ms);
        errdefer g.family.deinit(gpa);
        for (table[0..6], 1..) |ms, w| try g.family.put(gpa, @intCast(w), ms); // the window widths (pending + 5)
        g.rule = .{ .gpa = gpa, .prior = &.{ 0.75, 0.75, 0.75, 0.75, 0.75 }, .most_drafts = 5, .family_costs = &g.family, .shared_costs = &g.shared, .mtp_step_ms = step_ms, .plain_guard = true, .node_probabilities = true, .batch_rows = @intCast(table.len), .batched_heads = true };
    }

    fn deinit(g: *Gb300, gpa: Allocator) void {
        g.rule.deinit();
        g.family.deinit(gpa);
        g.shared.deinit(gpa);
    }

    /// One measured plain round at n streams, then enough drafted ones (rows_d rows, extra past forward) for
    /// the blended fixed overhead to settle on the drafted value.
    fn measure(g: *Gb300, n: u32, rows_d: u64, plain_extra: f64, draft_extra: f64, head_ms: f64) !void {
        try g.rule.observeOverhead(n, n, g.shared.get(@intCast(n)).? + plain_extra, false, 0.0);
        for (0..20) |_| try g.rule.observeOverhead(n, rows_d, g.shared.get(@intCast(rows_d)).? + draft_extra, false, head_ms);
    }
};

test "plain overhead is recorded from rounds that drafted nothing, at their stream count alone" {
    const gpa = std.testing.allocator;
    var g: Gb300 = undefined;
    try g.setup(gpa, &tp1_ms, 0.65);
    defer g.deinit(gpa);
    try std.testing.expect(g.rule.plainFixedMs(16, false) == null);
    try g.rule.observeOverhead(16, 32, tp1_ms[31] + 12.0, false, 0.65); // drafted: no plain entry
    try std.testing.expect(g.rule.plainFixedMs(16, false) == null);
    try g.rule.observeOverhead(16, 16, tp1_ms[15] + 2.0, false, 0.0); // plain
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), g.rule.plainFixedMs(16, false).?, 1e-12);
    // exact stream counts alone, and (as with overhead) a greedy plain round also prices sampled batches
    try std.testing.expect(g.rule.plainFixedMs(15, false) == null and g.rule.plainFixedMs(15, true) == null);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), g.rule.plainFixedMs(16, true).?, 1e-12);
}

test "a saturated TP1 batch of 16 runs plain (every depth 0, so no draft pass), and probes bring drafts back" {
    const gpa = std.testing.allocator;
    var g: Gb300 = undefined;
    try g.setup(gpa, &tp1_ms, 0.65); // one GB300: its per-step draft cost
    defer g.deinit(gpa);
    // at 16 streams a drafted round measures ~12 ms past its forward (the 80-row draft pass, absorb, host
    // round trip) where a plain one measures ~2: on tp1_ms the drafted batch's expected tok/ms at 0.75
    // acceptance cannot beat plain by the margin
    try g.measure(16, 32, 2.0, 12.0, 0.65);
    const No = struct {
        fn copy(_: *anyopaque, _: *const Who) bool {
            return false;
        }
    };
    var unused: u8 = 0;
    const probe: Probe = .{ .ptr = &unused, .copy = No.copy };
    var states: [16]?State = @splat(null);
    defer for (&states) |*s| if (s.*) |*x| x.deinit(gpa);
    var whos: [16]Who = undefined;
    for (&whos, &states) |*w, *s| w.* = .{ .state = s, .draft_room = 1000, .finished = false, .forced = false };
    var out: [16]i64 = undefined;
    try g.rule.budgets(&whos, probe, false, &out);
    for (out) |o| try std.testing.expectEqual(@as(i64, 0), o);
    // the plain run is probed: within a probe wait some round drafts 1 again, so a drop in load or a rise in
    // acceptance is seen at once
    var probed = false;
    for (0..16) |_| {
        try g.rule.budgets(&whos, probe, false, &out);
        for (out) |o| probed = probed or o == 1;
    }
    try std.testing.expect(probed);
}

test "TP1 at 8 streams and TP2 at 16 keep drafting at full node depth on their tables" {
    const gpa = std.testing.allocator;
    const No = struct {
        fn copy(_: *anyopaque, _: *const Who) bool {
            return false;
        }
    };
    var unused: u8 = 0;
    const probe: Probe = .{ .ptr = &unused, .copy = No.copy };
    // one GB300, 8 streams: the drafted overhead (~6 ms) still leaves the drafted batch ahead
    {
        var g: Gb300 = undefined;
        try g.setup(gpa, &tp1_ms, 0.65);
        defer g.deinit(gpa);
        try g.measure(8, 16, 1.5, 6.0, 0.65);
        var states: [8]?State = @splat(null);
        defer for (&states) |*s| if (s.*) |*x| x.deinit(gpa);
        var whos: [8]Who = undefined;
        for (&whos, &states) |*w, *s| w.* = .{ .state = s, .draft_room = 1000, .finished = false, .forced = false };
        var out: [8]i64 = undefined;
        try g.rule.budgets(&whos, probe, false, &out);
        for (out) |o| try std.testing.expectEqual(@as(i64, 5), o); // the node's full depth, as without the guard
    }
    // two GB300s, 16 streams: forward and pass both split, drafting stays well ahead
    {
        var g: Gb300 = undefined;
        try g.setup(gpa, &tp2_ms, 0.55);
        defer g.deinit(gpa);
        try g.measure(16, 64, 1.5, 4.0, 1.65);
        var states: [16]?State = @splat(null);
        defer for (&states) |*s| if (s.*) |*x| x.deinit(gpa);
        var whos: [16]Who = undefined;
        for (&whos, &states) |*w, *s| w.* = .{ .state = s, .draft_room = 1000, .finished = false, .forced = false };
        var out: [16]i64 = undefined;
        try g.rule.budgets(&whos, probe, false, &out);
        for (out) |o| try std.testing.expectEqual(@as(i64, 5), o);
    }
    // a lone stream prices through depth() under the guard and drafts deep on either table
    for ([_][]const f64{ &tp1_ms, &tp2_ms }) |table| {
        var g: Gb300 = undefined;
        try g.setup(gpa, table, 0.6);
        defer g.deinit(gpa);
        var st: ?State = null;
        defer if (st) |*s| s.deinit(gpa);
        const who: Who = .{ .state = &st, .draft_room = 1000, .finished = false, .forced = false };
        try std.testing.expect(try g.rule.headDepth(&who, null, probe) >= 3);
    }
}
