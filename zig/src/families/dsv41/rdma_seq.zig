//! The RDMA ring's sequence bookkeeping (rdma.zig's proxy thread), apart from the verbs so it can be tested: a
//! slot's parts over the devices, a peer's parts back to whole sequences, and when a slot's writes have all been sent.
const std = @import("std");

pub const max_ranks = 8;
pub const max_devices = 4;
pub const max_slots = 16;
pub const force_stripe: u64 = 1 << 63; // in the local doorbell's size word, never in the payload

/// Device `d`'s part of an `n`-byte slot over `nd` devices: whole 16-byte units each, the last device takes the rest.
pub fn part(n: u64, nd: u32, d: u32) struct { off: u64, len: u64 } {
    const unit = n / 16 / nd * 16;
    const off = unit * d;
    return .{ .off = off, .len = if (d == nd - 1) n - off else unit };
}

/// The V11 immediate: the sequence's low 32 bits in network order, for both kinds of QP.
pub fn immediate(q: u64) u32 {
    return std.mem.nativeToBig(u32, @truncate(q));
}

fn extend(last: u64, low: u32) u64 {
    var q = (last & ~@as(u64, 0xffff_ffff)) | low;
    if (q <= last) q += 1 << 32;
    return q;
}

pub fn singleRail(size: u64, max_bytes: u32, nd: u32, q: u64) ?usize {
    if (nd != 2 or max_bytes == 0 or size > max_bytes) return null;
    return @intCast(q & 1);
}

/// Track received parts by sequence, since a rail can skip a sequence or deliver later parts before the other rail.
pub const Arrivals = struct {
    const Pending = struct { need: u8 = 0, got: u8 = 0 };

    nd: u32,
    slots: u32,
    pending: [max_ranks][max_slots]Pending = @splat(@splat(.{})),
    published: [max_ranks]u64 = @splat(0),

    /// A receive completion from `peer` on device `d`: the sequences `from`..`to` (inclusive; none when from > to) whose
    /// every part is now in, to publish in order. Invalid or duplicate completions return null.
    pub fn arrive(a: *Arrivals, peer: usize, d: usize, imm: u32, single: bool) ?struct { from: u64, to: u64 } {
        const last = a.published[peer];
        const q = extend(last, std.mem.bigToNative(u32, imm));
        if (q - last > a.slots or (single and (a.nd != 2 or d != q & 1))) return null;
        const bit = @as(u8, 1) << @intCast(d);
        const need = if (single) bit else (@as(u8, 1) << @intCast(a.nd)) - 1;
        const p = &a.pending[peer][q % a.slots];
        if (p.got & bit != 0 or (p.need != 0 and p.need != need)) return null;
        p.need = need;
        p.got |= bit;
        while (true) {
            const next = &a.pending[peer][(a.published[peer] + 1) % a.slots];
            if (next.need == 0 or next.got != next.need) break;
            next.* = .{};
            a.published[peer] += 1;
        }
        return .{ .from = last + 1, .to = a.published[peer] };
    }
};

/// Write completions a gather's slot still owes: one a peer and device.
pub const Sends = struct {
    slots: u32,
    left: [max_slots]u32 = @splat(0),

    pub fn post(s: *Sends, q: u64, need: u32) void {
        const slot = q % s.slots;
        std.debug.assert(s.left[slot] == 0 and need > 0);
        s.left[slot] = need;
    }

    /// One completed write of sequence `q`: q when it was the last its slot owed (the slot may be staged again), else null.
    pub fn complete(s: *Sends, q: u64) ?u64 {
        const slot = q % s.slots;
        std.debug.assert(s.left[slot] > 0);
        s.left[slot] -= 1;
        return if (s.left[slot] == 0) q else null;
    }
};

test "a slot's parts: whole 16-byte units a device, the rest on the last" {
    const a = part(120_000, 2, 0);
    const b = part(120_000, 2, 1);
    try std.testing.expectEqual(@as(u64, 0), a.off);
    try std.testing.expectEqual(@as(u64, 60_000), a.len);
    try std.testing.expectEqual(@as(u64, 60_000), b.off);
    try std.testing.expectEqual(@as(u64, 60_000), b.len);
    const c = part(48, 2, 1);
    try std.testing.expectEqual(@as(u64, 16), c.off);
    try std.testing.expectEqual(@as(u64, 32), c.len);
    try std.testing.expectEqual(@as(u64, 0), part(0, 2, 0).len);
    try std.testing.expectEqual(@as(u64, 0), part(0, 2, 1).len);
    try std.testing.expectEqual(@as(u64, 4096), part(4096, 1, 0).len);
}

test "only eligible slots use one alternating rail; every QP keeps the original immediate" {
    try std.testing.expectEqual(@as(?usize, 1), singleRail(256 * 1024, 256 * 1024, 2, 1));
    try std.testing.expectEqual(@as(?usize, 0), singleRail(16, 256 * 1024, 2, 2));
    try std.testing.expectEqual(null, singleRail(256 * 1024 + 16, 256 * 1024, 2, 1));
    try std.testing.expectEqual(null, singleRail(force_stripe | 16, 256 * 1024, 2, 1));
    try std.testing.expectEqual(null, singleRail(16, 0, 2, 1));
    try std.testing.expectEqual(null, singleRail(16, 256 * 1024, 4, 1));
    try std.testing.expectEqual(@as(u32, 0x8102_0304), std.mem.bigToNative(u32, immediate(0x8102_0304)));
}

test "mixed rail arrivals publish in sequence across slot reuse and both immediate boundaries" {
    for ([_]u64{ 0, 0x7fff_fffc, 0xffff_fffc }) |base| {
        var a: Arrivals = .{ .nd = 2, .slots = 4 };
        a.published[1] = base;
        // q1 single on rail 1, q2 dual, q3 single on rail 1, q4 single on rail 0.
        try std.testing.expectEqual(base, a.arrive(1, 0, immediate(base + 2), false).?.to);
        try std.testing.expectEqual(base, a.arrive(1, 0, immediate(base + 4), true).?.to);
        try std.testing.expectEqual(base + 1, a.arrive(1, 1, immediate(base + 1), true).?.to);
        try std.testing.expectEqual(base + 2, a.arrive(1, 1, immediate(base + 2), false).?.to);
        const together = a.arrive(1, 1, immediate(base + 3), true).?;
        try std.testing.expectEqual(base + 3, together.from);
        try std.testing.expectEqual(base + 4, together.to);
        try std.testing.expectEqual(null, a.arrive(1, 0, immediate(base + 5), true));
        try std.testing.expectEqual(base + 5, a.arrive(1, 1, immediate(base + 5), true).?.to);
        try std.testing.expectEqual(null, a.arrive(1, 1, immediate(base + 5), true));
        try std.testing.expectEqual(@as(u64, 0), a.arrive(3, 1, immediate(1), false).?.to);
    }
    var b: Arrivals = .{ .nd = 1, .slots = 4 };
    try std.testing.expectEqual(@as(u64, 1), b.arrive(0, 0, immediate(1), false).?.to);
}

test "a slot is sent after its last write: peers x devices completions" {
    var s: Sends = .{ .slots = 4 };
    s.post(1, 6);
    s.post(2, 3);
    for (0..5) |_| try std.testing.expectEqual(@as(?u64, null), s.complete(1));
    try std.testing.expectEqual(@as(?u64, 1), s.complete(1));
    // sequence 5 reuses slot 1 and starts its own count
    s.post(5, 3);
    for (0..2) |_| try std.testing.expectEqual(@as(?u64, null), s.complete(5));
    try std.testing.expectEqual(@as(?u64, null), s.complete(2));
    try std.testing.expectEqual(@as(?u64, 5), s.complete(5));
}

test "mixed rails retire 15360 sequences in order despite shuffled completions" {
    const Completion = struct { i: usize, rail: usize, single: bool };
    var prng = std.Random.DefaultPrng.init(7);
    for ([_]u32{ 2, 4, 8, 16 }) |slots| {
        var a: Arrivals = .{ .nd = 2, .slots = slots };
        for ([_]usize{ 0, 1 }) |peer| a.published[peer] = 0xffff_fffc;
        for (0..256) |batch| {
            for ([_]usize{ 0, 1 }) |peer| {
                var sends: Sends = .{ .slots = slots };
                const base = a.published[peer];
                var events: [2 * max_slots]Completion = undefined;
                var count: usize = 0;
                var left: [max_slots]u32 = undefined;
                for (0..slots) |i| {
                    const q = base + i + 1;
                    const size: u64 = switch ((batch + i) % 4) {
                        0 => force_stripe | 160 * 1024,
                        1 => 320 * 1024,
                        else => 16,
                    };
                    const single = singleRail(size, 256 * 1024, 2, q);
                    const need: u32 = if (single != null) 1 else 2;
                    left[i] = need;
                    sends.post(q, need);
                    for (0..need) |rail| {
                        events[count] = .{ .i = i, .rail = single orelse rail, .single = single != null };
                        count += 1;
                    }
                }
                prng.random().shuffle(Completion, events[0..count]);
                var published: usize = 0;
                for (events[0..count]) |event| {
                    const q = base + event.i + 1;
                    const got = a.arrive(peer, event.rail, immediate(q), event.single).?;
                    try std.testing.expectEqual(base + published + 1, got.from);
                    left[event.i] -= 1;
                    try std.testing.expectEqual(if (left[event.i] == 0) @as(?u64, q) else null, sends.complete(q));
                    while (published < slots and left[published] == 0) published += 1;
                    try std.testing.expectEqual(base + published, got.to);
                }
                try std.testing.expectEqual(base + slots, a.published[peer]);
            }
        }
    }
}
