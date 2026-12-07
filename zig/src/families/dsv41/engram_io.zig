//! Engram rows from the original FP8 tables on local NVMe: a weight row and its scale row a row id, read by offset with
//! one pread each on a pool of threads (engram_io.cpp's gather_rows2), so a step's random rows cost about one latency.
//! gatherDirect reads them through O_DIRECT descriptors (gather_rows2_direct_at: each row's 4 KiB-aligned span into an
//! aligned bounce buffer, then the row copied out; the same bytes, the page cache skipped), and engram_aio.zig submits
//! a decode round's rows as kernel AIO on the same descriptors.
const std = @import("std");
const dio = @import("core").direct_io;
const engram = @import("engram.zig");

/// One layer's table: [rows, row_w] FP8 weights and [rows, row_s] E8M0 scales, by file and offset; fd_wd / fd_sd the same
/// files through O_DIRECT (-1 where the file system refuses it: the buffered ones serve). When the host has enough RAM
/// to hold the tables (e.g., 494 GiB GB300), map_w / map_s point directly into the read-only MAP_SHARED mapping.
pub const Table = struct {
    fd_w: std.c.fd_t,
    base_w: u64,
    row_w: usize,
    fd_s: std.c.fd_t,
    base_s: u64,
    row_s: usize,
    rows: u64,
    fd_wd: std.c.fd_t = -1,
    fd_sd: std.c.fd_t = -1,
    map_w: ?[*]const u8 = null,
    map_s: ?[*]const u8 = null,

    pub fn isMapped(t: Table) bool {
        return t.map_w != null and t.map_s != null;
    }
};

/// Direct RAM gather from an mmap'd Engram table (zero syscalls, zero NVMe IO, bit-exact).
pub fn gatherMmap(t: Table, ids: []const i64, out_w: []u8, out_s: []u8) !void {
    const mw = t.map_w orelse return error.NotMapped;
    const ms = t.map_s orelse return error.NotMapped;
    if (out_w.len != ids.len * t.row_w or out_s.len != ids.len * t.row_s) return error.BadSize;
    for (ids, 0..) |raw, i| {
        if (raw < 0) return error.ReadFailed;
        const id: u64 = @intCast(raw);
        if (id >= t.rows) return error.ReadFailed;
        @memcpy(out_w[i * t.row_w ..][0..t.row_w], mw[id * t.row_w ..][0..t.row_w]);
        @memcpy(out_s[i * t.row_s ..][0..t.row_s], ms[id * t.row_s ..][0..t.row_s]);
    }
}

/// `MemTotal:` and `MemAvailable:` of a /proc/meminfo text, in KiB (0 where a line is absent or unparseable).
pub const MemInfoKiB = struct { total_kib: u64, avail_kib: u64 };

pub fn parseMeminfoKiB(text: []const u8) MemInfoKiB {
    var out: MemInfoKiB = .{ .total_kib = 0, .avail_kib = 0 };
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const dst: *u64, const rest: []const u8 = if (std.mem.startsWith(u8, line, "MemTotal:"))
            .{ &out.total_kib, line["MemTotal:".len..] }
        else if (std.mem.startsWith(u8, line, "MemAvailable:"))
            .{ &out.avail_kib, line["MemAvailable:".len..] }
        else
            continue;
        const num = std.mem.trim(u8, rest, " \t");
        const end = std.mem.indexOfAny(u8, num, " \t") orelse num.len;
        dst.* = std.fmt.parseInt(u64, num[0..end], 10) catch 0;
    }
    return out;
}

/// True when the host should mmap Engram safetensors directly from RAM/page-cache instead of O_DIRECT NVMe reads.
/// TF_DS_ENGRAM_MMAP always wins ('0' off, anything else on). Otherwise auto-on on Linux hosts with at least
/// 384 GiB total RAM and 220 GiB available (494 GiB GB300 stations: both Engram shards, 203 GB, sit in page cache
/// with room to spare — measured -0.92 ms/step at TP=2 C16 and -1.8..-3.0 ms/step at TP=1, bit-exact); smaller
/// hosts stay on O_DIRECT so a cold cache cannot fault the tables in mid-round.
pub fn shouldMmap(io: std.Io) bool {
    _ = io;
    if (std.c.getenv("TF_DS_ENGRAM_MMAP")) |v| {
        return v[0] != '0';
    }
    if (comptime @import("builtin").os.tag != .linux) return false;
    const fd = std.c.open("/proc/meminfo", .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    if (fd < 0) return false;
    defer _ = std.c.close(fd);
    var buf: [4096]u8 = undefined;
    var len: usize = 0;
    while (len < buf.len) {
        const n = std.c.read(fd, buf[len..].ptr, buf.len - len);
        if (n <= 0) break;
        len += @intCast(n);
    }
    const mi = parseMeminfoKiB(buf[0..len]);
    const gib: u64 = 1024 * 1024; // KiB in a GiB
    return mi.total_kib >= 384 * gib and mi.avail_kib >= 220 * gib;
}

pub const Tables = struct {
    gpa: std.mem.Allocator,
    fds: std.ArrayList(std.c.fd_t) = .empty,
    mmaps: std.ArrayList([]align(std.heap.page_size_min) const u8) = .empty,
    /// By Engram layer id (layers.<id>.engram.embed.*).
    layers: std.AutoHashMapUnmanaged(u32, Table) = .empty,

    /// Every "*.safetensors" in `dir` whose header names a layer's engram.embed weight or scale.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Tables {
        var t: Tables = .{ .gpa = gpa };
        errdefer t.close();
        const want_mmap = shouldMmap(io);
        var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
        defer d.close(io);
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var halves: std.AutoHashMapUnmanaged(u32, [2]?struct { fd: std.c.fd_t, dfd: std.c.fd_t, base: u64, row: usize, rows: u64, map: ?[*]const u8 }) = .empty;
        var it = d.iterate();
        while (try it.next(io)) |e| {
            if (!std.mem.endsWith(u8, e.name, ".safetensors")) continue;
            const path = try std.fs.path.joinZ(a, &.{ dir, e.name });
            var file = try d.openFile(io, e.name, .{});
            defer file.close(io);
            const st = try file.stat(io);
            const fsize: usize = @intCast(st.size);
            var head: [8]u8 = undefined;
            if (try file.readPositionalAll(io, &head, 0) != 8) return error.BadSafetensors;
            const n: usize = @intCast(std.mem.readInt(u64, &head, .little));
            const json = try a.alloc(u8, n);
            if (try file.readPositionalAll(io, json, 8) != n) return error.BadSafetensors;
            // the header read here (not core.safetensors: the tables are F8_E4M3 values and F8_E8M0 scales)
            const h = try std.json.parseFromSliceLeaky(std.json.Value, a, json, .{});
            if (h != .object) return error.BadSafetensors;
            var opened: ?std.c.fd_t = null;
            var direct: std.c.fd_t = -1;
            var mapped: ?[*]const u8 = null;
            var names = h.object.iterator();
            while (names.next()) |kv| {
                const name = kv.key_ptr.*;
                const which: usize = if (std.mem.endsWith(u8, name, "engram.embed.weight")) 0 else if (std.mem.endsWith(u8, name, "engram.embed.scale")) 1 else continue;
                const layer = try layerOf(name);
                const en = try entry(kv.value_ptr.*);
                if (opened == null) {
                    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
                    if (fd < 0) return error.FileNotFound;
                    try t.fds.append(gpa, fd);
                    opened = fd;
                    if (want_mmap and fsize > 0) {
                        if (std.posix.mmap(null, fsize, .{ .READ = true }, .{ .TYPE = .SHARED }, fd, 0)) |mem| {
                            // Random 128-byte n-gram lookups must not trigger 128 KiB kernel readahead.
                            if (comptime @import("builtin").os.tag == .linux) {
                                _ = std.os.linux.madvise(@constCast(mem.ptr), mem.len, std.os.linux.MADV.RANDOM);
                            }
                            try t.mmaps.append(gpa, mem);
                            mapped = mem.ptr;
                        } else |_| {}
                    }
                    // and through O_DIRECT where the file system allows it
                    var df = dio.File.open(path) catch null;
                    if (df) |*f| {
                        if (f.direct) {
                            try t.fds.append(gpa, f.fd);
                            direct = f.fd;
                        } else f.close();
                    }
                }
                const gop = try halves.getOrPut(a, layer);
                if (!gop.found_existing) gop.value_ptr.* = .{ null, null };
                const base = 8 + n + en.begin;
                const mptr: ?[*]const u8 = if (mapped) |mp| (if (base + en.rows * en.cols * en.size <= fsize) mp + base else null) else null;
                gop.value_ptr[which] = .{ .fd = opened.?, .dfd = direct, .base = base, .row = en.cols * en.size, .rows = en.rows, .map = mptr };
            }
        }
        var hv = halves.iterator();
        while (hv.next()) |kv| {
            const w = kv.value_ptr[0] orelse return error.MissingEngramTable;
            const s = kv.value_ptr[1] orelse return error.MissingEngramTable;
            if (w.rows != s.rows) return error.BadEngramTable;
            try t.layers.put(gpa, kv.key_ptr.*, .{ .fd_w = w.fd, .base_w = w.base, .row_w = w.row, .fd_s = s.fd, .base_s = s.base, .row_s = s.row, .rows = w.rows, .fd_wd = w.dfd, .fd_sd = s.dfd, .map_w = w.map, .map_s = s.map });
        }
        if (want_mmap) {
            var mapped: usize = 0;
            var lv = t.layers.valueIterator();
            while (lv.next()) |tab| if (tab.isMapped()) {
                mapped += 1;
            };
            if (mapped > 0) std.log.info("dsv41: Engram RAM-mmap active on {d} layers (TF_DS_ENGRAM_MMAP=0 to disable)", .{mapped});
        }
        return t;
    }

    pub fn close(t: *Tables) void {
        for (t.mmaps.items) |mem| std.posix.munmap(mem);
        t.mmaps.deinit(t.gpa);
        for (t.fds.items) |fd| _ = std.c.close(fd);
        t.fds.deinit(t.gpa);
        t.layers.deinit(t.gpa);
        t.* = undefined;
    }
};

/// A 2-d header entry's rows, columns, element size and data begin (from the data region's start).
fn entry(v: std.json.Value) !struct { rows: u64, cols: usize, size: usize, begin: u64 } {
    if (v != .object) return error.BadSafetensors;
    const dt = v.object.get("dtype") orelse return error.BadSafetensors;
    const shape = v.object.get("shape") orelse return error.BadSafetensors;
    const offs = v.object.get("data_offsets") orelse return error.BadSafetensors;
    if (dt != .string or shape != .array or shape.array.items.len != 2 or offs != .array or offs.array.items.len != 2) return error.BadSafetensors;
    const one = [_][]const u8{ "F8_E4M3", "F8_E5M2", "F8_E8M0", "U8", "I8" };
    const two = [_][]const u8{ "BF16", "F16" };
    var size: usize = 0;
    for (one) |x| if (std.mem.eql(u8, dt.string, x)) {
        size = 1;
    };
    for (two) |x| if (std.mem.eql(u8, dt.string, x)) {
        size = 2;
    };
    if (std.mem.eql(u8, dt.string, "F32")) size = 4;
    if (size == 0) return error.UnsupportedDType;
    for ([_]std.json.Value{ shape.array.items[0], shape.array.items[1], offs.array.items[0] }) |x| if (x != .integer or x.integer < 0) return error.BadSafetensors;
    return .{ .rows = @intCast(shape.array.items[0].integer), .cols = @intCast(shape.array.items[1].integer), .size = size, .begin = @intCast(offs.array.items[0].integer) };
}

fn layerOf(name: []const u8) !u32 {
    // "layers.<id>.engram.embed.weight" (a "model." prefix allowed)
    const at = std.mem.indexOf(u8, name, "layers.") orelse return error.BadEngramTable;
    const rest = name[at + 7 ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return error.BadEngramTable;
    return std.fmt.parseInt(u32, rest[0..dot], 10);
}

/// The largest row a direct read takes: its span is at most three 4 KiB blocks (read_row_direct's bounce buffer).
pub const direct_row_max = 2 * dio.alignment;

/// A row through an O_DIRECT descriptor (read_row_direct): its aligned span into `bounce`, then the row copied out.
fn readDirect(fd: std.c.fd_t, bounce: []align(dio.alignment) u8, out: []u8, at: u64) !void {
    const f: dio.File = .{ .fd = fd, .direct = true };
    @memcpy(out, try f.read(bounce, at, out.len));
}

fn preadAll(fd: std.c.fd_t, out: []u8, at: u64) !void {
    var done: usize = 0;
    while (done < out.len) {
        const n = std.c.pread(fd, out.ptr + done, out.len - done, @intCast(at + done));
        if (n < 0) {
            if (std.c.errno(n) == .INTR) continue;
            return error.ReadFailed;
        }
        if (n == 0) return error.EndOfFile;
        done += @intCast(n);
    }
}

/// Reader threads that wait for a gather and share its rows by an atomic counter.
pub const Pool = struct {
    io: std.Io,
    threads: []std.Thread,
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    done_cond: std.Io.Condition = .init,
    gen: u64 = 0,
    stop: bool = false,
    job: ?*Job = null,
    /// Worker threads inside work() on the current job: gather() returns (and its job goes) only once they are out.
    active: usize = 0,

    const Job = struct {
        kind: enum { read, decode_mmap, decode_buf, decode_mmap_pair } = .read,
        t: Table = undefined,
        t1: Table = undefined,
        ids: []const i64 = &.{},
        ids1: []const i64 = &.{},
        n0: usize = 0,
        out_w: []u8 = &.{},
        out_s: []u8 = &.{},
        in_w: []const u8 = &.{},
        in_s: []const u8 = &.{},
        dst_bf16: []u16 = &.{},
        dst1: []u16 = &.{},
        count: usize = 0,
        row_w: usize = 0,
        row_s: usize = 0,
        chunk: usize = 1,
        next: std.atomic.Value(usize) = .init(0),
        finished: std.atomic.Value(usize) = .init(0),
        failed: std.atomic.Value(bool) = .init(false),
        direct: bool = false,
    };

    pub fn init(gpa: std.mem.Allocator, io: std.Io, n: usize) !*Pool {
        const p = try gpa.create(Pool);
        p.* = .{ .io = io, .threads = try gpa.alloc(std.Thread, n) };
        var started: usize = 0;
        errdefer {
            p.shutdown(started);
            gpa.free(p.threads);
            gpa.destroy(p);
        }
        for (p.threads) |*th| {
            th.* = try std.Thread.spawn(.{}, loop, .{p});
            started += 1;
        }
        return p;
    }

    fn shutdown(p: *Pool, n: usize) void {
        p.mutex.lockUncancelable(p.io);
        p.stop = true;
        p.cond.broadcast(p.io);
        p.mutex.unlock(p.io);
        for (p.threads[0..n]) |th| th.join();
    }

    pub fn deinit(p: *Pool, gpa: std.mem.Allocator) void {
        p.shutdown(p.threads.len);
        gpa.free(p.threads);
        gpa.destroy(p);
    }

    fn loop(p: *Pool) void {
        var seen: u64 = 0;
        while (true) {
            p.mutex.lockUncancelable(p.io);
            while (p.gen == seen and !p.stop) p.cond.waitUncancelable(p.io, &p.mutex);
            if (p.stop) {
                p.mutex.unlock(p.io);
                return;
            }
            seen = p.gen;
            const job = p.job;
            if (job != null) p.active += 1;
            p.mutex.unlock(p.io);
            if (job) |j| {
                p.work(j);
                p.mutex.lockUncancelable(p.io);
                p.active -= 1;
                p.done_cond.broadcast(p.io);
                p.mutex.unlock(p.io);
            }
        }
    }

    fn work(p: *Pool, j: *Job) void {
        switch (j.kind) {
            .read => {
                var bounce: [3 * dio.alignment]u8 align(dio.alignment) = undefined;
                while (true) {
                    const i = j.next.fetchAdd(1, .monotonic);
                    if (i >= j.count) return;
                    const raw = j.ids[i];
                    const ok = raw >= 0 and @as(u64, @intCast(raw)) < j.t.rows;
                    if (ok) {
                        const id: u64 = @intCast(raw);
                        const w = j.out_w[i * j.t.row_w ..][0..j.t.row_w];
                        const s = j.out_s[i * j.t.row_s ..][0..j.t.row_s];
                        if (j.direct and j.t.fd_wd >= 0) {
                            readDirect(j.t.fd_wd, &bounce, w, j.t.base_w + id * j.t.row_w) catch j.failed.store(true, .monotonic);
                        } else preadAll(j.t.fd_w, w, j.t.base_w + id * j.t.row_w) catch j.failed.store(true, .monotonic);
                        if (j.direct and j.t.fd_sd >= 0) {
                            readDirect(j.t.fd_sd, &bounce, s, j.t.base_s + id * j.t.row_s) catch j.failed.store(true, .monotonic);
                        } else preadAll(j.t.fd_s, s, j.t.base_s + id * j.t.row_s) catch j.failed.store(true, .monotonic);
                    } else j.failed.store(true, .monotonic);
                    if (j.finished.fetchAdd(1, .acq_rel) + 1 == j.count) {
                        p.mutex.lockUncancelable(p.io);
                        p.done_cond.broadcast(p.io);
                        p.mutex.unlock(p.io);
                    }
                }
            },
            .decode_mmap => {
                const mw = j.t.map_w.?;
                const ms = j.t.map_s.?;
                const rw = j.t.row_w;
                const rs = j.t.row_s;
                while (true) {
                    const lo = j.next.fetchAdd(j.chunk, .monotonic);
                    if (lo >= j.count) return;
                    const hi = @min(j.count, lo + j.chunk);
                    for (lo..hi) |i| {
                        const raw = j.ids[i];
                        if (raw < 0) {
                            j.failed.store(true, .monotonic);
                            continue;
                        }
                        const id: u64 = @intCast(raw);
                        if (id >= j.t.rows) {
                            j.failed.store(true, .monotonic);
                            continue;
                        }
                        engram.decodeRow(mw[id * rw ..][0..rw], ms[id * rs ..][0..rs], j.dst_bf16[i * rw ..][0..rw]);
                    }
                    if (j.finished.fetchAdd(hi - lo, .acq_rel) + (hi - lo) == j.count) {
                        p.mutex.lockUncancelable(p.io);
                        p.done_cond.broadcast(p.io);
                        p.mutex.unlock(p.io);
                    }
                }
            },
            .decode_mmap_pair => {
                while (true) {
                    const lo = j.next.fetchAdd(j.chunk, .monotonic);
                    if (lo >= j.count) return;
                    const hi = @min(j.count, lo + j.chunk);
                    for (lo..hi) |idx| {
                        const first = idx < j.n0;
                        const tab = if (first) j.t else j.t1;
                        const i = if (first) idx else idx - j.n0;
                        const raw = if (first) j.ids[i] else j.ids1[i];
                        if (raw < 0) {
                            j.failed.store(true, .monotonic);
                            continue;
                        }
                        const id: u64 = @intCast(raw);
                        if (id >= tab.rows) {
                            j.failed.store(true, .monotonic);
                            continue;
                        }
                        const dst = if (first) j.dst_bf16 else j.dst1;
                        engram.decodeRow(tab.map_w.?[id * tab.row_w ..][0..tab.row_w], tab.map_s.?[id * tab.row_s ..][0..tab.row_s], dst[i * tab.row_w ..][0..tab.row_w]);
                    }
                    if (j.finished.fetchAdd(hi - lo, .acq_rel) + (hi - lo) == j.count) {
                        p.mutex.lockUncancelable(p.io);
                        p.done_cond.broadcast(p.io);
                        p.mutex.unlock(p.io);
                    }
                }
            },
            .decode_buf => {
                const rw = j.row_w;
                const rs = j.row_s;
                while (true) {
                    const lo = j.next.fetchAdd(j.chunk, .monotonic);
                    if (lo >= j.count) return;
                    const hi = @min(j.count, lo + j.chunk);
                    for (lo..hi) |i| {
                        engram.decodeRow(j.in_w[i * rw ..][0..rw], j.in_s[i * rs ..][0..rs], j.dst_bf16[i * rw ..][0..rw]);
                    }
                    if (j.finished.fetchAdd(hi - lo, .acq_rel) + (hi - lo) == j.count) {
                        p.mutex.lockUncancelable(p.io);
                        p.done_cond.broadcast(p.io);
                        p.mutex.unlock(p.io);
                    }
                }
            },
        }
    }

    /// Rows `ids` of table `t` into out_w ([ids.len, row_w]) and out_s ([ids.len, row_s]); this thread reads too.
    pub fn gather(p: *Pool, t: Table, ids: []const i64, out_w: []u8, out_s: []u8) !void {
        if (t.isMapped()) return gatherMmap(t, ids, out_w, out_s);
        return p.run(t, ids, out_w, out_s, false);
    }

    /// gather through the tables' O_DIRECT descriptors (gather_rows2_direct_at), the buffered ones where there are none.
    pub fn gatherDirect(p: *Pool, t: Table, ids: []const i64, out_w: []u8, out_s: []u8) !void {
        if (t.isMapped()) return gatherMmap(t, ids, out_w, out_s);
        if (t.row_w > direct_row_max or t.row_s > direct_row_max) return error.RowTooWide;
        return p.run(t, ids, out_w, out_s, true);
    }

    /// Parallel FP8->BF16 decode directly from an mmap'd Engram table into `dst` ([ids.len * t.row_w] u16).
    /// Runs inline on the calling thread for small batches (ids.len < 64) to avoid wakeup overhead at C1.
    pub fn decodeMmap(p: *Pool, t: Table, ids: []const i64, dst: []u16) !void {
        const mw = t.map_w orelse return error.NotMapped;
        const ms = t.map_s orelse return error.NotMapped;
        if (dst.len != ids.len * t.row_w) return error.BadSize;
        if (ids.len == 0) return;
        if (ids.len < 64 or p.threads.len == 0) {
            for (ids, 0..) |raw, i| {
                if (raw < 0) return error.ReadFailed;
                const id: u64 = @intCast(raw);
                if (id >= t.rows) return error.ReadFailed;
                engram.decodeRow(mw[id * t.row_w ..][0..t.row_w], ms[id * t.row_s ..][0..t.row_s], dst[i * t.row_w ..][0..t.row_w]);
            }
            return;
        }
        var job: Job = .{
            .kind = .decode_mmap,
            .t = t,
            .ids = ids,
            .dst_bf16 = dst,
            .count = ids.len,
            .chunk = @max(8, ids.len / 32),
        };
        try p.dispatch(&job, @min(7, p.threads.len));
    }

    /// Both Engram layers in one pool wakeup: ids0+ids1 split across workers in a single dispatch
    /// (inline when the total is small), bit-identical to two decodeMmap calls.
    pub fn decodeMmapPair(p: *Pool, t0: Table, ids0: []const i64, dst0: []u16, t1: Table, ids1: []const i64, dst1: []u16) !void {
        if (t0.map_w == null or t0.map_s == null or t1.map_w == null or t1.map_s == null) return error.NotMapped;
        if (dst0.len != ids0.len * t0.row_w or dst1.len != ids1.len * t1.row_w) return error.BadSize;
        const total = ids0.len + ids1.len;
        if (total == 0) return;
        if (total <= 32 or p.threads.len == 0) {
            try p.decodeMmap(t0, ids0, dst0);
            try p.decodeMmap(t1, ids1, dst1);
            return;
        }
        var job: Job = .{
            .kind = .decode_mmap_pair,
            .t = t0,
            .t1 = t1,
            .ids = ids0,
            .ids1 = ids1,
            .n0 = ids0.len,
            .dst_bf16 = dst0,
            .dst1 = dst1,
            .count = total,
            .chunk = @max(8, total / 32),
        };
        try p.dispatch(&job, @min(7, p.threads.len));
    }

    /// Parallel FP8->BF16 decode from host buffers `w` and `s` into `dst` ([m * row_w] u16).
    pub fn decodeBuf(p: *Pool, w: []const u8, s: []const u8, dst: []u16, m: usize, row_w: usize, row_s: usize) !void {
        if (w.len != m * row_w or s.len != m * row_s or dst.len != m * row_w) return error.BadSize;
        if (m == 0) return;
        if (m < 64 or p.threads.len == 0) {
            for (0..m) |i| engram.decodeRow(w[i * row_w ..][0..row_w], s[i * row_s ..][0..row_s], dst[i * row_w ..][0..row_w]);
            return;
        }
        var job: Job = .{
            .kind = .decode_buf,
            .in_w = w,
            .in_s = s,
            .dst_bf16 = dst,
            .count = m,
            .row_w = row_w,
            .row_s = row_s,
            .chunk = @max(8, m / 32),
        };
        try p.dispatch(&job, @min(7, p.threads.len));
    }

    fn run(p: *Pool, t: Table, ids: []const i64, out_w: []u8, out_s: []u8, direct: bool) !void {
        if (out_w.len != ids.len * t.row_w or out_s.len != ids.len * t.row_s) return error.BadSize;
        if (ids.len == 0) return;
        var job: Job = .{ .kind = .read, .t = t, .ids = ids, .out_w = out_w, .out_s = out_s, .count = ids.len, .direct = direct };
        try p.dispatch(&job, p.threads.len);
    }

    fn dispatch(p: *Pool, job: *Job, wake: usize) !void {
        p.mutex.lockUncancelable(p.io);
        p.job = job;
        p.gen += 1;
        if (wake >= p.threads.len) {
            p.cond.broadcast(p.io);
        } else {
            for (0..wake) |_| p.cond.signal(p.io);
        }
        p.mutex.unlock(p.io);
        p.work(job);
        p.mutex.lockUncancelable(p.io);
        while (job.finished.load(.acquire) < job.count or p.active > 0) p.done_cond.waitUncancelable(p.io, &p.mutex);
        p.job = null;
        p.mutex.unlock(p.io);
        if (job.failed.load(.monotonic)) return error.ReadFailed;
    }
};

test "rows of a toy table by id, on the pool" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    // a [6, 4] weight table and its [6, 1] scales for layer 14
    const json = "{\"layers.14.engram.embed.weight\":{\"dtype\":\"U8\",\"shape\":[6,4],\"data_offsets\":[0,24]}," ++
        "\"layers.14.engram.embed.scale\":{\"dtype\":\"U8\",\"shape\":[6,1],\"data_offsets\":[24,30]}}";
    var file: std.ArrayList(u8) = .empty;
    defer file.deinit(a);
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, json.len, .little);
    try file.appendSlice(a, &len);
    try file.appendSlice(a, json);
    for (0..30) |i| try file.append(a, @intCast(i));
    try tmp.dir.writeFile(io, .{ .sub_path = "engram.safetensors", .data = file.items });
    const dir = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer a.free(dir);
    var t = try Tables.open(a, io, dir);
    defer t.close();
    const tab = t.layers.get(14).?;
    try std.testing.expectEqual(@as(usize, 4), tab.row_w);
    const pool = try Pool.init(a, io, 3);
    defer pool.deinit(a);
    var w: [3 * 4]u8 = undefined;
    var s: [3]u8 = undefined;
    try pool.gather(tab, &.{ 5, 0, 2 }, &w, &s);
    try std.testing.expectEqualSlices(u8, &.{ 20, 21, 22, 23, 0, 1, 2, 3, 8, 9, 10, 11 }, &w);
    try std.testing.expectEqualSlices(u8, &.{ 29, 24, 26 }, &s);
    // the O_DIRECT path (or the buffered one where the test's file system refuses it): the same bytes
    @memset(&w, 0);
    @memset(&s, 0);
    try pool.gatherDirect(tab, &.{ 5, 0, 2 }, &w, &s);
    try std.testing.expectEqualSlices(u8, &.{ 20, 21, 22, 23, 0, 1, 2, 3, 8, 9, 10, 11 }, &w);
    try std.testing.expectEqualSlices(u8, &.{ 29, 24, 26 }, &s);
    // the RAM-mmap path: bit-for-bit identical bytes
    var map_tab = tab;
    const raw_data = file.items[8 + json.len ..];
    map_tab.map_w = raw_data.ptr;
    map_tab.map_s = raw_data.ptr + 24;
    try std.testing.expect(map_tab.isMapped());
    @memset(&w, 0);
    @memset(&s, 0);
    try gatherMmap(map_tab, &.{ 5, 0, 2 }, &w, &s);
    try std.testing.expectEqualSlices(u8, &.{ 20, 21, 22, 23, 0, 1, 2, 3, 8, 9, 10, 11 }, &w);
    try std.testing.expectEqualSlices(u8, &.{ 29, 24, 26 }, &s);
    try std.testing.expectError(error.ReadFailed, gatherMmap(map_tab, &.{6}, w[0..4], s[0..1]));
    try std.testing.expectError(error.ReadFailed, pool.gather(tab, &.{6}, w[0..4], s[0..1]));
}

test "parallel pool decodeMmap and decodeBuf match serial decodeRow bit-for-bit" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const rows: usize = 32;
    const row_w: usize = 64;
    const row_s: usize = 2;
    const w_tbl = try a.alloc(u8, rows * row_w);
    defer a.free(w_tbl);
    const s_tbl = try a.alloc(u8, rows * row_s);
    defer a.free(s_tbl);
    for (w_tbl, 0..) |*b, i| b.* = @intCast((i * 53 + 17) & 0xff);
    for (s_tbl, 0..) |*b, i| b.* = @intCast(110 + (i % 30));
    const tab: Table = .{
        .fd_w = -1,
        .base_w = 0,
        .row_w = row_w,
        .fd_s = -1,
        .base_s = 0,
        .row_s = row_s,
        .rows = rows,
        .map_w = w_tbl.ptr,
        .map_s = s_tbl.ptr,
    };
    const pool = try Pool.init(a, io, 8);
    defer pool.deinit(a);

    // Test both below (16) and above (200) the 64-row parallel threshold
    for ([_]usize{ 16, 200 }) |m| {
        const ids = try a.alloc(i64, m);
        defer a.free(ids);
        for (ids, 0..) |*id, i| id.* = @intCast((i * 7 + 3) % rows);
        const ref = try a.alloc(u16, m * row_w);
        defer a.free(ref);
        const got_mmap = try a.alloc(u16, m * row_w);
        defer a.free(got_mmap);
        const got_buf = try a.alloc(u16, m * row_w);
        defer a.free(got_buf);
        const raw_w = try a.alloc(u8, m * row_w);
        defer a.free(raw_w);
        const raw_s = try a.alloc(u8, m * row_s);
        defer a.free(raw_s);
        try gatherMmap(tab, ids, raw_w, raw_s);
        for (0..m) |i| engram.decodeRow(raw_w[i * row_w ..][0..row_w], raw_s[i * row_s ..][0..row_s], ref[i * row_w ..][0..row_w]);
        try pool.decodeMmap(tab, ids, got_mmap);
        try pool.decodeBuf(raw_w, raw_s, got_buf, m, row_w, row_s);
        try std.testing.expectEqualSlices(u16, ref, got_mmap);
        try std.testing.expectEqualSlices(u16, ref, got_buf);
    }
    var bad_out: [64 * row_w]u16 = undefined;
    var bad_ids: [64]i64 = @splat(0);
    bad_ids[63] = @intCast(rows);
    try std.testing.expectError(error.ReadFailed, pool.decodeMmap(tab, &bad_ids, &bad_out));
}

test "decodeMmapPair matches two decodeMmap calls bit-for-bit, inline and pooled" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const rows: usize = 24;
    const row_w: usize = 64;
    const row_s: usize = 2;
    const w0 = try a.alloc(u8, rows * row_w);
    defer a.free(w0);
    const s0 = try a.alloc(u8, rows * row_s);
    defer a.free(s0);
    const w1 = try a.alloc(u8, rows * row_w);
    defer a.free(w1);
    const s1 = try a.alloc(u8, rows * row_s);
    defer a.free(s1);
    for (w0, 0..) |*b, i| b.* = @intCast((i * 31 + 7) & 0xff);
    for (w1, 0..) |*b, i| b.* = @intCast((i * 47 + 13) & 0xff);
    for (s0, 0..) |*b, i| b.* = @intCast(100 + (i % 40));
    for (s1, 0..) |*b, i| b.* = @intCast(120 + (i % 30));
    const t0: Table = .{ .fd_w = -1, .base_w = 0, .row_w = row_w, .fd_s = -1, .base_s = 0, .row_s = row_s, .rows = rows, .map_w = w0.ptr, .map_s = s0.ptr };
    const t1: Table = .{ .fd_w = -1, .base_w = 0, .row_w = row_w, .fd_s = -1, .base_s = 0, .row_s = row_s, .rows = rows, .map_w = w1.ptr, .map_s = s1.ptr };
    const pool = try Pool.init(a, io, 4);
    defer pool.deinit(a);
    // 8+8 (inline, total <= 32), 100+70 (pooled), 0+50 and 50+0 (empty side)
    for ([_][2]usize{ .{ 8, 8 }, .{ 100, 70 }, .{ 0, 50 }, .{ 50, 0 } }) |pair| {
        const m0, const m1 = pair;
        const ids0 = try a.alloc(i64, m0);
        defer a.free(ids0);
        const ids1 = try a.alloc(i64, m1);
        defer a.free(ids1);
        for (ids0, 0..) |*id, i| id.* = @intCast((i * 5 + 1) % rows);
        for (ids1, 0..) |*id, i| id.* = @intCast((i * 11 + 2) % rows);
        const ref0 = try a.alloc(u16, m0 * row_w);
        defer a.free(ref0);
        const ref1 = try a.alloc(u16, m1 * row_w);
        defer a.free(ref1);
        const got0 = try a.alloc(u16, m0 * row_w);
        defer a.free(got0);
        const got1 = try a.alloc(u16, m1 * row_w);
        defer a.free(got1);
        try pool.decodeMmap(t0, ids0, ref0);
        try pool.decodeMmap(t1, ids1, ref1);
        @memset(got0, 0);
        @memset(got1, 0);
        try pool.decodeMmapPair(t0, ids0, got0, t1, ids1, got1);
        try std.testing.expectEqualSlices(u16, ref0, got0);
        try std.testing.expectEqualSlices(u16, ref1, got1);
    }
    // a bad id in the second table fails the pair
    var dst: [40 * row_w]u16 = undefined;
    var ok_ids: [40]i64 = @splat(0);
    var bad_ids: [40]i64 = @splat(0);
    bad_ids[39] = @intCast(rows);
    try std.testing.expectError(error.ReadFailed, pool.decodeMmapPair(t0, &ok_ids, &dst, t1, &bad_ids, &dst));
}

test "shouldMmap meminfo parsing: totals, availability, and malformed lines" {
    const gib: u64 = 1024 * 1024;
    // a 494 GiB GB300 station with the Engram shards resident: auto-mmap thresholds met
    const big = parseMeminfoKiB(
        \\MemTotal:       517996544 kB
        \\MemFree:        104857600 kB
        \\MemAvailable:   300000000 kB
        \\Buffers:           123456 kB
        \\
    );
    try std.testing.expectEqual(@as(u64, 517996544), big.total_kib);
    try std.testing.expectEqual(@as(u64, 300000000), big.avail_kib);
    try std.testing.expect(big.total_kib >= 384 * gib and big.avail_kib >= 220 * gib);
    // a small host: below both thresholds, stays on O_DIRECT
    const small = parseMeminfoKiB("MemTotal: 33554432 kB\nMemAvailable: 16000000 kB\n");
    try std.testing.expectEqual(@as(u64, 33554432), small.total_kib);
    try std.testing.expect(!(small.total_kib >= 384 * gib and small.avail_kib >= 220 * gib));
    // big total but little available (cache crowded out): no auto-mmap
    const busy = parseMeminfoKiB("MemTotal: 517996544 kB\nMemAvailable: 100000000 kB\n");
    try std.testing.expect(!(busy.total_kib >= 384 * gib and busy.avail_kib >= 220 * gib));
    // missing lines, junk values and look-alike keys parse as 0 / are ignored
    const junk = parseMeminfoKiB("MemTotalFoo: 999 kB\nMemAvailable: nope kB\nSwapTotal: 5 kB\n");
    try std.testing.expectEqual(@as(u64, 0), junk.total_kib);
    try std.testing.expectEqual(@as(u64, 0), junk.avail_kib);
    const empty = parseMeminfoKiB("");
    try std.testing.expectEqual(@as(u64, 0), empty.total_kib);
    try std.testing.expectEqual(@as(u64, 0), empty.avail_kib);
    // tabs, no unit suffix, and a final line without a newline
    const odd = parseMeminfoKiB("MemTotal:\t402653184\nMemAvailable:   230686720 kB");
    try std.testing.expectEqual(@as(u64, 402653184), odd.total_kib);
    try std.testing.expectEqual(@as(u64, 230686720), odd.avail_kib);
    try std.testing.expect(odd.total_kib >= 384 * gib and odd.avail_kib >= 220 * gib);
}
