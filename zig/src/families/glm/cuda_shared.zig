//! GLM-5.3-Flash's shared windows: several streams' verify windows or whole prompts in one forward, chains per segment.

const std = @import("std");
const cuda = @import("cuda");
const fw = @import("cuda_forward.zig");
const weights = @import("cuda_weights.zig");
const kda = cuda.kda;
const latent = @import("cuda_latent.zig");
const kda_block = @import("cuda_kda_block.zig");
const dsa_block = @import("cuda_dsa_block.zig");
const glue = @import("cuda_glue.zig");
const projection = @import("cuda_proj.zig");

/// Checks a shared window's segments (a prompt buffer's: whole prompts) against its `rows` rows; each holds its own.
pub fn begin(r: fw.Rank, rows: usize, stream: cuda.Stream) !void {
    const most: usize = if (r.b.prefill) fw.prefill_rows else fw.window_rows;
    if (r.b.prefill and r.segs.len > @import("cuda_state.zig").prompt_heads) return error.BadWindow;
    var at: usize = 0;
    for (r.segs) |g| {
        if (g.row0 != at or g.rows == 0 or g.rows > most) return error.BadWindow;
        try g.st.ready(stream, g.rows);
        at += g.rows;
    }
    if (at != rows) return error.BadWindow;
    for (r.segs) |g| {
        g.st.pending = g.rows;
        g.st.prompt = r.b.prefill;
    }
}

/// Forward.finish's head on a prompt buffer: each segment's last final-norm row, logits row k for segment k.
pub fn heads(f: *const fw.Forward, r: fw.Rank) !void {
    const D = r.w.config.hidden;
    const b = r.b;
    for (r.segs, 0..) |g, k| try f.d.check(f.d.api.cuMemcpyDtoDAsync_v2(b.normed + k * D * 2, b.fnormed + (g.row0 + g.rows - 1) * D * 2, D * 2, f.stream.handle), "cuMemcpyDtoDAsync");
    try projection.matmul(f.set(), f.stream, r.w.head, b.normed, D, b.logits, b.kda.mm_part, r.segs.len, r.w.share.vocab.len(), D, false);
}

fn batchSegsEnabled() bool {
    const v = std.c.getenv("TF_GLM_BATCH_SEGS") orelse return true;
    return !std.mem.eql(u8, std.mem.span(v), "0");
}

fn batchSegsStats(segs: []const fw.Seg, total_rows: usize) ?usize {
    if (segs.len < 2 or segs.len > 16 or total_rows > 64) return null;
    var at: usize = 0;
    var max_r: usize = 0;
    for (segs) |g| {
        if (g.rows == 0 or g.row0 != at) return null;
        at += g.rows;
        max_r = @max(max_r, g.rows);
    }
    return if (at == total_rows) max_r else null;
}

/// Forward.mixer on a shared window: all rows' projections, each segment's chain or attention, o_proj (null: pieced).
pub fn mixer(f: *const fw.Forward, r: fw.Rank, l: weights.Layer, li: usize, di: usize, rows: usize, out: ?u64) !void {
    const c = &r.w.config;
    const b = r.b;
    switch (l.mixer) {
        .kda => |k| {
            const n = k.heads * kda.dk;
            const w = k.matWidth(); // TF_GLM_KDA_PAD: the projection rows carry the padded width
            var s = b.kda;
            s.p = b.kproj;
            try kda_block.project(f.set(), f.stream, k, s, b.normed, c.hidden, rows);
            if (f.prefetch()) |p| try p.fork(f.stream, l.index, .o); // TF_GLM_L2PF: o read into L2 while the chains run
            if (!b.prefill and f.kda_wide and batchSegsEnabled()) if (batchSegsStats(r.segs, rows)) |max_r| if (max_r <= 8) {
                var psegs: kda.PrepSegs16 = .{};
                var ssegs: kda.StepSegs16 = .{};
                for (r.segs, 0..) |g, i| {
                    const st = g.st;
                    const cur = st.cur[li];
                    const dst_p = st.proj + li * st.proj_layer * 2;
                    const conv = st.conv + li * 3 * st.conv_c * 2;
                    const kv = li * fw.window_rows * st.heads * kda.dk;
                    const sk = st.save_k + kv * 4;
                    const sv = st.save_v + kv * 2;
                    const sg = st.save_g + kv * 4;
                    const sb = st.save_b + li * fw.window_rows * st.heads * 4;
                    psegs.s[i] = .{ .p = dst_p, .cs = conv, .k_save = sk, .v_save = sv, .g_save = sg, .b_save = sb, .row0 = @intCast(g.row0), .rows = @intCast(g.rows) };
                    ssegs.s[i] = .{ .state_in = st.recAt(cur, li), .state_out = st.recAt(1 - cur, li), .k_save = sk, .v_save = sv, .g_save = sg, .b_save = sb, .row0 = @intCast(g.row0), .rows = @intCast(g.rows) };
                }
                const fa = 3 * n;
                const ch: kda.Chain = .{
                    .p = b.kproj,
                    .p_stride = w,
                    .b_off = fa + 2 * kda.dk,
                    .a = s.ka,
                    .a_stride = n,
                    .g = s.kg,
                    .g_stride = n,
                    .conv_state = 0,
                    .conv_w = k.conv_w,
                    .state_in = 0,
                    .a_log = k.a_log,
                    .dt_bias = k.dt_bias,
                    .norm_w = k.norm_w,
                    .eps = k.eps,
                    .lower = k.lower,
                    .heads = k.heads,
                };
                if (try kda.chainSegs16(&f.m.kda, f.stream, ch, r.segs.len, rows, max_r, psegs, ssegs, s.saves.out, s.wide)) {
                    if (out) |o| try kda_block.fill(f.set(), f.stream, k, s, 0, rows, o);
                    return;
                }
            };
            for (r.segs) |g| {
                const st = g.st;
                const cur = st.cur[li];
                var v = s;
                v.ka += g.row0 * n * 2;
                v.kg += g.row0 * n * 2;
                v.saves.out += g.row0 * n * 2;
                v.saves.state_out = st.recAt(1 - cur, li);
                const conv = st.conv + li * 3 * st.conv_c * 2;
                if (b.prefill) { // a whole prompt: its rows in place, the layer committed now (as Forward.mixer)
                    v.p = b.kproj + g.row0 * w * 2;
                    try kda_block.chainRows(&f.m.kda, f.stream, k, v, g.rows, conv, st.recAt(cur, li), false);
                    try glue.convShift(f.set(), f.stream, conv, v.p, g.rows, g.rows * w, w, 1, 3 * n);
                    st.cur[li] = 1 - cur;
                    continue;
                }
                v.p = st.proj + li * st.proj_layer * 2; // the window's rows stay with the layer until its commit
                try f.d.check(f.d.api.cuMemcpyDtoDAsync_v2(v.p, b.kproj + g.row0 * w * 2, g.rows * w * 2, f.stream.handle), "cuMemcpyDtoDAsync");
                const kv = li * fw.window_rows * st.heads * kda.dk;
                v.saves.k = st.save_k + kv * 4;
                v.saves.v = st.save_v + kv * 2;
                v.saves.g = st.save_g + kv * 4;
                v.saves.b = st.save_b + li * fw.window_rows * st.heads * 4;
                try kda_block.chainRows(&f.m.kda, f.stream, k, v, g.rows, conv, st.recAt(cur, li), f.kda_wide);
            }
            if (out) |o| try kda_block.fill(f.set(), f.stream, k, s, 0, rows, o);
        },
        .mla => |a| try attention(f, r, a, rows, out, false, di),
    }
}

/// Shared MLA projections with each segment using its own target or MTP cache.
pub fn attention(f: *const fw.Forward, r: fw.Rank, a: dsa_block.Layer, rows: usize, out: ?u64, mtp: bool, di: usize) !void {
    const b = r.b;
    var sparse_any = false;
    for (r.segs) |g| {
        const pos = if (mtp) g.st.mtp_len else g.st.pos;
        sparse_any = sparse_any or dsa_block.sparseRows(a, pos, g.rows);
    }
    try dsa_block.prepare(f.set(), f.stream, a, b.dsa, b.normed, r.w.config.hidden, rows, sparse_any);
    const dk: dsa_block.Kernels = .{ .set = f.set(), .ops = f.m.ops() };
    var can_batch_dense = !sparse_any and a.rope == 0 and a.row() == 512 and batchSegsEnabled() and batchSegsStats(r.segs, rows) != null and rows <= b.part_rows;
    var max_nch: usize = 0;
    if (can_batch_dense) {
        for (r.segs) |g| {
            const pos = if (mtp) g.st.mtp_len else g.st.pos;
            const caches = if (mtp) g.st.mtp_caches else g.st.caches[di];
            if (pos + g.rows > a.dense_limit or caches.ls != 0 or caches.pks != 0) {
                can_batch_dense = false;
                break;
            }
            max_nch = @max(max_nch, @min(latent.chunksFor(pos + g.rows), b.nch));
        }
    }
    if (can_batch_dense and max_nch > 0) {
        const kw_rows = a.index.d + a.index.heads;
        var asegs: latent.AttnSegs16 = .{};
        for (r.segs, 0..) |g, i| {
            const pos_dev = if (mtp) g.st.mtp_pos_dev else g.st.pos_dev;
            const caches = if (mtp) g.st.mtp_caches else g.st.caches[di];
            asegs.s[i] = .{ .lc = caches.lc, .pos = pos_dev, .pt = caches.pt, .pstep = @intCast(caches.ps) };
            for (0..g.rows) |rr| {
                asegs.row_seg[g.row0 + rr] = @intCast(i);
                asegs.row_off[g.row0 + rr] = @intCast(rr);
            }
        }
        try latent.latentWriteSegs16(f.set(), f.stream, b.dsa.lat, a.row(), asegs, rows, a.row());
        if (a.index.own) {
            for (r.segs) |g| {
                const pos_dev = if (mtp) g.st.mtp_pos_dev else g.st.pos_dev;
                const caches = if (mtp) g.st.mtp_caches else g.st.caches[di];
                var v = b.dsa;
                v.dp += g.row0 * (a.q_lora + a.row()) * 2;
                v.lat += g.row0 * a.row() * 2;
                v.ikr += g.row0 * kw_rows * 2;
                v.igr += g.row0 * a.index.d * 4;
                try dsa_block.writeIndexKeys(dk, f.stream, a, caches, v, g.rows, pos_dev);
            }
        }
        try latent.attentionSegs16(f.set(), f.stream, b.dsa.qa, asegs, b.dsa.partials, b.dsa.ol, b.dsa.dummy, rows, a.heads, a.row(), max_nch, a.scale());
    } else {
        for (r.segs) |g| {
            const pos = if (mtp) g.st.mtp_len else g.st.pos;
            const pos_dev = if (mtp) g.st.mtp_pos_dev else g.st.pos_dev;
            const caches = if (mtp) g.st.mtp_caches else g.st.caches[di];
            const nch = @min(latent.chunksFor(pos + g.rows), b.nch);
            try dsa_block.attend(dk, f.stream, a, caches, b.dsa, g.row0, g.rows, pos_dev, pos, nch, b.part_rows);
        }
    }
    try latent.expandV(f.set(), f.stream, b.dsa.ol, a.wv, b.dsa.vn, rows, a.heads, a.dv, a.lw);
    if (out) |o| try dsa_block.fill(f.set(), f.stream, a, b.dsa, 0, rows, o);
}
