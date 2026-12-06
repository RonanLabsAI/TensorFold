//! cuBLAS (not Lt) by dlopen, for the fp32 GEMMs the served build runs through torch.matmul: the MoE gate's logits and
//! the indexer's weights of prompt chunks, the DSpark confidence head. torch calls cublasSgemm_v2 on one handle with
//! CUBLAS_DEFAULT_MATH and a 32 MiB workspace (the recording's cuBLAS log); the same call on the same library picks the
//! same algorithm.
const std = @import("std");
const cuda = @import("cuda");

pub const Status = c_int;
pub const Handle = ?*opaque {};
pub const Op = enum(c_int) { n = 0, t = 1 };
pub const default_math: c_int = 0;

pub const Error = error{ LibraryUnavailable, MissingSymbol, CublasFailed };

const S = Status;
const D = u64;

pub const Api = struct {
    cublasCreate_v2: *const fn (*Handle) callconv(.c) S,
    cublasDestroy_v2: *const fn (Handle) callconv(.c) S,
    cublasSetStream_v2: *const fn (Handle, cuda.abi.Stream) callconv(.c) S,
    cublasSetWorkspace_v2: *const fn (Handle, D, usize) callconv(.c) S,
    cublasSetMathMode: *const fn (Handle, c_int) callconv(.c) S,
    cublasSetAtomicsMode: *const fn (Handle, c_int) callconv(.c) S,
    cublasSgemm_v2: *const fn (Handle, Op, Op, c_int, c_int, c_int, *const f32, D, c_int, D, c_int, *const f32, D, c_int) callconv(.c) S,
    cublasGemmEx: *const fn (Handle, Op, Op, c_int, c_int, c_int, *const anyopaque, D, c_int, c_int, D, c_int, c_int, *const anyopaque, D, c_int, c_int, c_int, c_int) callconv(.c) S,
    cublasGemmStridedBatchedEx: *const fn (Handle, Op, Op, c_int, c_int, c_int, *const anyopaque, D, c_int, c_int, i64, D, c_int, c_int, i64, *const anyopaque, D, c_int, c_int, i64, c_int, c_int, c_int) callconv(.c) S,
};

pub const LtHandle = ?*opaque {};
pub const LtMatmulDesc = ?*opaque {};
pub const LtMatrixLayout = ?*opaque {};
pub const LtPreference = ?*opaque {};

pub const LtAlgo = extern struct {
    data: [8]u64 = @splat(0),
};

pub const LtHeuristicResult = extern struct {
    algo: LtAlgo = .{},
    workspace_size: usize = 0,
    state: Status = 0,
    waves_count: f32 = 0,
    reserved: [4]c_int = @splat(0),
};

const lt_desc_transa: c_int = 3;
const lt_desc_transb: c_int = 4;
const lt_desc_a_scale_pointer: c_int = 17;
const lt_desc_b_scale_pointer: c_int = 18;
const lt_desc_a_scale_mode: c_int = 31;
const lt_desc_b_scale_mode: c_int = 32;
const lt_scale_vec32_ue8m0: c_int = 2;
const lt_layout_batch_count: c_int = 5;
const lt_layout_strided_batch_offset: c_int = 6;
const lt_pref_max_workspace_bytes: c_int = 1;
const lt_pref_reduction_scheme_mask: c_int = 3;
const lt_algo_splitk_num: c_int = 2;
const lt_algo_reduction_scheme: c_int = 3;
const lt_red_none: u32 = 0;
const lt_red_compute_type: u32 = 2;
const compute_32f: c_int = 68;
const cuda_r_32f: c_int = 0;
const cuda_r_16bf: c_int = 14;
const cuda_r_8f_e4m3: c_int = 28;

pub const LtApi = struct {
    cublasLtCreate: *const fn (*LtHandle) callconv(.c) S,
    cublasLtDestroy: *const fn (LtHandle) callconv(.c) S,
    cublasLtMatmulDescCreate: *const fn (*LtMatmulDesc, c_int, c_int) callconv(.c) S,
    cublasLtMatmulDescDestroy: *const fn (LtMatmulDesc) callconv(.c) S,
    cublasLtMatmulDescSetAttribute: *const fn (LtMatmulDesc, c_int, *const anyopaque, usize) callconv(.c) S,
    cublasLtMatrixLayoutCreate: *const fn (*LtMatrixLayout, c_int, u64, u64, i64) callconv(.c) S,
    cublasLtMatrixLayoutDestroy: *const fn (LtMatrixLayout) callconv(.c) S,
    cublasLtMatrixLayoutSetAttribute: *const fn (LtMatrixLayout, c_int, *const anyopaque, usize) callconv(.c) S,
    cublasLtMatmulPreferenceCreate: *const fn (*LtPreference) callconv(.c) S,
    cublasLtMatmulPreferenceDestroy: *const fn (LtPreference) callconv(.c) S,
    cublasLtMatmulPreferenceSetAttribute: *const fn (LtPreference, c_int, *const anyopaque, usize) callconv(.c) S,
    cublasLtMatmulAlgoGetHeuristic: *const fn (LtHandle, LtMatmulDesc, LtMatrixLayout, LtMatrixLayout, LtMatrixLayout, LtMatrixLayout, LtPreference, c_int, [*]LtHeuristicResult, *c_int) callconv(.c) S,
    cublasLtMatmulAlgoCheck: *const fn (LtHandle, LtMatmulDesc, LtMatrixLayout, LtMatrixLayout, LtMatrixLayout, LtMatrixLayout, *const LtAlgo, *LtHeuristicResult) callconv(.c) S,
    cublasLtMatmulAlgoConfigGetAttribute: *const fn (*const LtAlgo, c_int, *anyopaque, usize, *usize) callconv(.c) S,
    cublasLtMatmulAlgoConfigSetAttribute: *const fn (*LtAlgo, c_int, *const anyopaque, usize) callconv(.c) S,
    cublasLtMatmul: *const fn (LtHandle, LtMatmulDesc, *const anyopaque, D, LtMatrixLayout, D, LtMatrixLayout, *const anyopaque, D, LtMatrixLayout, D, LtMatrixLayout, *const LtAlgo, D, usize, cuda.abi.Stream) callconv(.c) S,
};

const max_groups = 8;

pub const Mxfp8GroupMeta = extern struct {
    k: [max_groups]i32,
    n: [max_groups]i32,
    m: [max_groups]i32,
    ldo: [max_groups]i32,
    w: [max_groups]D,
    x: [max_groups]D,
    out: [max_groups]D,
    ws: [max_groups]D,
    xs: [max_groups]D,
};

const GroupedLayoutCreate = *const fn (*LtMatrixLayout, c_int, c_int, D, D, D) callconv(.c) S;

const LtKey = struct {
    m: u32,
    n: u32,
    k: u32,
    ldx: u32,
    ldo: u32,
    batch: u32,
    sx: i64,
    sw: i64,
    so: i64,
    out_f32: bool,
    w_scale: D = 0,
    x_scale: D = 0,
    group_meta: D = 0,
};

const LtPlan = struct {
    op_desc: LtMatmulDesc,
    a_desc: LtMatrixLayout,
    b_desc: LtMatrixLayout,
    c_desc: LtMatrixLayout,
    algo: LtAlgo,
    ws_needed: usize,
};

/// Heap-owned cublasLt handle + deterministic tcgen05 plan cache (zero stream-K, zero atomics).
const LtState = struct {
    lib: std.DynLib,
    api: LtApi,
    grouped_layout_create: ?GroupedLayoutCreate,
    handle: LtHandle = null,
    stream: cuda.abi.Stream,
    workspace: D,
    ws_bytes: usize,
    plans: std.AutoHashMapUnmanaged(LtKey, LtPlan) = .empty,

    fn open(stream: cuda.Stream, workspace: D, ws_bytes: usize) ?*LtState {
        var lib = std.DynLib.open("libcublasLt.so.13") catch std.DynLib.open("libcublasLt.so") catch {
            std.log.warn("cublasLt: dlopen failed", .{});
            return null;
        };
        var api: LtApi = undefined;
        const info = @typeInfo(LtApi).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            @field(api, name) = lib.lookup(T, name) orelse {
                std.log.warn("cublasLt: missing symbol {s}", .{name});
                lib.close();
                return null;
            };
        }
        const st = std.heap.page_allocator.create(LtState) catch {
            lib.close();
            return null;
        };
        st.* = .{
            .lib = lib,
            .api = api,
            .grouped_layout_create = lib.lookup(GroupedLayoutCreate, "cublasLtGroupedMatrixLayoutCreate"),
            .handle = null,
            .stream = stream.handle,
            .workspace = workspace,
            .ws_bytes = ws_bytes,
            .plans = .empty,
        };
        const rc = api.cublasLtCreate(&st.handle);
        if (rc != 0) {
            std.log.warn("cublasLt: cublasLtCreate failed rc={d}", .{rc});
            lib.close();
            std.heap.page_allocator.destroy(st);
            return null;
        }
        std.log.info("cublasLt: deterministic tcgen05 handle opened (ws={d} MiB)", .{ws_bytes >> 20});
        return st;
    }

    fn close(st: *LtState) void {
        var it = st.plans.valueIterator();
        while (it.next()) |p| {
            _ = st.api.cublasLtMatrixLayoutDestroy(p.c_desc);
            _ = st.api.cublasLtMatrixLayoutDestroy(p.b_desc);
            _ = st.api.cublasLtMatrixLayoutDestroy(p.a_desc);
            _ = st.api.cublasLtMatmulDescDestroy(p.op_desc);
        }
        st.plans.deinit(std.heap.page_allocator);
        _ = st.api.cublasLtDestroy(st.handle);
        st.lib.close();
        std.heap.page_allocator.destroy(st);
    }

    fn getOrBuildPlan(st: *LtState, key: LtKey) ?*const LtPlan {
        if (st.plans.getPtr(key)) |p| return p;
        const api = st.api;
        var op_desc: LtMatmulDesc = null;
        if (api.cublasLtMatmulDescCreate(&op_desc, compute_32f, cuda_r_32f) != 0) return null;
        var cached = false;
        defer if (!cached) {
            _ = api.cublasLtMatmulDescDestroy(op_desc);
        };
        const ta: c_int = @backingInt(Op.t);
        const tb: c_int = @backingInt(Op.n);
        if (api.cublasLtMatmulDescSetAttribute(op_desc, lt_desc_transa, &ta, @sizeOf(c_int)) != 0) return null;
        if (api.cublasLtMatmulDescSetAttribute(op_desc, lt_desc_transb, &tb, @sizeOf(c_int)) != 0) return null;

        const in_type: c_int = if (key.w_scale != 0) cuda_r_8f_e4m3 else cuda_r_16bf;
        if (key.w_scale != 0) {
            if (api.cublasLtMatmulDescSetAttribute(op_desc, lt_desc_a_scale_mode, &lt_scale_vec32_ue8m0, @sizeOf(c_int)) != 0) return null;
            if (api.cublasLtMatmulDescSetAttribute(op_desc, lt_desc_b_scale_mode, &lt_scale_vec32_ue8m0, @sizeOf(c_int)) != 0) return null;
            if (api.cublasLtMatmulDescSetAttribute(op_desc, lt_desc_a_scale_pointer, &key.w_scale, @sizeOf(D)) != 0) return null;
            if (api.cublasLtMatmulDescSetAttribute(op_desc, lt_desc_b_scale_pointer, &key.x_scale, @sizeOf(D)) != 0) return null;
        }
        const c_type: c_int = if (key.out_f32) cuda_r_32f else cuda_r_16bf;
        var a_desc: LtMatrixLayout = null;
        var b_desc: LtMatrixLayout = null;
        var c_desc: LtMatrixLayout = null;
        defer if (!cached) {
            if (c_desc != null) _ = api.cublasLtMatrixLayoutDestroy(c_desc);
            if (b_desc != null) _ = api.cublasLtMatrixLayoutDestroy(b_desc);
            if (a_desc != null) _ = api.cublasLtMatrixLayoutDestroy(a_desc);
        };

        if (key.group_meta != 0) {
            const create = st.grouped_layout_create orelse return null;
            const count: c_int = @intCast(key.batch);
            const base = key.group_meta;
            const k = base + @offsetOf(Mxfp8GroupMeta, "k");
            const n = base + @offsetOf(Mxfp8GroupMeta, "n");
            const m = base + @offsetOf(Mxfp8GroupMeta, "m");
            if (create(&a_desc, in_type, count, k, n, k) != 0) return null;
            if (create(&b_desc, in_type, count, k, m, k) != 0) return null;
            if (create(&c_desc, c_type, count, n, m, base + @offsetOf(Mxfp8GroupMeta, "ldo")) != 0) return null;
        } else {
            if (api.cublasLtMatrixLayoutCreate(&a_desc, in_type, key.k, key.n, key.k) != 0) return null;
            if (api.cublasLtMatrixLayoutCreate(&b_desc, in_type, key.k, key.m, key.ldx) != 0) return null;
            if (api.cublasLtMatrixLayoutCreate(&c_desc, c_type, key.n, key.m, key.ldo) != 0) return null;
        }

        if (key.batch > 1 and key.group_meta == 0) {
            const bc: i32 = @intCast(key.batch);
            if (api.cublasLtMatrixLayoutSetAttribute(a_desc, lt_layout_batch_count, &bc, @sizeOf(i32)) != 0) return null;
            if (api.cublasLtMatrixLayoutSetAttribute(a_desc, lt_layout_strided_batch_offset, &key.sw, @sizeOf(i64)) != 0) return null;
            if (api.cublasLtMatrixLayoutSetAttribute(b_desc, lt_layout_batch_count, &bc, @sizeOf(i32)) != 0) return null;
            if (api.cublasLtMatrixLayoutSetAttribute(b_desc, lt_layout_strided_batch_offset, &key.sx, @sizeOf(i64)) != 0) return null;
            if (api.cublasLtMatrixLayoutSetAttribute(c_desc, lt_layout_batch_count, &bc, @sizeOf(i32)) != 0) return null;
            if (api.cublasLtMatrixLayoutSetAttribute(c_desc, lt_layout_strided_batch_offset, &key.so, @sizeOf(i64)) != 0) return null;
        }

        // Deterministic sm_103a tcgen05 selection:
        // - Narrow-N, wide-K decode shapes (N < 2048, K >= 4096, M <= 128, batch == 1):
        //   pin SPLITK_NUM = 4 + REDUCTION_SCHEME_COMPUTE_TYPE (bit-exact & row-invariant across M=1..128, ~6 us).
        // - All other shapes (wide-N, strided-batched, or prefill M > 128):
        //   require SPLITK_NUM <= 1 + REDUCTION_SCHEME_NONE (zero atomics, zero stream-K, bit-exact & row-invariant).
        const use_fixed_sk4 = key.batch == 1 and key.m <= 128 and
            ((key.n < 2048 and key.k >= 4096) or (key.w_scale == 0 and key.k >= 8192));
        var pref: LtPreference = null;
        if (api.cublasLtMatmulPreferenceCreate(&pref) != 0) return null;
        defer _ = api.cublasLtMatmulPreferenceDestroy(pref);
        if (api.cublasLtMatmulPreferenceSetAttribute(pref, lt_pref_max_workspace_bytes, &st.ws_bytes, @sizeOf(usize)) != 0) return null;
        var red_mask: u32 = if (use_fixed_sk4) lt_red_compute_type else lt_red_none;
        if (api.cublasLtMatmulPreferenceSetAttribute(pref, lt_pref_reduction_scheme_mask, &red_mask, @sizeOf(u32)) != 0) return null;

        var results: [32]LtHeuristicResult = undefined;
        var returned: c_int = 0;
        if (api.cublasLtMatmulAlgoGetHeuristic(st.handle, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 32, &results, &returned) != 0) {
            returned = 0;
        }
        const n_ret: usize = @intCast(@max(returned, 0));

        var chosen: ?LtAlgo = null;
        var ws_needed: usize = 0;
        if (use_fixed_sk4) {
            const force_sk: i32 = 4;
            const force_red: u32 = lt_red_compute_type;
            for (results[0..n_ret]) |r| {
                if (r.state != 0) continue;
                var algo = r.algo;
                if (api.cublasLtMatmulAlgoConfigSetAttribute(&algo, lt_algo_splitk_num, &force_sk, @sizeOf(i32)) != 0) continue;
                if (api.cublasLtMatmulAlgoConfigSetAttribute(&algo, lt_algo_reduction_scheme, &force_red, @sizeOf(u32)) != 0) continue;
                var chk: LtHeuristicResult = .{};
                if (api.cublasLtMatmulAlgoCheck(st.handle, op_desc, a_desc, b_desc, c_desc, c_desc, &algo, &chk) == 0 and chk.workspace_size <= st.ws_bytes) {
                    chosen = algo;
                    ws_needed = chk.workspace_size;
                    break;
                }
            }
        }
        if (chosen == null) {
            // Query NONE explicitly if fixed_sk4 failed to match
            if (use_fixed_sk4) {
                red_mask = lt_red_none;
                _ = api.cublasLtMatmulPreferenceSetAttribute(pref, lt_pref_reduction_scheme_mask, &red_mask, @sizeOf(u32));
                returned = 0;
                _ = api.cublasLtMatmulAlgoGetHeuristic(st.handle, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 32, &results, &returned);
            }
            const n2: usize = @intCast(@max(returned, 0));
            for (results[0..n2]) |r| {
                if (r.state != 0 or r.workspace_size > st.ws_bytes) continue;
                var sk: i32 = 0;
                var red: u32 = 0;
                var wr: usize = 0;
                if (api.cublasLtMatmulAlgoConfigGetAttribute(&r.algo, lt_algo_splitk_num, &sk, @sizeOf(i32), &wr) != 0) continue;
                if (api.cublasLtMatmulAlgoConfigGetAttribute(&r.algo, lt_algo_reduction_scheme, &red, @sizeOf(u32), &wr) != 0) continue;
                if (sk <= 1 and red == lt_red_none) {
                    chosen = r.algo;
                    ws_needed = r.workspace_size;
                    break;
                }
            }
        }
        const algo = chosen orelse return null;
        const gop = st.plans.getOrPut(std.heap.page_allocator, key) catch return null;
        gop.value_ptr.* = .{
            .op_desc = op_desc,
            .a_desc = a_desc,
            .b_desc = b_desc,
            .c_desc = c_desc,
            .algo = algo,
            .ws_needed = ws_needed,
        };
        cached = true;
        return gop.value_ptr;
    }

    fn run(st: *LtState, key: LtKey, w: D, x: D, out: D) ?Status {
        const plan = st.getOrBuildPlan(key) orelse return null;
        return st.runPlan(plan, w, x, out);
    }

    fn runPlan(st: *const LtState, plan: *const LtPlan, w: D, x: D, out: D) Status {
        const one: f32 = 1;
        const zero: f32 = 0;
        const ws_ptr: D = if (plan.ws_needed > 0) st.workspace else 0;
        const ws_sz: usize = if (plan.ws_needed > 0) st.ws_bytes else 0;
        return st.api.cublasLtMatmul(
            st.handle,
            plan.op_desc,
            &one,
            w,
            plan.a_desc,
            x,
            plan.b_desc,
            &zero,
            out,
            plan.c_desc,
            out,
            plan.c_desc,
            &plan.algo,
            ws_ptr,
            ws_sz,
            st.stream,
        );
    }
};

/// One handle bound to a stream, with torch's workspace size and math mode, plus optional deterministic cublasLt cache.
pub const Blas = struct {
    lib: std.DynLib,
    api: Api,
    handle: Handle = null,
    lt: ?*LtState = null,
    mxfp8_input: ?*Mxfp8Input = null,

    /// Optional, call-scoped reuse of one immutable BF16 input in the same stream.
    pub const Mxfp8Input = struct {
        x: D = 0,
        q: D = 0,
        xs: D = 0,
        ldx: i64 = 0,
        k: usize = 0,
        rows: usize = 0,
    };

    /// torch's default cuBLAS workspace on this GPU (the recorded cublasSetWorkspace_v2 size).
    pub const workspace_bytes: usize = 32 << 20;
    /// Compact workspace for side-stream cuBLAS handles (e.g., shared expert on rd.par).
    pub const side_workspace_bytes: usize = 4 << 20;

    pub fn open(stream: cuda.Stream, workspace: u64) Error!Blas {
        return openSized(stream, workspace, workspace_bytes);
    }

    pub fn openSized(stream: cuda.Stream, workspace: u64, ws_bytes: usize) Error!Blas {
        var lib = std.DynLib.open("libcublas.so.13") catch std.DynLib.open("libcublas.so") catch return error.LibraryUnavailable;
        errdefer lib.close();
        var api: Api = undefined;
        const info = @typeInfo(Api).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            @field(api, name) = lib.lookup(T, name) orelse return error.MissingSymbol;
        }
        var b: Blas = .{ .lib = lib, .api = api };
        try b.check(api.cublasCreate_v2(&b.handle));
        try b.check(api.cublasSetStream_v2(b.handle, stream.handle));
        try b.check(api.cublasSetWorkspace_v2(b.handle, workspace, ws_bytes));
        try b.check(api.cublasSetMathMode(b.handle, default_math));
        try b.check(api.cublasSetAtomicsMode(b.handle, 0)); // CUBLAS_ATOMICS_NOT_ALLOWED: bit-exact determinism on sm_103a tcgen05
        b.lt = LtState.open(stream, workspace, ws_bytes);
        return b;
    }

    pub fn close(b: *Blas) void {
        if (b.lt) |lt| lt.close();
        _ = b.api.cublasDestroy_v2(b.handle);
        b.lib.close();
        b.* = undefined;
    }

    fn check(_: *const Blas, s: Status) Error!void {
        if (s != 0) {
            std.log.err("cuBLAS status {d}", .{s});
            return error.CublasFailed;
        }
    }

    /// nn.Linear without a bias of x bf16 [rows, k] and w bf16 [n, k]: out bf16 [rows, n], as torch issues it
    /// (cublasGemmEx: transa T, transb N, m = n, n = rows, lda = ldb = k, ldc = n, fp32 alpha 1 and beta 0, bf16
    /// operands, COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP; the recording's cuBLAS log for the vision MLP).
    pub fn linearBf16(b: *const Blas, x: u64, w: u64, out: u64, rows: usize, k: usize, n: usize) Error!void {
        const one: f32 = 1;
        const zero: f32 = 0;
        try b.check(b.api.cublasGemmEx(b.handle, .t, .n, @intCast(n), @intCast(rows), @intCast(k), &one, w, cuda_r_16bf, @intCast(k), x, cuda_r_16bf, @intCast(k), &zero, out, cuda_r_16bf, @intCast(n), compute_32f, 99));
    }

    /// Strided BF16 x BF16^T -> BF16 or FP32 (row-major: out[rows, n] = x[rows, k] @ w[n, k]^T).
    /// Prefers deterministic cublasLt (zero stream-K, zero atomics) when available, falling back to cublasGemmEx.
    pub fn linearBf16Strided(b: *const Blas, x: u64, ldx: usize, w: u64, out: u64, ldo: usize, out_f32: bool, rows: usize, k: usize, n: usize) Error!void {
        if (b.lt) |lt| {
            const key: LtKey = .{
                .m = @intCast(rows),
                .n = @intCast(n),
                .k = @intCast(k),
                .ldx = @intCast(ldx),
                .ldo = @intCast(ldo),
                .batch = 1,
                .sx = 0,
                .sw = 0,
                .so = 0,
                .out_f32 = out_f32,
            };
            if (lt.run(key, w, x, out)) |status| return b.check(status);
            std.log.warn("cublasLt: FALLBACK to cublasGemmEx m={d} n={d} k={d} ldx={d} ldo={d} f32={}", .{ rows, n, k, ldx, ldo, out_f32 });
        } else {
            std.log.warn("cublasLt: NULL handle fallback m={d} n={d} k={d}", .{ rows, n, k });
        }
        const one: f32 = 1;
        const zero: f32 = 0;
        const c_type: c_int = if (out_f32) cuda_r_32f else cuda_r_16bf;
        try b.check(b.api.cublasGemmEx(b.handle, .t, .n, @intCast(n), @intCast(rows), @intCast(k), &one, w, cuda_r_16bf, @intCast(k), x, cuda_r_16bf, @intCast(ldx), &zero, out, c_type, @intCast(ldo), compute_32f, 99));
    }

    pub const Mxfp8 = struct {
        lt: *const LtState,
        plan: LtPlan,

        pub fn run(p: *const Mxfp8, b: *const Blas, w: D, x: D, out: D) Error!void {
            try b.check(p.lt.runPlan(&p.plan, w, x, out));
        }
    };

    /// Plan a TN matmul on packed FP8 values with the two tiled UE8M0 scale tensors.
    pub fn planMxfp8(b: *const Blas, w_scale: D, x_scale: D, ldo: usize, out_f32: bool, rows: usize, k: usize, n: usize) ?Mxfp8 {
        const lt = b.lt orelse return null;
        const key: LtKey = .{
            .m = @intCast(rows),
            .n = @intCast(n),
            .k = @intCast(k),
            .ldx = @intCast(k),
            .ldo = @intCast(ldo),
            .batch = 1,
            .sx = 0,
            .sw = 0,
            .so = 0,
            .out_f32 = out_f32,
            .w_scale = w_scale,
            .x_scale = x_scale,
        };
        const plan = lt.getOrBuildPlan(key) orelse return null;
        return .{ .lt = lt, .plan = plan.* };
    }

    /// Plan one MXFP8 matmul for independently allocated matrices. The prepare
    /// kernel fills all device-side shape and pointer arrays before dispatch.
    pub fn planMxfp8Group(b: *const Blas, meta: D, batch: usize) ?Mxfp8 {
        const lt = b.lt orelse return null;
        const key: LtKey = .{
            .m = 0,
            .n = 0,
            .k = 0,
            .ldx = 0,
            .ldo = 0,
            .batch = @intCast(batch),
            .sx = 0,
            .sw = 0,
            .so = 0,
            .out_f32 = false,
            .w_scale = meta + @offsetOf(Mxfp8GroupMeta, "ws"),
            .x_scale = meta + @offsetOf(Mxfp8GroupMeta, "xs"),
            .group_meta = meta,
        };
        const plan = lt.getOrBuildPlan(key) orelse return null;
        return .{ .lt = lt, .plan = plan.* };
    }

    /// Strided-batched BF16 x BF16^T -> BF16 or FP32 (e.g., wo_a's 4 groups in one deterministic tcgen05 launch).
    /// Strides are in elements (not bytes).
    pub fn linearBf16StridedBatched(b: *const Blas, x: u64, ldx: usize, stride_x: i64, w: u64, stride_w: i64, out: u64, ldo: usize, stride_out: i64, out_f32: bool, rows: usize, k: usize, n: usize, batch: usize) Error!void {
        if (b.lt) |lt| {
            const key: LtKey = .{
                .m = @intCast(rows),
                .n = @intCast(n),
                .k = @intCast(k),
                .ldx = @intCast(ldx),
                .ldo = @intCast(ldo),
                .batch = @intCast(batch),
                .sx = stride_x,
                .sw = stride_w,
                .so = stride_out,
                .out_f32 = out_f32,
            };
            if (lt.run(key, w, x, out)) |status| return b.check(status);
            std.log.warn("cublasLt: FALLBACK to cublasGemmEx m={d} n={d} k={d} ldx={d} ldo={d} f32={}", .{ rows, n, k, ldx, ldo, out_f32 });
        } else {
            std.log.warn("cublasLt: NULL handle fallback m={d} n={d} k={d}", .{ rows, n, k });
        }
        const one: f32 = 1;
        const zero: f32 = 0;
        const c_type: c_int = if (out_f32) cuda_r_32f else cuda_r_16bf;
        try b.check(b.api.cublasGemmStridedBatchedEx(b.handle, .t, .n, @intCast(n), @intCast(rows), @intCast(k), &one, w, cuda_r_16bf, @intCast(k), stride_w, x, cuda_r_16bf, @intCast(ldx), stride_x, &zero, out, c_type, @intCast(ldo), stride_out, @intCast(batch), compute_32f, 99));
    }

    /// torch.matmul of x [rows, k] fp32 (row-major) and w [n, k] fp32 transposed: out [rows, n] fp32, as torch issues
    /// it (column-major C^T = W x^T: transa T, transb N, m = n, n = rows, lda = ldb = k, ldc = n, alpha 1, beta 0).
    pub fn xwT(b: *const Blas, x: u64, w: u64, out: u64, rows: usize, k: usize, n: usize) Error!void {
        const one: f32 = 1;
        const zero: f32 = 0;
        try b.check(b.api.cublasSgemm_v2(b.handle, .t, .n, @intCast(n), @intCast(rows), @intCast(k), &one, w, @intCast(k), x, @intCast(k), &zero, out, @intCast(n)));
    }

    /// xwT in row blocks of `step` rows (the last block takes the rest): cuBLAS picks its algorithm (tiles, split-K) from
    /// the shape, so a pass longer than `step` gives each row the bits of the `step`-row call a `step`-row pass makes.
    pub fn xwTRows(b: *const Blas, x: u64, w: u64, out: u64, rows: usize, k: usize, n: usize, step: usize) Error!void {
        var at: usize = 0;
        while (at < rows) : (at += step) {
            const r = @min(step, rows - at);
            try b.xwT(x + at * k * 4, w, out + at * n * 4, r, k, n);
        }
    }

    /// torch.matmul of x [rows, k] fp32 (row-major) and v [1, k] fp32 transposed (the DSpark confidence head): out [rows]
    /// fp32. A [k, 1] column is contiguous by torch's rules (a size-1 dimension's stride is not checked), so torch
    /// issues C^T = v^T x^T untransposed: transa N, transb N, m = 1, n = rows, lda = 1, ldb = k, ldc = 1 (cuBLAS runs it
    /// as a batched dot product).
    pub fn xv(b: *const Blas, x: u64, v: u64, out: u64, rows: usize, k: usize) Error!void {
        const one: f32 = 1;
        const zero: f32 = 0;
        try b.check(b.api.cublasSgemm_v2(b.handle, .n, .n, 1, @intCast(rows), @intCast(k), &one, v, 1, x, @intCast(k), &zero, out, 1));
    }
};

test "cublasLt ABI struct layouts match CUDA 13 headers" {
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(LtAlgo));
    try std.testing.expectEqual(@as(usize, 96), @sizeOf(LtHeuristicResult));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(LtHeuristicResult, "workspace_size"));
    try std.testing.expectEqual(@as(usize, 72), @offsetOf(LtHeuristicResult, "state"));
}
