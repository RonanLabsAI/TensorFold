// GLM keeps its existing image, entry points, bounds and compiler flags.
#include "common/kda.cuh"
#include "glm_pdl.cuh"

extern "C" __global__ void __launch_bounds__(1024) tf_glm_kda_chain(
        int H, const __nv_bfloat16* __restrict__ P, int p_stride, int b_off, const __nv_bfloat16* __restrict__ A,
        int a_stride, const __nv_bfloat16* __restrict__ G, int g_stride, const __nv_bfloat16* __restrict__ cs,
        const float* __restrict__ cw, const float* __restrict__ state_in, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, const __nv_bfloat16* __restrict__ norm_w, float eps, float lower, int rows,
        __nv_bfloat16* __restrict__ out, float* __restrict__ state_out, float* __restrict__ k_save,
        __nv_bfloat16* __restrict__ v_save, float* __restrict__ g_save, float* __restrict__ b_save) {
    glm_pdl::enter();
    chain_kernel_body(
        H, P, p_stride, b_off, A, a_stride, G, g_stride, cs, cw, state_in, a_log, dt_bias, norm_w, eps, lower, rows,
        out, state_out, k_save, v_save, g_save, b_save);
}

extern "C" __global__ void __launch_bounds__(1024) tf_glm_kda_replay(
        int H, const float* __restrict__ state_in, const float* __restrict__ k_save,
        const __nv_bfloat16* __restrict__ v_save, const float* __restrict__ g_save, const float* __restrict__ b_save,
        int rows, float* __restrict__ state_out) {
    glm_pdl::enter();
    replay_kernel_body(H, state_in, k_save, v_save, g_save, b_save, rows, state_out);
}

extern "C" __global__ void __launch_bounds__(1024) tf_glm_kda_replay_layers(
        int H, const float* __restrict__ state_in, size_t state_stride, const float* __restrict__ k_save,
        const __nv_bfloat16* __restrict__ v_save, const float* __restrict__ g_save, const float* __restrict__ b_save,
        size_t kv_stride, size_t b_stride, int rows, float* __restrict__ state_out) {
    glm_pdl::enter();
    replay_layers_kernel_body(
        H, state_in, state_stride, k_save, v_save, g_save, b_save, kv_stride, b_stride, rows, state_out);
}

extern "C" __global__ void __launch_bounds__(512) tf_glm_kda_prep(
        int H, const __nv_bfloat16* __restrict__ P, int p_stride, int b_off, const __nv_bfloat16* __restrict__ A,
        int a_stride, const __nv_bfloat16* __restrict__ cs, const float* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias, float lower, float* __restrict__ q_out,
        float* __restrict__ k_save, __nv_bfloat16* __restrict__ v_save, float* __restrict__ g_save,
        float* __restrict__ b_save) {
    glm_pdl::enter();
    prep_kernel_body(
        H, P, p_stride, b_off, A, a_stride, cs, cw, a_log, dt_bias, lower, q_out, k_save, v_save, g_save, b_save);
}

extern "C" __global__ void __launch_bounds__(256) tf_glm_kda_step(
        int H, const float* __restrict__ state_in, const float* __restrict__ q_in, const float* __restrict__ k_save,
        const __nv_bfloat16* __restrict__ v_save, const float* __restrict__ g_save, const float* __restrict__ b_save,
        int rows, __nv_bfloat16* __restrict__ y_out, float* __restrict__ state_out) {
    glm_pdl::enter();
    step_kernel_body<8, 16>(H, state_in, q_in, k_save, v_save, g_save, b_save, rows, y_out, state_out);
}

extern "C" __global__ void __launch_bounds__(256) tf_glm_kda_step_decode(
        int H, const float* __restrict__ state_in, const float* __restrict__ q_in, const float* __restrict__ k_save,
        const __nv_bfloat16* __restrict__ v_save, const float* __restrict__ g_save, const float* __restrict__ b_save,
        int rows, __nv_bfloat16* __restrict__ y_out, float* __restrict__ state_out) {
    glm_pdl::enter();
    step_kernel_body<8, 1, true>(H, state_in, q_in, k_save, v_save, g_save, b_save, rows, y_out, state_out);
}

extern "C" __global__ void __launch_bounds__(128) tf_glm_kda_out(
        int H, const __nv_bfloat16* __restrict__ y_in, const __nv_bfloat16* __restrict__ G, int g_stride,
        const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out) {
    glm_pdl::enter();
    out_kernel_body(H, y_in, G, g_stride, norm_w, eps, out);
}

struct GlmKdaPrepSeg {
    __nv_bfloat16* p;
    const __nv_bfloat16* cs;
    float* k_save;
    __nv_bfloat16* v_save;
    float* g_save;
    float* b_save;
    int row0;
    int rows;
};

struct GlmKdaPrepSegs16 {
    GlmKdaPrepSeg s[16];
};

struct GlmKdaStepSeg {
    const float* state_in;
    float* state_out;
    const float* k_save;
    const __nv_bfloat16* v_save;
    const float* g_save;
    const float* b_save;
    int row0;
    int rows;
};

struct GlmKdaStepSegs16 {
    GlmKdaStepSeg s[16];
};

// Batched multi-row KDA prep across up to 16 segments in one launch (grid: (max_rows, H, S)).
// Reads P directly from P_all and copies each row into sg.p on blockIdx.y == 0 (eliminates 16 cuMemcpyDtoDAsync/layer).
extern "C" __global__ void __launch_bounds__(512) tf_glm_kda_prep_segs(
        int H, const __nv_bfloat16* P_all, GlmKdaPrepSegs16 segs, int p_stride, int b_off,
        const __nv_bfloat16* __restrict__ A, int a_stride, const float* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias, float lower, float* __restrict__ q_out) {
    glm_pdl::enter();
    const int seg = blockIdx.z;
    const GlmKdaPrepSeg sg = segs.s[seg];
    if ((int)blockIdx.x >= sg.rows) return;
    const __nv_bfloat16* p_src = P_all + (size_t)sg.row0 * p_stride;
    if (blockIdx.y == 0) {
        const int r = (int)blockIdx.x;
        const __nv_bfloat16* src_row = p_src + (size_t)r * p_stride;
        __nv_bfloat16* dst_row = sg.p + (size_t)r * p_stride;
        if ((p_stride & 7) == 0 && (((uintptr_t)src_row | (uintptr_t)dst_row) & 15) == 0) {
            const int n8 = p_stride >> 3;
            const uint4* s4 = reinterpret_cast<const uint4*>(src_row);
            uint4* d4 = reinterpret_cast<uint4*>(dst_row);
            for (int i = threadIdx.x; i < n8; i += 512) d4[i] = s4[i];
        } else {
            for (int i = threadIdx.x; i < p_stride; i += 512) dst_row[i] = src_row[i];
        }
    }
    const size_t hd = (size_t)H * 128;
    prep_kernel_body(
        H, p_src, p_stride, b_off, A + (size_t)sg.row0 * a_stride, a_stride, sg.cs, cw, a_log, dt_bias, lower,
        q_out + (size_t)sg.row0 * hd, sg.k_save, sg.v_save, sg.g_save, sg.b_save);
}

// Batched multi-row DIRECT KDA decode step across up to 16 segments in one launch (grid: (H, 4, S), rows <= 4).
extern "C" __global__ void __launch_bounds__(256) tf_glm_kda_step_decode_segs(
        int H, GlmKdaStepSegs16 segs, const float* __restrict__ q_in, __nv_bfloat16* __restrict__ y_out) {
    glm_pdl::enter();
    const int seg = blockIdx.z;
    const GlmKdaStepSeg sg = segs.s[seg];
    const size_t hd = (size_t)H * 128;
    step_kernel_body<8, 1, true>(
        H, sg.state_in, q_in + (size_t)sg.row0 * hd, sg.k_save, sg.v_save, sg.g_save, sg.b_save, sg.rows,
        y_out + (size_t)sg.row0 * hd, sg.state_out);
}
