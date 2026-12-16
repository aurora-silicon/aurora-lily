// Kernels for Adaptive-Looped-Qwen4-35B-A3B sidecar.
#include <metal_stdlib>
using namespace metal;

#define TG 256
#define MAX_SG (TG / 8)

kernel void loop_entry_prep(device const bfloat* anchor      [[buffer(0)]],
                            device const bfloat* s_prev      [[buffer(1)]],
                            device const float*  norm_s_w    [[buffer(2)]],
                            device const float*  norm_a_w    [[buffer(3)]],
                            device const float*  gs_tanh     [[buffer(4)]],
                            device bfloat*       cat_out     [[buffer(5)]],
                            device float*        base_out    [[buffer(6)]],
                            device float*        ref_rms_out [[buffer(7)]],
                            constant uint&       H           [[buffer(8)]],
                            constant uint&       G           [[buffer(9)]],
                            constant float&      eps         [[buffer(10)]],
                            constant uint&       mul_ref_rms [[buffer(11)]],
                            uint seg  [[threadgroup_position_in_grid]],
                            uint tid  [[thread_index_in_threadgroup]],
                            uint sg   [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint n_sg [[simdgroups_per_threadgroup]]) {
    threadgroup float part_s[MAX_SG];
    threadgroup float part_a[MAX_SG];
    threadgroup float part_ns[MAX_SG];
    threadgroup float inv_rms_s;
    threadgroup float rms_a;
    threadgroup float inv_rms_a;
    threadgroup float hat_scale;

    const uint row = seg / G;
    const uint g = seg % G;
    const ulong off = (ulong)seg * H;
    const ulong woff = (ulong)g * H;
    const ulong cat_s_off = ((ulong)row * (2 * G) + g) * H;
    const ulong cat_a_off = ((ulong)row * (2 * G) + (G + g)) * H;

    float sum_s2 = 0.0f;
    float sum_a2 = 0.0f;
    for (uint i = tid; i < H; i += TG) {
        float sf = float(s_prev[off + i]);
        float af = float(anchor[off + i]);
        sum_s2 += sf * sf;
        sum_a2 += af * af;
    }
    sum_s2 = simd_sum(sum_s2);
    sum_a2 = simd_sum(sum_a2);
    if (lane == 0) {
        part_s[sg] = sum_s2;
        part_a[sg] = sum_a2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot_s = 0.0f, tot_a = 0.0f;
        for (uint i = 0; i < n_sg; ++i) {
            tot_s += part_s[i];
            tot_a += part_a[i];
        }
        float inv_H = 1.0f / float(H);
        inv_rms_s = rsqrt(tot_s * inv_H + eps);
        rms_a = sqrt(tot_a * inv_H + eps);
        inv_rms_a = 1.0f / rms_a;
        ref_rms_out[seg] = rms_a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sum_ns2 = 0.0f;
    for (uint i = tid; i < H; i += TG) {
        float sf = float(s_prev[off + i]);
        float af = float(anchor[off + i]);
        float ns_i = (sf * inv_rms_s) * norm_s_w[woff + i];
        float na_i = (af * inv_rms_a) * norm_a_w[woff + i];
        cat_out[cat_s_off + i] = bfloat(ns_i);
        cat_out[cat_a_off + i] = bfloat(na_i);
        sum_ns2 += ns_i * ns_i;
    }
    float scale;
    if (mul_ref_rms == 0) {
        sum_ns2 = simd_sum(sum_ns2);
        if (lane == 0) part_ns[sg] = sum_ns2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot_ns = 0.0f;
            for (uint i = 0; i < n_sg; ++i) tot_ns += part_ns[i];
            hat_scale = rms_a * rsqrt(tot_ns / float(H) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scale = hat_scale;
    } else {
        scale = rms_a;
    }

    for (uint i = tid; i < H; i += TG) {
        float sf = float(s_prev[off + i]);
        float af = float(anchor[off + i]);
        float ns_i = (sf * inv_rms_s) * norm_s_w[woff + i];
        base_out[off + i] = af + gs_tanh[woff + i] * (ns_i * scale - af);
    }
}

kernel void loop_entry_combine(device const float*  base_in         [[buffer(0)]],
                               device const bfloat* delta_in        [[buffer(1)]],
                               device const float*  ref_rms         [[buffer(2)]],
                               device const float*  gm_eff          [[buffer(3)]],
                               device bfloat*       out             [[buffer(4)]],
                               constant uint&       H               [[buffer(5)]],
                               constant uint&       G               [[buffer(6)]],
                               constant float&      eps             [[buffer(7)]],
                               constant uint&       delta_rms_match [[buffer(8)]],
                               uint seg  [[threadgroup_position_in_grid]],
                               uint tid  [[thread_index_in_threadgroup]],
                               uint sg   [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint n_sg [[simdgroups_per_threadgroup]]) {
    threadgroup float part_d[MAX_SG];
    threadgroup float scale_s;

    const uint g = seg % G;
    const ulong off = (ulong)seg * H;
    const ulong woff = (ulong)g * H;

    float scale = 1.0f;
    if (delta_rms_match != 0) {
        float sum_d2 = 0.0f;
        for (uint i = tid; i < H; i += TG) {
            float d = float(delta_in[off + i]);
            sum_d2 += d * d;
        }
        sum_d2 = simd_sum(sum_d2);
        if (lane == 0) part_d[sg] = sum_d2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot_d = 0.0f;
            for (uint i = 0; i < n_sg; ++i) tot_d += part_d[i];
            scale_s = ref_rms[seg] * rsqrt(tot_d / float(H) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scale = scale_s;
    }

    for (uint i = tid; i < H; i += TG) {
        float d = float(delta_in[off + i]) * scale;
        out[off + i] = bfloat(base_in[off + i] + gm_eff[woff + i] * d);
    }
}

kernel void loop_mixer_norm(device const bfloat* m_prev [[buffer(0)]],
                            device const float*  norm_w [[buffer(1)]],
                            device bfloat*       u_out  [[buffer(2)]],
                            constant uint&       H      [[buffer(3)]],
                            constant uint&       G      [[buffer(4)]],
                            constant float&      eps    [[buffer(5)]],
                            uint seg  [[threadgroup_position_in_grid]],
                            uint tid  [[thread_index_in_threadgroup]],
                            uint sg   [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint n_sg [[simdgroups_per_threadgroup]]) {
    threadgroup float part[MAX_SG];
    threadgroup float inv_rms;

    const uint g = seg % G;
    const ulong off = (ulong)seg * H;
    const ulong woff = (ulong)g * H;

    float sum2 = 0.0f;
    for (uint i = tid; i < H; i += TG) {
        float v = float(m_prev[off + i]);
        sum2 += v * v;
    }
    sum2 = simd_sum(sum2);
    if (lane == 0) part[sg] = sum2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < n_sg; ++i) tot += part[i];
        inv_rms = rsqrt(tot / float(H) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < H; i += TG) {
        u_out[off + i] = bfloat((float(m_prev[off + i]) * inv_rms) * norm_w[woff + i]);
    }
}

kernel void loop_mixer_combine(device bfloat*       x               [[buffer(0)]],
                               device const bfloat* delta           [[buffer(1)]],
                               device const float*  dk_eff          [[buffer(2)]],
                               device const float*  g_eff           [[buffer(3)]],
                               constant uint&       H               [[buffer(4)]],
                               constant uint&       G               [[buffer(5)]],
                               constant float&      eps             [[buffer(6)]],
                               constant uint&       delta_rms_match [[buffer(7)]],
                               uint seg  [[threadgroup_position_in_grid]],
                               uint tid  [[thread_index_in_threadgroup]],
                               uint sg   [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint n_sg [[simdgroups_per_threadgroup]]) {
    threadgroup float part_x[MAX_SG];
    threadgroup float part_d[MAX_SG];
    threadgroup float scale_s;

    const uint g = seg % G;
    const ulong off = (ulong)seg * H;
    const ulong woff = (ulong)g * H;

    float scale = 1.0f;
    if (delta_rms_match != 0) {
        float sum_x2 = 0.0f, sum_d2 = 0.0f;
        for (uint i = tid; i < H; i += TG) {
            float xf = float(x[off + i]);
            float df = float(delta[off + i]);
            sum_x2 += xf * xf;
            sum_d2 += df * df;
        }
        sum_x2 = simd_sum(sum_x2);
        sum_d2 = simd_sum(sum_d2);
        if (lane == 0) {
            part_x[sg] = sum_x2;
            part_d[sg] = sum_d2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot_x = 0.0f, tot_d = 0.0f;
            for (uint i = 0; i < n_sg; ++i) {
                tot_x += part_x[i];
                tot_d += part_d[i];
            }
            float inv_H = 1.0f / float(H);
            scale_s = sqrt(tot_x * inv_H + eps) * rsqrt(tot_d * inv_H + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scale = scale_s;
    }

    for (uint i = tid; i < H; i += TG) {
        float xf = float(x[off + i]);
        float df = float(delta[off + i]) * scale;
        x[off + i] = bfloat(xf + dk_eff[woff + i] * xf + g_eff[woff + i] * df);
    }
}

kernel void loop_hc_syndrome(device const bfloat* x       [[buffer(0)]],
                             device float*        syn_out [[buffer(1)]],
                             constant uint&       H       [[buffer(2)]],
                             constant uint&       G       [[buffer(3)]],
                             uint row  [[threadgroup_position_in_grid]],
                             uint tid  [[thread_index_in_threadgroup]],
                             uint sg   [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint n_sg [[simdgroups_per_threadgroup]]) {
    threadgroup float part[MAX_SG];
    threadgroup float inv_norm[8];

    const ulong base = (ulong)row * G * H;
    for (uint g = 0; g < G; ++g) {
        float acc = 0.0f;
        for (uint i = tid; i < H; i += TG) {
            float v = float(x[base + (ulong)g * H + i]);
            acc += v * v;
        }
        acc = simd_sum(acc);
        if (lane == 0) part[sg] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot = 0.0f;
            for (uint i = 0; i < n_sg; ++i) tot += part[i];
            inv_norm[g] = 1.0f / (sqrt(tot) + 1e-8f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_fg = 1.0f / float(G);
    float sum_var = 0.0f;
    for (uint i = tid; i < H; i += TG) {
        float u[8];
        float s_i = 0.0f;
        for (uint g = 0; g < G; ++g) {
            float ug = float(x[base + (ulong)g * H + i]) * inv_norm[g];
            u[g] = ug;
            s_i += ug;
        }
        float mean_u = s_i * inv_fg;
        for (uint g = 0; g < G; ++g) {
            float diff = u[g] - mean_u;
            sum_var += diff * diff;
        }
    }
    sum_var = simd_sum(sum_var);
    if (lane == 0) part[sg] = sum_var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < n_sg; ++i) tot += part[i];
        syn_out[row] = tot;
    }
}

kernel void loop_select_rows(device bfloat*       dst  [[buffer(0)]],
                             device const bfloat* src  [[buffer(1)]],
                             device const float*  syn1 [[buffer(2)]],
                             device const float*  syn2 [[buffer(3)]],
                             constant uint&       W    [[buffer(4)]],
                             constant float&      tau1 [[buffer(5)]],
                             constant float&      tau2 [[buffer(6)]],
                             constant uint&       mode [[buffer(7)]],
                             uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x;
    const uint row = gid.y;
    if (col >= W) return;
    const float s1 = syn1[row];
    const bool take = (mode == 0)
        ? (s1 > tau1)
        : !(s1 > tau1 && syn2[row] > tau2);
    if (take) {
        const ulong idx = (ulong)row * W + col;
        dst[idx] = src[idx];
    }
}
