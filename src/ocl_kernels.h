// ocl_kernels.h — OpenCL kernel source (embedded as a raw string literal).
//
// Activation codes (must match act_code() in common.hpp):
//   0=none  1=relu  2=relu6  3=swish  4=gelu  5=hswish  6=sigmoid
#pragma once

static const char* const OCL_KERNELS_SRC = R"CLC(

#define ACT_NONE    0
#define ACT_RELU    1
#define ACT_RELU6   2
#define ACT_SWISH   3
#define ACT_GELU    4
#define ACT_HSWISH  5
#define ACT_SIGMOID 6

static inline float apply_act(float v, int act) {
    if (act == ACT_RELU)    return v < 0.0f ? 0.0f : v;
    if (act == ACT_RELU6)   return v < 0.0f ? 0.0f : (v > 6.0f ? 6.0f : v);
    if (act == ACT_SWISH)   return v / (1.0f + exp(-v));
    if (act == ACT_SIGMOID) return 1.0f / (1.0f + exp(-v));
    if (act == ACT_HSWISH) {
        float t = v + 3.0f;
        t = t < 0.0f ? 0.0f : (t > 6.0f ? 6.0f : t);
        return v * t * (1.0f / 6.0f);
    }
    if (act == ACT_GELU) {
        const float k = 0.7978845608028654f;
        float t = k * (v + 0.044715f * v * v * v);
        float e2 = exp(2.0f * t);
        float tanh_t = (e2 - 1.0f) / (e2 + 1.0f);
        return 0.5f * v * (1.0f + tanh_t);
    }
    return v;  /* ACT_NONE */
}

/* ---- conv2d ---------------------------------------------------------------
 * src: [Cin, H, W]  ker: [Cout, Cin, kH, kW]  bias: [Cout]  dst: [Cout, Hout, Wout]
 * Padding handled by bounds check (zero-pad semantics).
 * Global work size: (Cout, Hout, Wout).
 */
__kernel void conv2d(
    __global const float* restrict src,
    __global const float* restrict ker,
    __global const float* restrict bias,
    __global float* restrict dst,
    int Cin, int H, int W,
    int Cout, int Hout, int Wout,
    int kH, int kW, int S, int P,
    int act
) {
    int oc = get_global_id(0);
    int oh = get_global_id(1);
    int ow = get_global_id(2);
    if (oc >= Cout || oh >= Hout || ow >= Wout) return;

    float acc = bias[oc];
    for (int ic = 0; ic < Cin; ic++) {
        int src_base = ic * H * W;
        int ker_base = (oc * Cin + ic) * kH * kW;
        for (int ky = 0; ky < kH; ky++) {
            int ih = oh * S + ky - P;
            if (ih < 0 || ih >= H) continue;
            int src_row = src_base + ih * W;
            int ker_row = ker_base + ky * kW;
            for (int kx = 0; kx < kW; kx++) {
                int iw = ow * S + kx - P;
                if (iw < 0 || iw >= W) continue;
                acc += src[src_row + iw] * ker[ker_row + kx];
            }
        }
    }
    dst[(oc * Hout + oh) * Wout + ow] = apply_act(acc, act);
}

/* ---- depthwise_conv2d -----------------------------------------------------
 * src: [C, H, W]  ker: [C, kH, kW]  bias: [C]  dst: [C, Hout, Wout]
 * Global work size: (C, Hout, Wout).
 */
__kernel void depthwise_conv2d(
    __global const float* restrict src,
    __global const float* restrict ker,
    __global const float* restrict bias,
    __global float* restrict dst,
    int C, int H, int W,
    int Hout, int Wout,
    int kH, int kW, int S, int P,
    int act
) {
    int c  = get_global_id(0);
    int oh = get_global_id(1);
    int ow = get_global_id(2);
    if (c >= C || oh >= Hout || ow >= Wout) return;

    float acc = bias[c];
    int src_base = c * H * W;
    int ker_base = c * kH * kW;
    for (int ky = 0; ky < kH; ky++) {
        int ih = oh * S + ky - P;
        if (ih < 0 || ih >= H) continue;
        for (int kx = 0; kx < kW; kx++) {
            int iw = ow * S + kx - P;
            if (iw < 0 || iw >= W) continue;
            acc += src[src_base + ih * W + iw] * ker[ker_base + ky * kW + kx];
        }
    }
    dst[(c * Hout + oh) * Wout + ow] = apply_act(acc, act);
}

/* ---- maxpool2d ------------------------------------------------------------
 * src: [C, H, W]  dst: [C, Hout, Wout]
 * Global work size: (C, Hout, Wout).
 */
__kernel void maxpool2d(
    __global const float* restrict src,
    __global float* restrict dst,
    int C, int H, int W,
    int Hout, int Wout,
    int K, int S, int P
) {
    int c  = get_global_id(0);
    int oh = get_global_id(1);
    int ow = get_global_id(2);
    if (c >= C || oh >= Hout || ow >= Wout) return;

    float m = -1e38f;
    int src_base = c * H * W;
    for (int ky = 0; ky < K; ky++) {
        int ih = oh * S + ky - P;
        if (ih < 0 || ih >= H) continue;
        for (int kx = 0; kx < K; kx++) {
            int iw = ow * S + kx - P;
            if (iw < 0 || iw >= W) continue;
            float v = src[src_base + ih * W + iw];
            if (v > m) m = v;
        }
    }
    dst[(c * Hout + oh) * Wout + ow] = (m < -9e37f) ? 0.0f : m;
}

/* ---- upsample_nn ----------------------------------------------------------
 * src: [C, H, W]  dst: [C, H*F, W*F]
 * Global work size: (C, H*F, W*F).
 */
__kernel void upsample_nn(
    __global const float* restrict src,
    __global float* restrict dst,
    int C, int H, int W, int F
) {
    int c  = get_global_id(0);
    int oh = get_global_id(1);
    int ow = get_global_id(2);
    int Hout = H * F, Wout = W * F;
    if (c >= C || oh >= Hout || ow >= Wout) return;
    dst[(c * Hout + oh) * Wout + ow] = src[(c * H + oh / F) * W + ow / F];
}

/* ---- eltwise_add ----------------------------------------------------------
 * a, b: [N]  dst: [N]  — used for residual adds with optional activation.
 * Global work size: (N,).
 */
__kernel void eltwise_add(
    __global const float* restrict a,
    __global const float* restrict b,
    __global float* restrict dst,
    int N, int act
) {
    int i = get_global_id(0);
    if (i >= N) return;
    dst[i] = apply_act(a[i] + b[i], act);
}

/* ---- eltwise_scale --------------------------------------------------------
 * src: [N]  dst: [N]
 * Global work size: (N,).
 */
__kernel void eltwise_scale(
    __global const float* restrict src,
    __global float* restrict dst,
    int N, float s
) {
    int i = get_global_id(0);
    if (i >= N) return;
    dst[i] = src[i] * s;
}

/* ---- softmax_channels -----------------------------------------------------
 * src: [C, plane]  dst: [C, plane]
 * Global work size: (plane,).  Each work item handles all C values at one pixel.
 */
__kernel void softmax_channels(
    __global const float* restrict src,
    __global float* restrict dst,
    int C, int plane
) {
    int p = get_global_id(0);
    if (p >= plane) return;

    float m = -1e38f;
    for (int c = 0; c < C; c++) {
        float v = src[(size_t)c * plane + p];
        if (v > m) m = v;
    }
    float s = 0.0f;
    for (int c = 0; c < C; c++) {
        float e = exp(src[(size_t)c * plane + p] - m);
        dst[(size_t)c * plane + p] = e;
        s += e;
    }
    float inv = 1.0f / s;
    for (int c = 0; c < C; c++)
        dst[(size_t)c * plane + p] *= inv;
}

)CLC";
