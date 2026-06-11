// ops_cpu.hpp — OpenMP implementations of all graph ops (full in-memory tensors).
#pragma once

#include "common.hpp"
#include "gdal_io.hpp"
#include "graph.hpp"
#include "tensor.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

// ---- scale -----------------------------------------------------------------

inline Tensor cpu_scale(const Tensor& in, float s) {
    Tensor out;
    out.C = in.C; out.H = in.H; out.W = in.W;
    out.copy_meta(in);
    out.data.resize(in.numel());
    const size_t n = in.numel();
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) out.data[i] = in.data[i] * s;
    return out;
}

// ---- conv (regular and depthwise) ------------------------------------------

inline Tensor cpu_conv(const Tensor& in, const OpNode& op) {
    const int H = in.H, W = in.W;
    const int S = op.stride, P = op.padding;
    const int Hout = (H + 2 * P - op.kH) / S + 1;
    const int Wout = (W + 2 * P - op.kW) / S + 1;

    Tensor out;
    out.C = op.Cout; out.H = Hout; out.W = Wout;
    gt_for_conv(in.gt, S, out.gt);
    out.has_gt = in.has_gt;
    out.srs = in.srs;
    out.data.resize(static_cast<size_t>(op.Cout) * Hout * Wout, 0.0f);

    const float* src = in.ptr();
    const float* ker = op.kernel.data();
    const float* bia = op.bias.data();
    float*       dst = out.ptr();
    const Act    act = op.activation;

    if (op.type == OpType::DEPTHWISE_CONV) {
        // Kernel shape: [Cin, kH, kW], Cin == Cout.
        #pragma omp parallel for collapse(3) schedule(static)
        for (int c = 0; c < op.Cin; ++c) {
            for (int oh = 0; oh < Hout; ++oh) {
                for (int ow = 0; ow < Wout; ++ow) {
                    float acc = bia[c];
                    const float* kc = ker + static_cast<size_t>(c) * op.kH * op.kW;
                    const float* sc = src + static_cast<size_t>(c) * H * W;
                    for (int ky = 0; ky < op.kH; ++ky) {
                        int ih = oh * S + ky - P;
                        if (ih < 0 || ih >= H) continue;
                        for (int kx = 0; kx < op.kW; ++kx) {
                            int iw = ow * S + kx - P;
                            if (iw < 0 || iw >= W) continue;
                            acc += sc[ih * W + iw] * kc[ky * op.kW + kx];
                        }
                    }
                    dst[(static_cast<size_t>(c) * Hout + oh) * Wout + ow] =
                        apply_act(acc, act);
                }
            }
        }
    } else {
        // Kernel shape: [Cout, Cin, kH, kW].
        #pragma omp parallel for collapse(3) schedule(static)
        for (int oc = 0; oc < op.Cout; ++oc) {
            for (int oh = 0; oh < Hout; ++oh) {
                for (int ow = 0; ow < Wout; ++ow) {
                    float acc = bia[oc];
                    for (int ic = 0; ic < op.Cin; ++ic) {
                        const float* koc_ic =
                            ker + static_cast<size_t>(oc * op.Cin + ic) * op.kH * op.kW;
                        const float* sic =
                            src + static_cast<size_t>(ic) * H * W;
                        for (int ky = 0; ky < op.kH; ++ky) {
                            int ih = oh * S + ky - P;
                            if (ih < 0 || ih >= H) continue;
                            for (int kx = 0; kx < op.kW; ++kx) {
                                int iw = ow * S + kx - P;
                                if (iw < 0 || iw >= W) continue;
                                acc += sic[ih * W + iw] * koc_ic[ky * op.kW + kx];
                            }
                        }
                    }
                    dst[(static_cast<size_t>(oc) * Hout + oh) * Wout + ow] =
                        apply_act(acc, act);
                }
            }
        }
    }
    return out;
}

// ---- maxpool ----------------------------------------------------------------

inline Tensor cpu_maxpool(const Tensor& in, int K, int S, int P) {
    const int H = in.H, W = in.W, C = in.C;
    const int Hout = (H + 2 * P - K) / S + 1;
    const int Wout = (W + 2 * P - K) / S + 1;

    Tensor out;
    out.C = C; out.H = Hout; out.W = Wout;
    gt_for_conv(in.gt, S, out.gt);
    out.has_gt = in.has_gt;
    out.srs = in.srs;
    out.data.resize(static_cast<size_t>(C) * Hout * Wout);

    const float* src = in.ptr();
    float*       dst = out.ptr();
    const float  NINF = -std::numeric_limits<float>::infinity();

    #pragma omp parallel for collapse(3) schedule(static)
    for (int c = 0; c < C; ++c) {
        for (int oh = 0; oh < Hout; ++oh) {
            for (int ow = 0; ow < Wout; ++ow) {
                float m = NINF;
                const float* sc = src + static_cast<size_t>(c) * H * W;
                for (int ky = 0; ky < K; ++ky) {
                    int ih = oh * S + ky - P;
                    if (ih < 0 || ih >= H) continue;
                    for (int kx = 0; kx < K; ++kx) {
                        int iw = ow * S + kx - P;
                        if (iw < 0 || iw >= W) continue;
                        float v = sc[ih * W + iw];
                        if (v > m) m = v;
                    }
                }
                dst[(static_cast<size_t>(c) * Hout + oh) * Wout + ow] =
                    (m == NINF) ? 0.0f : m;
            }
        }
    }
    return out;
}

// ---- upsample (nearest-neighbor, integer factor) ---------------------------

inline Tensor cpu_upsample_nn(const Tensor& in, int F) {
    const int C = in.C, H = in.H, W = in.W;
    const int Hout = H * F, Wout = W * F;

    Tensor out;
    out.C = C; out.H = Hout; out.W = Wout;
    gt_for_upsample(in.gt, F, out.gt);
    out.has_gt = in.has_gt;
    out.srs = in.srs;
    out.data.resize(static_cast<size_t>(C) * Hout * Wout);

    const float* src = in.ptr();
    float*       dst = out.ptr();

    #pragma omp parallel for collapse(2) schedule(static)
    for (int c = 0; c < C; ++c) {
        for (int oh = 0; oh < Hout; ++oh) {
            const float* sr = src + (static_cast<size_t>(c) * H + oh / F) * W;
            float*       dr = dst + (static_cast<size_t>(c) * Hout + oh) * Wout;
            for (int ow = 0; ow < Wout; ++ow)
                dr[ow] = sr[ow / F];
        }
    }
    return out;
}

// ---- add (elementwise, N inputs, optional activation) ----------------------

inline Tensor cpu_add(const std::vector<const Tensor*>& ins, Act act) {
    const Tensor& ref = *ins[0];
    Tensor out;
    out.C = ref.C; out.H = ref.H; out.W = ref.W;
    out.copy_meta(ref);
    out.data = ref.data;  // start with first input

    const size_t n = out.numel();
    for (size_t k = 1; k < ins.size(); ++k) {
        const float* addend = ins[k]->ptr();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) out.data[i] += addend[i];
    }
    if (act != Act::NONE) {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) out.data[i] = apply_act(out.data[i], act);
    }
    return out;
}

// ---- concat (channel-wise) -------------------------------------------------

inline Tensor cpu_concat(const std::vector<const Tensor*>& ins) {
    int Ctot = 0;
    for (auto* t : ins) Ctot += t->C;
    const int H = ins[0]->H, W = ins[0]->W;

    Tensor out;
    out.C = Ctot; out.H = H; out.W = W;
    out.copy_meta(*ins[0]);
    out.data.resize(static_cast<size_t>(Ctot) * H * W);

    int c_off = 0;
    for (auto* t : ins) {
        size_t plane = static_cast<size_t>(t->C) * H * W;
        std::memcpy(&out.data[static_cast<size_t>(c_off) * H * W],
                    t->ptr(), plane * sizeof(float));
        c_off += t->C;
    }
    return out;
}

// ---- softmax (over channel axis, per spatial position) ---------------------

inline Tensor cpu_softmax(const Tensor& in) {
    const int C = in.C, H = in.H, W = in.W;
    Tensor out;
    out.C = C; out.H = H; out.W = W;
    out.copy_meta(in);
    out.data.resize(in.numel());

    const float* src = in.ptr();
    float*       dst = out.ptr();
    const size_t plane = static_cast<size_t>(H) * W;

    #pragma omp parallel for schedule(static)
    for (size_t p = 0; p < plane; ++p) {
        float m = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < C; ++c) {
            float v = src[static_cast<size_t>(c) * plane + p];
            if (v > m) m = v;
        }
        float s = 0.0f;
        for (int c = 0; c < C; ++c) {
            float e = std::exp(src[static_cast<size_t>(c) * plane + p] - m);
            dst[static_cast<size_t>(c) * plane + p] = e;
            s += e;
        }
        float inv = 1.0f / s;
        for (int c = 0; c < C; ++c)
            dst[static_cast<size_t>(c) * plane + p] *= inv;
    }
    return out;
}

// ---- dispatch --------------------------------------------------------------

inline Tensor cpu_execute(const OpNode& op,
                          const std::unordered_map<std::string, Tensor>& store) {
    auto get = [&](const std::string& id) -> const Tensor& {
        auto it = store.find(id);
        if (it == store.end()) {
            std::cerr << "tensor not found: " << id << "\n"; std::exit(2);
        }
        return it->second;
    };

    switch (op.type) {
        case OpType::SCALE:
            return cpu_scale(get(op.ins[0]), op.scale_val);

        case OpType::CONV:
        case OpType::DEPTHWISE_CONV:
            return cpu_conv(get(op.ins[0]), op);

        case OpType::MAXPOOL:
            return cpu_maxpool(get(op.ins[0]), op.pool_k, op.pool_s, op.pool_p);

        case OpType::UPSAMPLE:
            return cpu_upsample_nn(get(op.ins[0]), op.up_scale);

        case OpType::ADD: {
            std::vector<const Tensor*> ptrs;
            ptrs.reserve(op.ins.size());
            for (auto& id : op.ins) ptrs.push_back(&get(id));
            return cpu_add(ptrs, op.add_act);
        }
        case OpType::CONCAT: {
            std::vector<const Tensor*> ptrs;
            ptrs.reserve(op.ins.size());
            for (auto& id : op.ins) ptrs.push_back(&get(id));
            return cpu_concat(ptrs);
        }
        case OpType::SOFTMAX:
            return cpu_softmax(get(op.ins[0]));
    }
    std::cerr << "unreachable op type\n"; std::exit(2);
}
