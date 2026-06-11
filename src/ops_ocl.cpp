// ops_ocl.cpp — OpenCL context initialisation and op dispatch.
#ifdef HAVE_OPENCL

#include "common.hpp"
#include "gdal_io.hpp"
#include "graph.hpp"
#include "ocl_kernels.h"
#include "ops_ocl.hpp"
#include "tensor.hpp"

#include <CL/opencl.hpp>

#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// ---- helpers ---------------------------------------------------------------

static std::string cl_err_str(cl_int err) {
    switch (err) {
        case CL_SUCCESS:                         return "CL_SUCCESS";
        case CL_BUILD_PROGRAM_FAILURE:           return "CL_BUILD_PROGRAM_FAILURE";
        case CL_OUT_OF_RESOURCES:                return "CL_OUT_OF_RESOURCES";
        case CL_OUT_OF_HOST_MEMORY:              return "CL_OUT_OF_HOST_MEMORY";
        case CL_INVALID_KERNEL_ARGS:             return "CL_INVALID_KERNEL_ARGS";
        default: return "CL_error(" + std::to_string(err) + ")";
    }
}

// Round up n to nearest multiple of base.
static size_t round_up(size_t n, size_t base) { return ((n + base - 1) / base) * base; }

// ---- OCLCtx ----------------------------------------------------------------

bool ocl_ctx_init(OCLCtx& c, bool prefer_gpu) {
    std::vector<cl::Platform> platforms;
    cl::Platform::get(&platforms);
    if (platforms.empty()) {
        std::cerr << "[OCL] no platforms found\n";
        return false;
    }

    // Pick device: GPU preferred, fall back to CPU (PoCL etc.).
    cl::Device chosen;
    cl::Platform chosen_plat;
    bool found_gpu = false, found_cpu = false;

    for (auto& plat : platforms) {
        std::vector<cl::Device> devs;
        plat.getDevices(CL_DEVICE_TYPE_GPU, &devs);
        if (!devs.empty() && (!found_gpu || prefer_gpu)) {
            chosen_plat = plat; chosen = devs[0]; found_gpu = true;
        }
        if (!found_gpu) {
            devs.clear();
            plat.getDevices(CL_DEVICE_TYPE_CPU, &devs);
            if (!devs.empty() && !found_cpu) {
                chosen_plat = plat; chosen = devs[0]; found_cpu = true;
            }
        }
    }
    if (!found_gpu && !found_cpu) {
        std::cerr << "[OCL] no GPU or CPU device found\n";
        return false;
    }

    c.platform = chosen_plat;
    c.device   = chosen;
    chosen.getInfo(CL_DEVICE_NAME, &c.device_name);

    cl_int err;
    c.ctx   = cl::Context(chosen, nullptr, nullptr, nullptr, &err);
    if (err != CL_SUCCESS) { std::cerr << "[OCL] context: " << cl_err_str(err) << "\n"; return false; }
    c.queue = cl::CommandQueue(c.ctx, chosen, 0, &err);
    if (err != CL_SUCCESS) { std::cerr << "[OCL] queue: " << cl_err_str(err) << "\n"; return false; }

    // Build program.
    cl::Program::Sources src;
    src.push_back({OCL_KERNELS_SRC, std::strlen(OCL_KERNELS_SRC)});
    c.prog = cl::Program(c.ctx, src, &err);
    if (err != CL_SUCCESS) { std::cerr << "[OCL] program: " << cl_err_str(err) << "\n"; return false; }
    err = c.prog.build({chosen}, "-cl-fast-relaxed-math");
    if (err != CL_SUCCESS) {
        std::string log = c.prog.getBuildInfo<CL_PROGRAM_BUILD_LOG>(chosen);
        std::cerr << "[OCL] build failed:\n" << log << "\n";
        return false;
    }

    c.ok = true;
    std::cerr << "[OCL] using device: " << c.device_name << "\n";
    return true;
}

// ---- buffer helpers --------------------------------------------------------

cl::Buffer OCLCtx::upload(const float* data, size_t n) const {
    cl_int err;
    cl::Buffer buf(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                   n * sizeof(float), const_cast<float*>(data), &err);
    if (err != CL_SUCCESS) throw std::runtime_error("OCL upload: " + cl_err_str(err));
    return buf;
}

cl::Buffer OCLCtx::alloc(size_t n) const {
    cl_int err;
    cl::Buffer buf(ctx, CL_MEM_READ_WRITE, n * sizeof(float), nullptr, &err);
    if (err != CL_SUCCESS) throw std::runtime_error("OCL alloc: " + cl_err_str(err));
    return buf;
}

void OCLCtx::read(const cl::Buffer& buf, float* dst, size_t n) const {
    cl_int err = queue.enqueueReadBuffer(buf, CL_TRUE, 0, n * sizeof(float), dst);
    if (err != CL_SUCCESS) throw std::runtime_error("OCL read: " + cl_err_str(err));
}

// ---- op implementations ----------------------------------------------------

static Tensor ocl_scale(OCLCtx& c, const Tensor& in, float s) {
    const size_t N = in.numel();
    cl::Buffer src_buf = c.upload(in.ptr(), N);
    cl::Buffer dst_buf = c.alloc(N);

    cl::Kernel k(c.prog, "eltwise_scale");
    k.setArg(0, src_buf);
    k.setArg(1, dst_buf);
    k.setArg(2, static_cast<cl_int>(N));
    k.setArg(3, s);

    c.queue.enqueueNDRangeKernel(k, cl::NullRange,
        cl::NDRange(round_up(N, 64)), cl::NullRange);
    c.queue.finish();

    Tensor out;
    out.C = in.C; out.H = in.H; out.W = in.W;
    out.copy_meta(in);
    out.data.resize(N);
    c.read(dst_buf, out.ptr(), N);
    return out;
}

static Tensor ocl_conv(OCLCtx& c, const Tensor& in, const OpNode& op) {
    const int H = in.H, W = in.W;
    const int S = op.stride, P = op.padding;
    const int Hout = (H + 2 * P - op.kH) / S + 1;
    const int Wout = (W + 2 * P - op.kW) / S + 1;

    size_t kn = (op.type == OpType::DEPTHWISE_CONV)
        ? static_cast<size_t>(op.Cin) * op.kH * op.kW
        : static_cast<size_t>(op.Cout) * op.Cin * op.kH * op.kW;

    cl::Buffer src_buf = c.upload(in.ptr(), in.numel());
    cl::Buffer ker_buf = c.upload(op.kernel.data(), kn);
    cl::Buffer bia_buf = c.upload(op.bias.data(), static_cast<size_t>(op.Cout));
    cl::Buffer dst_buf = c.alloc(static_cast<size_t>(op.Cout) * Hout * Wout);

    cl_int act = act_code(op.activation);

    if (op.type == OpType::DEPTHWISE_CONV) {
        cl::Kernel k(c.prog, "depthwise_conv2d");
        k.setArg(0, src_buf); k.setArg(1, ker_buf); k.setArg(2, bia_buf);
        k.setArg(3, dst_buf);
        k.setArg(4, static_cast<cl_int>(op.Cin));
        k.setArg(5, static_cast<cl_int>(H));
        k.setArg(6, static_cast<cl_int>(W));
        k.setArg(7, static_cast<cl_int>(Hout));
        k.setArg(8, static_cast<cl_int>(Wout));
        k.setArg(9, static_cast<cl_int>(op.kH));
        k.setArg(10, static_cast<cl_int>(op.kW));
        k.setArg(11, static_cast<cl_int>(S));
        k.setArg(12, static_cast<cl_int>(P));
        k.setArg(13, act);
        c.queue.enqueueNDRangeKernel(k, cl::NullRange,
            cl::NDRange(round_up(op.Cin,4), round_up(Hout,4), round_up(Wout,4)),
            cl::NullRange);
    } else {
        cl::Kernel k(c.prog, "conv2d");
        k.setArg(0, src_buf); k.setArg(1, ker_buf); k.setArg(2, bia_buf);
        k.setArg(3, dst_buf);
        k.setArg(4, static_cast<cl_int>(op.Cin));
        k.setArg(5, static_cast<cl_int>(H));
        k.setArg(6, static_cast<cl_int>(W));
        k.setArg(7, static_cast<cl_int>(op.Cout));
        k.setArg(8, static_cast<cl_int>(Hout));
        k.setArg(9, static_cast<cl_int>(Wout));
        k.setArg(10, static_cast<cl_int>(op.kH));
        k.setArg(11, static_cast<cl_int>(op.kW));
        k.setArg(12, static_cast<cl_int>(S));
        k.setArg(13, static_cast<cl_int>(P));
        k.setArg(14, act);
        c.queue.enqueueNDRangeKernel(k, cl::NullRange,
            cl::NDRange(round_up(op.Cout,4), round_up(Hout,4), round_up(Wout,4)),
            cl::NullRange);
    }
    c.queue.finish();

    Tensor out;
    out.C = op.Cout; out.H = Hout; out.W = Wout;
    gt_for_conv(in.gt, S, out.gt);
    out.has_gt = in.has_gt; out.srs = in.srs;
    out.data.resize(static_cast<size_t>(op.Cout) * Hout * Wout);
    c.read(dst_buf, out.ptr(), out.numel());
    return out;
}

static Tensor ocl_maxpool(OCLCtx& c, const Tensor& in, int K, int S, int P) {
    const int H = in.H, W = in.W, C = in.C;
    const int Hout = (H + 2 * P - K) / S + 1;
    const int Wout = (W + 2 * P - K) / S + 1;

    cl::Buffer src_buf = c.upload(in.ptr(), in.numel());
    cl::Buffer dst_buf = c.alloc(static_cast<size_t>(C) * Hout * Wout);

    cl::Kernel k(c.prog, "maxpool2d");
    k.setArg(0, src_buf); k.setArg(1, dst_buf);
    k.setArg(2, static_cast<cl_int>(C));
    k.setArg(3, static_cast<cl_int>(H));
    k.setArg(4, static_cast<cl_int>(W));
    k.setArg(5, static_cast<cl_int>(Hout));
    k.setArg(6, static_cast<cl_int>(Wout));
    k.setArg(7, static_cast<cl_int>(K));
    k.setArg(8, static_cast<cl_int>(S));
    k.setArg(9, static_cast<cl_int>(P));
    c.queue.enqueueNDRangeKernel(k, cl::NullRange,
        cl::NDRange(round_up(C,4), round_up(Hout,4), round_up(Wout,4)),
        cl::NullRange);
    c.queue.finish();

    Tensor out;
    out.C = C; out.H = Hout; out.W = Wout;
    gt_for_conv(in.gt, S, out.gt);
    out.has_gt = in.has_gt; out.srs = in.srs;
    out.data.resize(static_cast<size_t>(C) * Hout * Wout);
    c.read(dst_buf, out.ptr(), out.numel());
    return out;
}

static Tensor ocl_upsample_nn(OCLCtx& c, const Tensor& in, int F) {
    const int C = in.C, H = in.H, W = in.W;
    const int Hout = H * F, Wout = W * F;

    cl::Buffer src_buf = c.upload(in.ptr(), in.numel());
    cl::Buffer dst_buf = c.alloc(static_cast<size_t>(C) * Hout * Wout);

    cl::Kernel k(c.prog, "upsample_nn");
    k.setArg(0, src_buf); k.setArg(1, dst_buf);
    k.setArg(2, static_cast<cl_int>(C));
    k.setArg(3, static_cast<cl_int>(H));
    k.setArg(4, static_cast<cl_int>(W));
    k.setArg(5, static_cast<cl_int>(F));
    c.queue.enqueueNDRangeKernel(k, cl::NullRange,
        cl::NDRange(round_up(C,4), round_up(Hout,4), round_up(Wout,4)),
        cl::NullRange);
    c.queue.finish();

    Tensor out;
    out.C = C; out.H = Hout; out.W = Wout;
    gt_for_upsample(in.gt, F, out.gt);
    out.has_gt = in.has_gt; out.srs = in.srs;
    out.data.resize(static_cast<size_t>(C) * Hout * Wout);
    c.read(dst_buf, out.ptr(), out.numel());
    return out;
}

// Multi-input add — currently calls eltwise_add pairwise.
static Tensor ocl_add(OCLCtx& c,
                      const std::vector<const Tensor*>& ins, Act act) {
    const size_t N = ins[0]->numel();
    // Start by uploading first input, then accumulate.
    cl::Buffer acc = c.upload(ins[0]->ptr(), N);
    cl_int act_code_val = (ins.size() == 1) ? act_code(act) : 0;  // defer act to last step

    cl::Kernel k(c.prog, "eltwise_add");
    for (size_t i = 1; i < ins.size(); ++i) {
        cl::Buffer b = c.upload(ins[i]->ptr(), N);
        cl::Buffer res = c.alloc(N);
        // Apply activation only on last add.
        cl_int a = (i + 1 == ins.size()) ? act_code(act) : 0;
        k.setArg(0, acc); k.setArg(1, b); k.setArg(2, res);
        k.setArg(3, static_cast<cl_int>(N)); k.setArg(4, a);
        c.queue.enqueueNDRangeKernel(k, cl::NullRange,
            cl::NDRange(round_up(N, 64)), cl::NullRange);
        c.queue.finish();
        acc = res;
    }
    (void)act_code_val;

    Tensor out;
    out.C = ins[0]->C; out.H = ins[0]->H; out.W = ins[0]->W;
    out.copy_meta(*ins[0]);
    out.data.resize(N);
    c.read(acc, out.ptr(), N);
    return out;
}

// Concat is a host-side memcpy — no benefit from moving to OpenCL.
static Tensor ocl_concat(const std::vector<const Tensor*>& ins) {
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

static Tensor ocl_softmax(OCLCtx& c, const Tensor& in) {
    const int C = in.C;
    const size_t plane = static_cast<size_t>(in.H) * in.W;

    cl::Buffer src_buf = c.upload(in.ptr(), in.numel());
    cl::Buffer dst_buf = c.alloc(in.numel());

    cl::Kernel k(c.prog, "softmax_channels");
    k.setArg(0, src_buf); k.setArg(1, dst_buf);
    k.setArg(2, static_cast<cl_int>(C));
    k.setArg(3, static_cast<cl_int>(plane));
    c.queue.enqueueNDRangeKernel(k, cl::NullRange,
        cl::NDRange(round_up(plane, 64)), cl::NullRange);
    c.queue.finish();

    Tensor out;
    out.C = in.C; out.H = in.H; out.W = in.W;
    out.copy_meta(in);
    out.data.resize(in.numel());
    c.read(dst_buf, out.ptr(), in.numel());
    return out;
}

// ---- dispatch --------------------------------------------------------------

Tensor ocl_execute(OCLCtx& c, const OpNode& op,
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
            return ocl_scale(c, get(op.ins[0]), op.scale_val);

        case OpType::CONV:
        case OpType::DEPTHWISE_CONV:
            return ocl_conv(c, get(op.ins[0]), op);

        case OpType::MAXPOOL:
            return ocl_maxpool(c, get(op.ins[0]), op.pool_k, op.pool_s, op.pool_p);

        case OpType::UPSAMPLE:
            return ocl_upsample_nn(c, get(op.ins[0]), op.up_scale);

        case OpType::ADD: {
            std::vector<const Tensor*> ptrs;
            ptrs.reserve(op.ins.size());
            for (auto& id : op.ins) ptrs.push_back(&get(id));
            return ocl_add(c, ptrs, op.add_act);
        }
        case OpType::CONCAT: {
            std::vector<const Tensor*> ptrs;
            ptrs.reserve(op.ins.size());
            for (auto& id : op.ins) ptrs.push_back(&get(id));
            return ocl_concat(ptrs);
        }
        case OpType::SOFTMAX:
            return ocl_softmax(c, get(op.ins[0]));
    }
    std::cerr << "unreachable op type\n"; std::exit(2);
}

#endif  // HAVE_OPENCL
