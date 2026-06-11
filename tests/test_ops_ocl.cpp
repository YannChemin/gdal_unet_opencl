// test_ops_ocl.cpp — compare OpenCL ops against CPU reference values.
//
// For each op: run CPU, run OCL, assert outputs agree within 1e-4.
// Only compiled/run when HAVE_OPENCL is set.

#ifdef HAVE_OPENCL

#include "common_test.hpp"
#include "ops_cpu.hpp"
#include "ops_ocl.hpp"

#include <cmath>
#include <vector>

static OCLCtx g_ocl;

static Tensor make_t(int C, int H, int W, std::vector<float> vals = {}) {
    Tensor t; t.C = C; t.H = H; t.W = W;
    if (vals.empty()) t.data.assign(static_cast<size_t>(C)*H*W, 0.0f);
    else              t.data = std::move(vals);
    return t;
}

// Compare two tensors element-by-element within tolerance.
static void assert_tensors_close(const Tensor& cpu, const Tensor& ocl,
                                 float tol, const char* label) {
    CHECK_EQ(cpu.C, ocl.C);
    CHECK_EQ(cpu.H, ocl.H);
    CHECK_EQ(cpu.W, ocl.W);
    for (size_t i = 0; i < cpu.numel(); ++i) {
        if (std::abs(cpu.data[i] - ocl.data[i]) > tol) {
            std::cerr << "  NEAR-FAIL [" << label << "] at i=" << i
                      << " cpu=" << cpu.data[i]
                      << " ocl=" << ocl.data[i]
                      << " diff=" << std::abs(cpu.data[i] - ocl.data[i]) << "\n";
            ++g_fail;
            return;
        }
    }
    ++g_pass;
}
#define CMP(cpu_out, ocl_out, tol) \
    assert_tensors_close(cpu_out, ocl_out, tol, g_suite)

// ── scale ───────────────────────────────────────────────────────────────────

static void test_ocl_scale() {
    suite("OCL scale");
    auto in = make_t(3, 8, 8);
    for (size_t i = 0; i < in.numel(); ++i) in.data[i] = static_cast<float>(i) * 0.1f;

    std::unordered_map<std::string,Tensor> store; store["x"] = in;
    OpNode op; op.type = OpType::SCALE; op.ins = {"x"}; op.scale_val = 2.5f;

    auto cpu_out = cpu_execute(op, store);
    auto ocl_out = ocl_execute(g_ocl, op, store);
    CMP(cpu_out, ocl_out, 1e-5f);
}

// ── conv 1×1 ────────────────────────────────────────────────────────────────

static void test_ocl_conv_1x1() {
    suite("OCL conv 1x1");
    auto in = make_t(4, 8, 8);
    for (size_t i = 0; i < in.numel(); ++i) in.data[i] = static_cast<float>(i % 7) - 3.0f;

    std::unordered_map<std::string,Tensor> store; store["x"] = in;
    OpNode op;
    op.type = OpType::CONV; op.ins = {"x"};
    op.Cin = 4; op.Cout = 2; op.kH = 1; op.kW = 1;
    op.stride = 1; op.padding = 0; op.activation = Act::RELU;
    // Kernel [2, 4, 1, 1]: two arbitrary filters
    op.kernel = {1, -1, 0.5f, -0.5f,   0.25f, 0.75f, -0.25f, -0.75f};
    op.bias   = {0.1f, -0.1f};

    auto cpu_out = cpu_execute(op, store);
    auto ocl_out = ocl_execute(g_ocl, op, store);
    CMP(cpu_out, ocl_out, 2e-4f);  // slightly relaxed: fp order may differ
}

// ── conv 3×3 with padding ────────────────────────────────────────────────────

static void test_ocl_conv_3x3() {
    suite("OCL conv 3x3 stride 1 pad 1");
    auto in = make_t(2, 16, 16);
    for (size_t i = 0; i < in.numel(); ++i) in.data[i] = (static_cast<float>(i) / 100.0f) - 2.0f;

    std::unordered_map<std::string,Tensor> store; store["x"] = in;
    OpNode op;
    op.type = OpType::CONV; op.ins = {"x"};
    op.Cin = 2; op.Cout = 4; op.kH = 3; op.kW = 3;
    op.stride = 1; op.padding = 1; op.activation = Act::RELU;
    op.kernel.resize(4 * 2 * 9);
    op.bias.resize(4, 0.0f);
    for (size_t i = 0; i < op.kernel.size(); ++i)
        op.kernel[i] = (static_cast<float>(i % 5) - 2.0f) * 0.1f;

    auto cpu_out = cpu_execute(op, store);
    auto ocl_out = ocl_execute(g_ocl, op, store);
    CMP(cpu_out, ocl_out, 5e-4f);
}

// ── depthwise conv ───────────────────────────────────────────────────────────

static void test_ocl_depthwise() {
    suite("OCL depthwise conv");
    auto in = make_t(4, 8, 8);
    for (size_t i = 0; i < in.numel(); ++i) in.data[i] = static_cast<float>(i % 11) * 0.2f;

    std::unordered_map<std::string,Tensor> store; store["x"] = in;
    OpNode op;
    op.type = OpType::DEPTHWISE_CONV; op.ins = {"x"};
    op.Cin = 4; op.Cout = 4; op.kH = 3; op.kW = 3;
    op.stride = 1; op.padding = 1; op.activation = Act::NONE;
    op.kernel.resize(4 * 9);
    op.bias.resize(4, 0.0f);
    for (size_t i = 0; i < op.kernel.size(); ++i)
        op.kernel[i] = (static_cast<float>(i % 3) - 1.0f) * 0.5f;

    auto cpu_out = cpu_execute(op, store);
    auto ocl_out = ocl_execute(g_ocl, op, store);
    CMP(cpu_out, ocl_out, 5e-4f);
}

// ── maxpool ─────────────────────────────────────────────────────────────────

static void test_ocl_maxpool() {
    suite("OCL maxpool 3x3 stride 2 pad 1");
    auto in = make_t(4, 16, 16);
    for (size_t i = 0; i < in.numel(); ++i)
        in.data[i] = static_cast<float>(i % 13) - 6.0f;

    std::unordered_map<std::string,Tensor> store; store["x"] = in;
    OpNode op;
    op.type = OpType::MAXPOOL; op.ins = {"x"};
    op.pool_k = 3; op.pool_s = 2; op.pool_p = 1;

    auto cpu_out = cpu_execute(op, store);
    auto ocl_out = ocl_execute(g_ocl, op, store);
    CMP(cpu_out, ocl_out, 1e-6f);  // exact for max
}

// ── upsample ────────────────────────────────────────────────────────────────

static void test_ocl_upsample() {
    suite("OCL upsample ×2");
    auto in = make_t(3, 8, 8);
    for (size_t i = 0; i < in.numel(); ++i) in.data[i] = static_cast<float>(i);

    std::unordered_map<std::string,Tensor> store; store["x"] = in;
    OpNode op;
    op.type = OpType::UPSAMPLE; op.ins = {"x"}; op.up_scale = 2;

    auto cpu_out = cpu_execute(op, store);
    auto ocl_out = ocl_execute(g_ocl, op, store);
    CMP(cpu_out, ocl_out, 1e-6f);  // exact copies
}

// ── add ─────────────────────────────────────────────────────────────────────

static void test_ocl_add() {
    suite("OCL add with relu");
    auto a = make_t(2, 8, 8);
    auto b = make_t(2, 8, 8);
    for (size_t i = 0; i < a.numel(); ++i) { a.data[i] = static_cast<float>(i % 7) - 3.0f; b.data[i] = 1.5f; }

    std::unordered_map<std::string,Tensor> store; store["a"] = a; store["b"] = b;
    OpNode op;
    op.type = OpType::ADD; op.ins = {"a","b"}; op.add_act = Act::RELU;

    auto cpu_out = cpu_execute(op, store);
    auto ocl_out = ocl_execute(g_ocl, op, store);
    CMP(cpu_out, ocl_out, 1e-5f);
}

// ── concat ───────────────────────────────────────────────────────────────────

static void test_ocl_concat() {
    suite("OCL concat (host-side, exact)");
    auto a = make_t(3, 4, 4, std::vector<float>(48, 1.0f));
    auto b = make_t(2, 4, 4, std::vector<float>(32, 2.0f));

    std::unordered_map<std::string,Tensor> store; store["a"] = a; store["b"] = b;
    OpNode op; op.type = OpType::CONCAT; op.ins = {"a","b"};

    auto cpu_out = cpu_execute(op, store);
    auto ocl_out = ocl_execute(g_ocl, op, store);
    CMP(cpu_out, ocl_out, 0.0f);
}

// ── softmax ─────────────────────────────────────────────────────────────────

static void test_ocl_softmax() {
    suite("OCL softmax");
    auto in = make_t(4, 8, 8);
    for (size_t i = 0; i < in.numel(); ++i) in.data[i] = (static_cast<float>(i % 9) - 4.0f) * 0.3f;

    std::unordered_map<std::string,Tensor> store; store["x"] = in;
    OpNode op; op.type = OpType::SOFTMAX; op.ins = {"x"};

    auto cpu_out = cpu_execute(op, store);
    auto ocl_out = ocl_execute(g_ocl, op, store);
    CMP(cpu_out, ocl_out, 2e-5f);
}

// ── main ────────────────────────────────────────────────────────────────────

int main() {
    if (!ocl_ctx_init(g_ocl, false)) {
        std::cerr << "[skip] no OpenCL device found — skipping OCL tests\n";
        return 0;  // not a failure; OpenCL may be absent on CI
    }

    test_ocl_scale();
    test_ocl_conv_1x1();
    test_ocl_conv_3x3();
    test_ocl_depthwise();
    test_ocl_maxpool();
    test_ocl_upsample();
    test_ocl_add();
    test_ocl_concat();
    test_ocl_softmax();
    return test_summary();
}

#else

int main() {
    std::cerr << "[skip] HAVE_OPENCL not set\n";
    return 0;
}

#endif  // HAVE_OPENCL
