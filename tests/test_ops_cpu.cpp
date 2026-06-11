// test_ops_cpu.cpp — unit tests for every OpenMP op in ops_cpu.hpp.
//
// Each test uses a small tensor with hand-computed expected values so
// correctness is verifiable without external references.

#include "common_test.hpp"
#include "ops_cpu.hpp"

#include <cmath>
#include <vector>

// ── helpers ─────────────────────────────────────────────────────────────────

static Tensor make_tensor(int C, int H, int W, std::vector<float> vals = {}) {
    Tensor t; t.C = C; t.H = H; t.W = W;
    if (vals.empty())
        t.data.assign(static_cast<size_t>(C) * H * W, 0.0f);
    else
        t.data = std::move(vals);
    return t;
}

static OpNode make_conv_op(int Cout, int Cin, int kH, int kW,
                           int stride, int padding, Act act,
                           std::vector<float> kernel,
                           std::vector<float> bias = {}) {
    OpNode op;
    op.type = OpType::CONV;
    op.Cout = Cout; op.Cin = Cin; op.kH = kH; op.kW = kW;
    op.stride = stride; op.padding = padding;
    op.activation = act;
    op.kernel = std::move(kernel);
    if (bias.empty()) op.bias.assign(static_cast<size_t>(Cout), 0.0f);
    else              op.bias = std::move(bias);
    return op;
}

// ── scale ───────────────────────────────────────────────────────────────────

static void test_scale() {
    suite("scale");

    auto t = make_tensor(2, 3, 4, std::vector<float>(24, 3.0f));
    auto out = cpu_scale(t, 2.0f);
    CHECK_EQ(out.C, 2); CHECK_EQ(out.H, 3); CHECK_EQ(out.W, 4);
    for (float v : out.data) CHECK_NEAR(v, 6.0f, 1e-7f);

    // Scale by zero → all zeros
    auto zero = cpu_scale(t, 0.0f);
    for (float v : zero.data) CHECK_NEAR(v, 0.0f, 1e-7f);

    // Scale by negative
    auto neg = cpu_scale(t, -1.0f);
    for (float v : neg.data) CHECK_NEAR(v, -3.0f, 1e-7f);
}

// ── conv ────────────────────────────────────────────────────────────────────

static void test_conv_1x1() {
    suite("conv 1x1");

    // Identity: 1 channel → 1 channel, weight=1, bias=0
    auto in = make_tensor(1, 4, 4);
    for (int i = 0; i < 16; ++i) in.data[i] = static_cast<float>(i + 1);
    auto op = make_conv_op(1, 1, 1, 1, 1, 0, Act::NONE, {1.0f});
    auto out = cpu_conv(in, op);
    CHECK_EQ(out.C, 1); CHECK_EQ(out.H, 4); CHECK_EQ(out.W, 4);
    for (int i = 0; i < 16; ++i)
        CHECK_NEAR(out.data[i], static_cast<float>(i + 1), 1e-5f);

    // Multiply by 3
    auto op3 = make_conv_op(1, 1, 1, 1, 1, 0, Act::NONE, {3.0f});
    auto out3 = cpu_conv(in, op3);
    for (int i = 0; i < 16; ++i)
        CHECK_NEAR(out3.data[i], 3.0f * static_cast<float>(i + 1), 1e-5f);

    // With bias: output[i] = val + 10
    auto op_bias = make_conv_op(1, 1, 1, 1, 1, 0, Act::NONE, {1.0f}, {10.0f});
    auto out_bias = cpu_conv(in, op_bias);
    for (int i = 0; i < 16; ++i)
        CHECK_NEAR(out_bias.data[i], static_cast<float>(i + 11), 1e-5f);
}

static void test_conv_3x3_sum() {
    suite("conv 3x3 sum kernel");

    // 3×3 input with values 1..9, one output channel, all-ones 3×3 kernel,
    // padding=1.  Center pixel (1,1) sees all 9 values → sum=45.
    // Corner pixel (0,0) sees the 2×2 top-left block → 1+2+4+5=12.
    auto in = make_tensor(1, 3, 3);
    for (int i = 0; i < 9; ++i) in.data[i] = static_cast<float>(i + 1);

    std::vector<float> kern(9, 1.0f);
    auto op = make_conv_op(1, 1, 3, 3, 1, 1, Act::NONE, kern);
    auto out = cpu_conv(in, op);

    CHECK_EQ(out.C, 1); CHECK_EQ(out.H, 3); CHECK_EQ(out.W, 3);

    // Expected by hand (zero-padding):
    //  (0,0): 0+0+0  +0+1+2  +0+4+5  = 12
    //  (0,1): 0+0+0  +1+2+3  +4+5+6  = 21
    //  (0,2): 0+0+0  +2+3+0  +5+6+0  = 16
    //  (1,0): 0+1+2  +0+4+5  +0+7+8  = 27
    //  (1,1): 1+2+3+4+5+6+7+8+9      = 45
    //  (1,2): 2+3+0+5+6+0+8+9+0      = 33
    //  (2,0): 0+4+5  +0+7+8  +0+0+0  = 24
    //  (2,1): 4+5+6  +7+8+9  +0+0+0  = 39
    //  (2,2): 5+6+0  +8+9+0  +0+0+0  = 28
    std::vector<float> expected = {12,21,16, 27,45,33, 24,39,28};
    for (int i = 0; i < 9; ++i)
        CHECK_NEAR(out.data[i], expected[i], 1e-4f);
}

static void test_conv_stride2() {
    suite("conv stride 2");

    // 1 channel, 4×4 input [1..16], 1×1 kernel (weight=1), stride=2
    // Output size: (4-1)/2+1 = 2
    // Output picks elements at (0,0),(0,2),(2,0),(2,2) → 1,3,9,11
    auto in = make_tensor(1, 4, 4);
    for (int i = 0; i < 16; ++i) in.data[i] = static_cast<float>(i + 1);
    auto op = make_conv_op(1, 1, 1, 1, 2, 0, Act::NONE, {1.0f});
    auto out = cpu_conv(in, op);
    CHECK_EQ(out.H, 2); CHECK_EQ(out.W, 2);
    CHECK_NEAR(out.data[0], 1.0f,  1e-5f);
    CHECK_NEAR(out.data[1], 3.0f,  1e-5f);
    CHECK_NEAR(out.data[2], 9.0f,  1e-5f);
    CHECK_NEAR(out.data[3], 11.0f, 1e-5f);
}

static void test_conv_relu() {
    suite("conv relu activation");

    // 1 channel, 1×4, values [2,-3,4,-1], 1×1 kernel weight=1, relu
    auto in = make_tensor(1, 1, 4, {2.0f, -3.0f, 4.0f, -1.0f});
    auto op = make_conv_op(1, 1, 1, 1, 1, 0, Act::RELU, {1.0f});
    auto out = cpu_conv(in, op);
    CHECK_NEAR(out.data[0], 2.0f, 1e-5f);
    CHECK_NEAR(out.data[1], 0.0f, 1e-5f);
    CHECK_NEAR(out.data[2], 4.0f, 1e-5f);
    CHECK_NEAR(out.data[3], 0.0f, 1e-5f);
}

static void test_conv_relu6() {
    suite("conv relu6 activation");

    auto in = make_tensor(1, 1, 4, {-1.0f, 3.0f, 6.0f, 9.0f});
    auto op = make_conv_op(1, 1, 1, 1, 1, 0, Act::RELU6, {1.0f});
    auto out = cpu_conv(in, op);
    CHECK_NEAR(out.data[0], 0.0f, 1e-5f);
    CHECK_NEAR(out.data[1], 3.0f, 1e-5f);
    CHECK_NEAR(out.data[2], 6.0f, 1e-5f);
    CHECK_NEAR(out.data[3], 6.0f, 1e-5f);  // clamped
}

static void test_conv_multi_channel() {
    suite("conv multi-channel");

    // 2-channel input, 2-output 1×1 conv (linear projection)
    // Kernel [Cout=2, Cin=2, 1, 1] = [[2,0],[0,3]]
    // Input pixel [a, b] → output pixel [2a, 3b]
    auto in = make_tensor(2, 2, 2, {1,2,3,4,  5,6,7,8});
    //  channel 0 pixels: 1,2,3,4   channel 1 pixels: 5,6,7,8
    std::vector<float> kern = {2.0f, 0.0f,  0.0f, 3.0f}; // [out0,out1] x [in0,in1]
    auto op = make_conv_op(2, 2, 1, 1, 1, 0, Act::NONE, kern);
    auto out = cpu_conv(in, op);
    CHECK_EQ(out.C, 2); CHECK_EQ(out.H, 2); CHECK_EQ(out.W, 2);
    // out channel 0 = 2 * in_ch0 = [2,4,6,8]
    CHECK_NEAR(out.data[0], 2.0f, 1e-5f);
    CHECK_NEAR(out.data[1], 4.0f, 1e-5f);
    CHECK_NEAR(out.data[2], 6.0f, 1e-5f);
    CHECK_NEAR(out.data[3], 8.0f, 1e-5f);
    // out channel 1 = 3 * in_ch1 = [15,18,21,24]
    CHECK_NEAR(out.data[4], 15.0f, 1e-5f);
    CHECK_NEAR(out.data[5], 18.0f, 1e-5f);
}

static void test_conv_depthwise() {
    suite("conv depthwise");

    // Depthwise: each channel filtered independently.
    // 2 channels, 1×1 DW kernel. Channel 0 weight=2, channel 1 weight=3.
    auto in = make_tensor(2, 2, 2, {1,2,3,4,  5,6,7,8});
    OpNode op;
    op.type = OpType::DEPTHWISE_CONV;
    op.Cin = 2; op.Cout = 2; op.kH = 1; op.kW = 1;
    op.stride = 1; op.padding = 0; op.activation = Act::NONE;
    op.kernel = {2.0f, 3.0f};   // [Cin, kH, kW]
    op.bias   = {0.0f, 0.0f};
    auto out = cpu_conv(in, op);
    CHECK_EQ(out.C, 2);
    // ch0: *2 → [2,4,6,8]
    CHECK_NEAR(out.data[0], 2.0f, 1e-5f);
    CHECK_NEAR(out.data[3], 8.0f, 1e-5f);
    // ch1: *3 → [15,18,21,24]
    CHECK_NEAR(out.data[4], 15.0f, 1e-5f);
    CHECK_NEAR(out.data[7], 24.0f, 1e-5f);
}

// ── maxpool ─────────────────────────────────────────────────────────────────

static void test_maxpool_basic() {
    suite("maxpool 2x2 stride 2");

    //  1  2  3  4
    //  5  6  7  8
    //  9 10 11 12
    // 13 14 15 16
    auto in = make_tensor(1, 4, 4);
    for (int i = 0; i < 16; ++i) in.data[i] = static_cast<float>(i + 1);
    auto out = cpu_maxpool(in, 2, 2, 0);
    CHECK_EQ(out.C, 1); CHECK_EQ(out.H, 2); CHECK_EQ(out.W, 2);
    CHECK_NEAR(out.data[0], 6.0f,  1e-6f);  // max(1,2,5,6)
    CHECK_NEAR(out.data[1], 8.0f,  1e-6f);  // max(3,4,7,8)
    CHECK_NEAR(out.data[2], 14.0f, 1e-6f);  // max(9,10,13,14)
    CHECK_NEAR(out.data[3], 16.0f, 1e-6f);  // max(11,12,15,16)
}

static void test_maxpool_multichannel() {
    suite("maxpool multi-channel independence");

    // 2 channels, 2×2 input, pool 2×2 no pad → 1×1 per channel
    auto in = make_tensor(2, 2, 2, {1,2,3,4,  10,20,30,40});
    auto out = cpu_maxpool(in, 2, 2, 0);
    CHECK_EQ(out.C, 2); CHECK_EQ(out.H, 1); CHECK_EQ(out.W, 1);
    CHECK_NEAR(out.data[0], 4.0f,  1e-6f);
    CHECK_NEAR(out.data[1], 40.0f, 1e-6f);
}

static void test_maxpool_padding() {
    suite("maxpool with padding");

    // 1 channel, 3×3, pool 3×3 stride 2 pad 1 → output 2×2
    // Hout = (3 + 2 - 3)/2 + 1 = 2
    auto in = make_tensor(1, 3, 3);
    for (int i = 0; i < 9; ++i) in.data[i] = static_cast<float>(i + 1);
    auto out = cpu_maxpool(in, 3, 2, 1);
    CHECK_EQ(out.H, 2); CHECK_EQ(out.W, 2);
    // All four output positions see overlapping 3×3 windows covering the
    // full 3×3 input. The max of the whole input is 9.
    CHECK_NEAR(out.data[0], 5.0f, 1e-6f);  // top-left 3x3 with pad: max of visible = 5
    // Detailed check: window at (0,0): ih=-1..1, iw=-1..1 → valid (0,0)...(1,1) = 1,2,4,5 → max=5
    CHECK_NEAR(out.data[1], 6.0f, 1e-6f);  // window at (0,2): valid (0,1)...(1,2) = 2,3,5,6 → max=6
    CHECK_NEAR(out.data[2], 8.0f, 1e-6f);  // window at (2,0): valid (1,0)...(2,1) = 4,5,7,8 → max=8
    CHECK_NEAR(out.data[3], 9.0f, 1e-6f);  // window at (2,2): valid (1,1)...(2,2) = 5,6,8,9 → max=9
}

// ── upsample ────────────────────────────────────────────────────────────────

static void test_upsample_x2() {
    suite("upsample ×2 nearest");

    auto in = make_tensor(1, 2, 2, {1,2,3,4});
    auto out = cpu_upsample_nn(in, 2);
    CHECK_EQ(out.C, 1); CHECK_EQ(out.H, 4); CHECK_EQ(out.W, 4);
    std::vector<float> exp = {1,1,2,2, 1,1,2,2, 3,3,4,4, 3,3,4,4};
    for (size_t i = 0; i < 16; ++i)
        CHECK_NEAR(out.data[i], exp[i], 1e-7f);
}

static void test_upsample_x3_multichannel() {
    suite("upsample ×3 multi-channel");

    // 2 channels, 1×2 input → 2 channels, 3×6 output
    auto in = make_tensor(2, 1, 2, {10, 20,  30, 40});
    auto out = cpu_upsample_nn(in, 3);
    CHECK_EQ(out.C, 2); CHECK_EQ(out.H, 3); CHECK_EQ(out.W, 6);
    // channel 0: each pixel (10 or 20) tiled 3×3
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 6; ++col)
            CHECK_NEAR(out.data[row * 6 + col],
                       col < 3 ? 10.0f : 20.0f, 1e-7f);
}

// ── add ─────────────────────────────────────────────────────────────────────

static void test_add_basic() {
    suite("add two tensors");

    auto a = make_tensor(2, 2, 2, std::vector<float>(8, 1.0f));
    auto b = make_tensor(2, 2, 2, std::vector<float>(8, 4.0f));
    auto out = cpu_add({&a, &b}, Act::NONE);
    CHECK_EQ(out.C, 2); CHECK_EQ(out.H, 2);
    for (float v : out.data) CHECK_NEAR(v, 5.0f, 1e-6f);
}

static void test_add_three_inputs() {
    suite("add three tensors");

    auto a = make_tensor(1, 2, 2, {1,2,3,4});
    auto b = make_tensor(1, 2, 2, {10,10,10,10});
    auto c = make_tensor(1, 2, 2, {100,100,100,100});
    auto out = cpu_add({&a, &b, &c}, Act::NONE);
    CHECK_NEAR(out.data[0], 111.0f, 1e-5f);
    CHECK_NEAR(out.data[3], 114.0f, 1e-5f);
}

static void test_add_relu() {
    suite("add with relu activation");

    auto a = make_tensor(1, 1, 4, {-5.0f, 2.0f, -1.0f, 8.0f});
    auto b = make_tensor(1, 1, 4, { 3.0f, 1.0f,  0.5f, 0.0f});
    auto out = cpu_add({&a, &b}, Act::RELU);
    CHECK_NEAR(out.data[0], 0.0f, 1e-6f);  // -2 clipped
    CHECK_NEAR(out.data[1], 3.0f, 1e-6f);
    CHECK_NEAR(out.data[2], 0.0f, 1e-6f);  // -0.5 clipped
    CHECK_NEAR(out.data[3], 8.0f, 1e-6f);
}

// ── concat ───────────────────────────────────────────────────────────────────

static void test_concat_basic() {
    suite("concat basic");

    auto a = make_tensor(2, 3, 4, std::vector<float>(24, 1.0f));
    auto b = make_tensor(3, 3, 4, std::vector<float>(36, 2.0f));
    auto out = cpu_concat({&a, &b});
    CHECK_EQ(out.C, 5); CHECK_EQ(out.H, 3); CHECK_EQ(out.W, 4);
    for (size_t i = 0; i < 24; ++i) CHECK_NEAR(out.data[i], 1.0f, 1e-7f);
    for (size_t i = 24; i < 60; ++i) CHECK_NEAR(out.data[i], 2.0f, 1e-7f);
}

static void test_concat_three() {
    suite("concat three tensors");

    auto a = make_tensor(1, 2, 2, {1,1,1,1});
    auto b = make_tensor(1, 2, 2, {2,2,2,2});
    auto c = make_tensor(1, 2, 2, {3,3,3,3});
    auto out = cpu_concat({&a, &b, &c});
    CHECK_EQ(out.C, 3);
    // layout NCHW: ch0=[1,1,1,1], ch1=[2,2,2,2], ch2=[3,3,3,3]
    for (int i = 0; i < 4; ++i) CHECK_NEAR(out.data[i],    1.0f, 1e-7f);
    for (int i = 4; i < 8; ++i) CHECK_NEAR(out.data[i],    2.0f, 1e-7f);
    for (int i = 8; i < 12; ++i) CHECK_NEAR(out.data[i],   3.0f, 1e-7f);
}

// ── softmax ─────────────────────────────────────────────────────────────────

static void test_softmax_equal_logits() {
    suite("softmax equal logits");

    // C=4, all logits equal → each prob = 0.25
    auto in = make_tensor(4, 2, 2, std::vector<float>(16, 1.0f));
    auto out = cpu_softmax(in);
    CHECK_EQ(out.C, 4); CHECK_EQ(out.H, 2); CHECK_EQ(out.W, 2);
    for (float v : out.data) CHECK_NEAR(v, 0.25f, 1e-6f);
}

static void test_softmax_sums_to_one() {
    suite("softmax probabilities sum to 1");

    // C=3, varied logits
    auto in = make_tensor(3, 1, 2, {0.5f, -1.0f,  2.0f, 0.0f,  -0.5f, 3.0f});
    auto out = cpu_softmax(in);
    const int plane = 2;
    for (int p = 0; p < plane; ++p) {
        float s = 0.0f;
        for (int c = 0; c < 3; ++c) s += out.data[c * plane + p];
        CHECK_NEAR(s, 1.0f, 1e-6f);
        // all probs in (0,1)
        for (int c = 0; c < 3; ++c) {
            CHECK(out.data[c * plane + p] > 0.0f);
            CHECK(out.data[c * plane + p] < 1.0f);
        }
    }
}

static void test_softmax_large_logits() {
    suite("softmax numerical stability (large logits)");

    // Without the max-subtraction trick, exp(1000) overflows.
    // With it, result should still be close to [0, 1] for [−1000, 1000].
    auto in = make_tensor(2, 1, 1, {-1000.0f, 1000.0f});
    auto out = cpu_softmax(in);
    CHECK_NEAR(out.data[0], 0.0f, 1e-6f);
    CHECK_NEAR(out.data[1], 1.0f, 1e-6f);
}

static void test_softmax_two_class() {
    suite("softmax 2-class known values");

    // logits [0, ln(3)] → probs [0.25, 0.75]
    float ln3 = std::log(3.0f);
    auto in = make_tensor(2, 1, 1, {0.0f, ln3});
    auto out = cpu_softmax(in);
    CHECK_NEAR(out.data[0], 0.25f, 1e-5f);
    CHECK_NEAR(out.data[1], 0.75f, 1e-5f);
}

// ── geotransform propagation ─────────────────────────────────────────────────

static void test_gt_conv_stride() {
    suite("geotransform: conv stride scales pixel size");

    double in_gt[6]  = {100.0, 1.0, 0.0, 200.0, 0.0, -1.0};
    double out_gt[6] = {};
    gt_for_conv(in_gt, 2, out_gt);
    CHECK_NEAR(out_gt[0], 100.0, 1e-9);  // origin preserved
    CHECK_NEAR(out_gt[3], 200.0, 1e-9);
    CHECK_NEAR(out_gt[1], 2.0,   1e-9);  // pixel width doubled
    CHECK_NEAR(out_gt[5], -2.0,  1e-9);  // pixel height doubled (negative)
}

static void test_gt_upsample() {
    suite("geotransform: upsample shrinks pixel size");

    double in_gt[6]  = {0.0, 2.0, 0.0, 0.0, 0.0, -2.0};
    double out_gt[6] = {};
    gt_for_upsample(in_gt, 4, out_gt);
    CHECK_NEAR(out_gt[1], 0.5,  1e-9);
    CHECK_NEAR(out_gt[5], -0.5, 1e-9);
}

// ── f16 decoder ─────────────────────────────────────────────────────────────

static void test_f16_decode() {
    suite("f16 → f32 conversion");

    // Write known f16 bit patterns to a temp file and decode them.
    // 1.0f in f16 = 0x3C00
    // 0.5f in f16 = 0x3800
    // -2.0f in f16 = 0xC000
    // 0.0f in f16 = 0x0000
    static const uint16_t raw[] = {0x3C00, 0x3800, 0xC000, 0x0000};
    std::string tmppath = "/tmp/gdal_unet_test_f16.bin";
    {
        FILE* f = std::fopen(tmppath.c_str(), "wb");
        std::fwrite(raw, 2, 4, f);
        std::fclose(f);
    }
    auto vals = read_raw_f16(tmppath, 4);
    CHECK_NEAR(vals[0],  1.0f, 1e-6f);
    CHECK_NEAR(vals[1],  0.5f, 1e-6f);
    CHECK_NEAR(vals[2], -2.0f, 1e-6f);
    CHECK_NEAR(vals[3],  0.0f, 1e-6f);
    std::remove(tmppath.c_str());
}

// ── main ────────────────────────────────────────────────────────────────────

int main() {
    test_scale();
    test_conv_1x1();
    test_conv_3x3_sum();
    test_conv_stride2();
    test_conv_relu();
    test_conv_relu6();
    test_conv_multi_channel();
    test_conv_depthwise();
    test_maxpool_basic();
    test_maxpool_multichannel();
    test_maxpool_padding();
    test_upsample_x2();
    test_upsample_x3_multichannel();
    test_add_basic();
    test_add_three_inputs();
    test_add_relu();
    test_concat_basic();
    test_concat_three();
    test_softmax_equal_logits();
    test_softmax_sums_to_one();
    test_softmax_large_logits();
    test_softmax_two_class();
    test_gt_conv_stride();
    test_gt_upsample();
    test_f16_decode();
    return test_summary();
}
