// test_graph_load.cpp — verify graph.json parsing via load_graph().
//
// Tests use a temporary in-process graph.json that doesn't reference any
// weight .bin files (only scale, add, concat, softmax ops are used, which
// need no weights).

#include "common_test.hpp"
#include "graph.hpp"

#include <gdal.h>
#include <cstdio>
#include <fstream>
#include <string>
#include <unordered_map>

// Write JSON to a temp file and return its path.
static std::string write_tmp_json(const std::string& content) {
    std::string path = "/tmp/gdal_unet_test_graph.json";
    std::ofstream f(path);
    f << content;
    return path;
}

// ── scale op ────────────────────────────────────────────────────────────────

static void test_scale_op() {
    suite("graph: scale op");

    auto path = write_tmp_json(R"({
  "arch": "test",
  "input": "_INPUT",
  "output": "_OUTPUT",
  "ops": [
    {"id": "pre", "op": "scale", "in": ["_INPUT"], "scale": 0.00392156862745098},
    {"id": "_OUTPUT", "op": "softmax", "in": ["pre"]}
  ]
})");

    Graph g = load_graph(path, "/tmp");
    CHECK_EQ(g.arch,      std::string("test"));
    CHECK_EQ(g.input_id,  std::string("_INPUT"));
    CHECK_EQ(g.output_id, std::string("_OUTPUT"));
    CHECK_EQ((int)g.ops.size(), 2);

    auto& op0 = g.ops[0];
    CHECK_EQ(op0.id,   std::string("pre"));
    CHECK(op0.type == OpType::SCALE);
    CHECK_EQ((int)op0.ins.size(), 1);
    CHECK_EQ(op0.ins[0], std::string("_INPUT"));
    CHECK_NEAR(op0.scale_val, 1.0f / 255.0f, 1e-8f);

    auto& op1 = g.ops[1];
    CHECK_EQ(op1.id, std::string("_OUTPUT"));
    CHECK(op1.type == OpType::SOFTMAX);
    CHECK_EQ(op1.ins[0], std::string("pre"));

    std::remove(path.c_str());
}

// ── maxpool op ──────────────────────────────────────────────────────────────

static void test_maxpool_op() {
    suite("graph: maxpool op");

    auto path = write_tmp_json(R"({
  "arch": "test", "input": "_INPUT", "output": "mp",
  "ops": [
    {"id": "mp", "op": "maxpool", "in": ["_INPUT"],
     "kernel_size": 3, "stride": 2, "padding": 1}
  ]
})");

    Graph g = load_graph(path, "/tmp");
    CHECK_EQ((int)g.ops.size(), 1);
    auto& op = g.ops[0];
    CHECK(op.type == OpType::MAXPOOL);
    CHECK_EQ(op.pool_k, 3);
    CHECK_EQ(op.pool_s, 2);
    CHECK_EQ(op.pool_p, 1);
    std::remove(path.c_str());
}

// ── upsample op ─────────────────────────────────────────────────────────────

static void test_upsample_op() {
    suite("graph: upsample op");

    auto path = write_tmp_json(R"({
  "arch": "test", "input": "_INPUT", "output": "up",
  "ops": [
    {"id": "up", "op": "upsample", "in": ["_INPUT"], "scale": 4, "method": "nearest"}
  ]
})");

    Graph g = load_graph(path, "/tmp");
    auto& op = g.ops[0];
    CHECK(op.type == OpType::UPSAMPLE);
    CHECK_EQ(op.up_scale, 4);
    std::remove(path.c_str());
}

// ── add op ───────────────────────────────────────────────────────────────────

static void test_add_op() {
    suite("graph: add op with activation");

    auto path = write_tmp_json(R"({
  "arch": "test", "input": "a", "output": "res",
  "ops": [
    {"id": "res", "op": "add", "in": ["a", "b"], "activation": "relu"}
  ]
})");

    Graph g = load_graph(path, "/tmp");
    auto& op = g.ops[0];
    CHECK(op.type == OpType::ADD);
    CHECK_EQ((int)op.ins.size(), 2);
    CHECK_EQ(op.ins[0], std::string("a"));
    CHECK_EQ(op.ins[1], std::string("b"));
    CHECK(op.add_act == Act::RELU);
    std::remove(path.c_str());
}

// ── concat op ────────────────────────────────────────────────────────────────

static void test_concat_op() {
    suite("graph: concat op");

    auto path = write_tmp_json(R"({
  "arch": "test", "input": "a", "output": "cat",
  "ops": [
    {"id": "cat", "op": "concat", "in": ["a", "b", "c"]}
  ]
})");

    Graph g = load_graph(path, "/tmp");
    auto& op = g.ops[0];
    CHECK(op.type == OpType::CONCAT);
    CHECK_EQ((int)op.ins.size(), 3);
    CHECK_EQ(op.ins[2], std::string("c"));
    std::remove(path.c_str());
}

// ── multi-op graph + ref_counts ──────────────────────────────────────────────

static void test_refcounts() {
    suite("graph: reference counting");

    // Graph: pre → [a, b] → add → out
    // "pre" is used twice (by both a and b).
    auto path = write_tmp_json(R"({
  "arch": "test", "input": "_INPUT", "output": "out",
  "ops": [
    {"id": "pre",  "op": "scale",   "in": ["_INPUT"], "scale": 1.0},
    {"id": "a",    "op": "softmax", "in": ["pre"]},
    {"id": "b",    "op": "softmax", "in": ["pre"]},
    {"id": "out",  "op": "add",     "in": ["a", "b"], "activation": "none"}
  ]
})");

    Graph g = load_graph(path, "/tmp");
    auto rc = ref_counts(g);

    // "pre" used by ops a and b → refcount 2
    CHECK_EQ(rc.at("pre"), 2);
    // "a" used only by add op → 1
    CHECK_EQ(rc.at("a"), 1);
    // "b" same
    CHECK_EQ(rc.at("b"), 1);
    // "_INPUT" used by pre → 1
    CHECK_EQ(rc.at("_INPUT"), 1);
    // "out" is the output, pinned to 1 by ref_counts
    CHECK_EQ(rc.at("out"), 1);
    std::remove(path.c_str());
}

// ── conv activations parsed correctly ───────────────────────────────────────

static void test_conv_activations() {
    suite("graph: conv activation strings");

    // We can't load conv without weights, so just test parse_act directly.
    CHECK(parse_act("none")    == Act::NONE);
    CHECK(parse_act("relu")    == Act::RELU);
    CHECK(parse_act("relu6")   == Act::RELU6);
    CHECK(parse_act("swish")   == Act::SWISH);
    CHECK(parse_act("silu")    == Act::SWISH);
    CHECK(parse_act("gelu")    == Act::GELU);
    CHECK(parse_act("hswish")  == Act::HSWISH);
    CHECK(parse_act("sigmoid") == Act::SIGMOID);
}

// ── fixture: tiny_graph.json ──────────────────────────────────────────────

static void test_fixture_graph() {
    suite("graph: fixtures/tiny_graph.json");

    std::string path = FIXTURES_DIR "/tiny_graph.json";
    Graph g = load_graph(path, "/tmp");
    CHECK(g.ops.size() >= 2);
    // First op must be scale
    CHECK(g.ops[0].type == OpType::SCALE);
    // Last op must be softmax
    CHECK(g.ops.back().type == OpType::SOFTMAX);
}

// ── main ─────────────────────────────────────────────────────────────────────

int main() {
    GDALAllRegister();  // needed by CPLJSONDocument
    test_scale_op();
    test_maxpool_op();
    test_upsample_op();
    test_add_op();
    test_concat_op();
    test_refcounts();
    test_conv_activations();
    test_fixture_graph();
    return test_summary();
}
