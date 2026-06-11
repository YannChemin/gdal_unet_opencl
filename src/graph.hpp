// graph.hpp — Op graph loaded from graph.json (emitted by `gdal-unet export`).
//
// All weights are loaded into host memory at parse time.
// Execution order in Graph::ops is topologically sorted (guaranteed by
// the Python emitter which writes ops in data-flow order).
#pragma once

#include "common.hpp"
#include "tensor.hpp"

#include <cpl_json.h>

#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

enum class OpType {
    SCALE, CONV, DEPTHWISE_CONV, MAXPOOL, UPSAMPLE, ADD, CONCAT, SOFTMAX
};

struct OpNode {
    std::string id;
    OpType      type;
    std::vector<std::string> ins;  // input tensor IDs

    // ---- conv / depthwise_conv ----
    int  Cout = 0, Cin = 0, kH = 0, kW = 0;
    int  stride = 1, padding = 0;
    Act  activation = Act::NONE;
    std::vector<float> kernel;     // [Cout, Cin, kH, kW] or [Cin, kH, kW] for dw
    std::vector<float> bias;       // [Cout]

    // ---- maxpool ----
    int pool_k = 0, pool_s = 1, pool_p = 0;

    // ---- scale ----
    float scale_val = 1.0f;

    // ---- upsample ----
    int up_scale = 2;

    // ---- add ----
    Act add_act = Act::NONE;
};

struct Graph {
    std::string              arch;
    std::string              input_id  = "_INPUT";
    std::string              output_id = "_OUTPUT";
    std::vector<OpNode>      ops;
};

// ---- helpers ---------------------------------------------------------------

static std::vector<float> load_weights(const std::string& wdir,
                                       const CPLJSONObject& node,
                                       const std::string& key,
                                       size_t expected) {
    std::string rel = node.GetString(key, "");
    if (rel.empty()) return std::vector<float>(expected, 0.0f);
    return read_raw_f16(wdir + "/" + rel, expected);
}

// ---- public ----------------------------------------------------------------

inline Graph load_graph(const std::string& json_path,
                        const std::string& weights_dir) {
    CPLJSONDocument doc;
    if (!doc.Load(json_path)) {
        std::cerr << "cannot load graph: " << json_path << "\n"; std::exit(2);
    }
    auto root = doc.GetRoot();

    Graph g;
    g.arch      = root.GetString("arch", "unknown");
    g.input_id  = root.GetString("input",  "_INPUT");
    g.output_id = root.GetString("output", "_OUTPUT");

    auto ops = root.GetArray("ops");
    g.ops.reserve(ops.Size());

    for (const auto& node : ops) {
        OpNode op;
        op.id  = node.GetString("id", "");
        std::string type_s = node.GetString("op", "");

        // -- ins
        auto in_arr = node.GetArray("in");
        for (const auto& v : in_arr) op.ins.push_back(v.ToString());

        if (type_s == "scale") {
            op.type      = OpType::SCALE;
            op.scale_val = static_cast<float>(node.GetDouble("scale", 1.0));

        } else if (type_s == "conv" || type_s == "depthwise_conv") {
            op.type    = (type_s == "depthwise_conv") ? OpType::DEPTHWISE_CONV : OpType::CONV;
            op.Cout    = node.GetInteger("Cout", 0);
            op.Cin     = node.GetInteger("Cin",  0);
            op.kH      = node.GetInteger("kH",   1);
            op.kW      = node.GetInteger("kW",   1);
            op.stride  = node.GetInteger("stride",  1);
            op.padding = node.GetInteger("padding", 0);
            op.activation = parse_act(node.GetString("activation", "none"));

            size_t kn = (op.type == OpType::DEPTHWISE_CONV)
                ? static_cast<size_t>(op.Cin) * op.kH * op.kW
                : static_cast<size_t>(op.Cout) * op.Cin * op.kH * op.kW;
            op.kernel = load_weights(weights_dir, node, "kernel", kn);

            // BN params arrive as bn_a / bn_b (already folded by exporter).
            std::string bn_a_rel = node.GetString("bn_a", "");
            std::string bn_b_rel = node.GetString("bn_b", "");
            std::string bias_rel = node.GetString("bias",  "");

            if (!bn_a_rel.empty()) {
                // bn_a scales each output kernel; bn_b is the additive bias.
                // The exporter already multiplied kernel weights by bn_a, so
                // we just need bn_b as the bias vector.
                auto bn_a = read_raw_f16(weights_dir + "/" + bn_a_rel,
                                         static_cast<size_t>(op.Cout));
                auto bn_b = read_raw_f16(weights_dir + "/" + bn_b_rel,
                                         static_cast<size_t>(op.Cout));
                // Fold bn_a into kernel weights (same fold as the exporter does).
                size_t per_oc = kn / static_cast<size_t>(op.Cout);
                for (int oc = 0; oc < op.Cout; ++oc) {
                    float* w = &op.kernel[static_cast<size_t>(oc) * per_oc];
                    for (size_t i = 0; i < per_oc; ++i) w[i] *= bn_a[oc];
                }
                op.bias = std::vector<float>(bn_b.begin(), bn_b.end());
            } else if (!bias_rel.empty()) {
                op.bias = read_raw_f16(weights_dir + "/" + bias_rel,
                                       static_cast<size_t>(op.Cout));
            } else {
                op.bias.assign(static_cast<size_t>(op.Cout), 0.0f);
            }

        } else if (type_s == "maxpool") {
            op.type   = OpType::MAXPOOL;
            op.pool_k = node.GetInteger("kernel_size", 2);
            op.pool_s = node.GetInteger("stride",      1);
            op.pool_p = node.GetInteger("padding",     0);

        } else if (type_s == "upsample") {
            op.type     = OpType::UPSAMPLE;
            op.up_scale = node.GetInteger("scale", 2);

        } else if (type_s == "add") {
            op.type    = OpType::ADD;
            op.add_act = parse_act(node.GetString("activation", "none"));

        } else if (type_s == "concat") {
            op.type = OpType::CONCAT;

        } else if (type_s == "softmax") {
            op.type = OpType::SOFTMAX;

        } else {
            std::cerr << "unknown op type: " << type_s << "\n"; std::exit(2);
        }

        g.ops.push_back(std::move(op));
    }

    return g;
}

// Compute reference counts: how many future ops consume each tensor.
inline std::unordered_map<std::string, int> ref_counts(const Graph& g) {
    std::unordered_map<std::string, int> rc;
    // Keep the output alive until the end.
    rc[g.output_id] = 1;
    for (const auto& op : g.ops)
        for (const auto& in : op.ins) rc[in]++;
    return rc;
}
