// gdal-unet-infer — single-process U-Net inference over GeoTIFFs.
//
// Replaces the 135-subprocess bash pipeline from gdal-conv2d with one
// in-process execution loop, keeping all intermediate tensors in RAM.
// Uses OpenCL (GPU → CPU/PoCL fallback) for compute; drops to OpenMP
// if no OpenCL platform is present.
//
// Usage:
//   gdal-unet-infer --weights <dir> --in <scene.tif> --out <probs.tif>
//                   [--dump <layer_id>=<path.tif>]...
//                   [--device auto|gpu|cpu|omp]
//                   [--threads N]
//
// The weights dir must contain graph.json (emitted by `gdal-unet export`).

#include "common.hpp"
#include "gdal_io.hpp"
#include "graph.hpp"
#include "ops_cpu.hpp"
#include "tensor.hpp"

#ifdef HAVE_OPENCL
#include "ops_ocl.hpp"
#endif

#include <gdal.h>
#include <omp.h>

#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

// ---- arg parsing -----------------------------------------------------------

struct Args {
    std::string weights_dir;
    std::string in_path;
    std::string out_path;
    std::unordered_map<std::string, std::string> dumps;  // layer_id → path
    std::string device = "auto";   // auto|gpu|cpu|omp
    int threads = 0;
    std::vector<std::string> co_opts;
};

static void usage() {
    std::cerr <<
      "Usage: gdal-unet-infer --weights <dir> --in <scene.tif> --out <probs.tif>\n"
      "       [--dump <layer_id>=<path.tif>]...\n"
      "       [--device auto|gpu|cpu|omp]  (default: auto)\n"
      "       [--threads N]               (OpenMP threads; 0=hardware concurrency)\n"
      "       [--co KEY=VAL]              (GDAL creation options for output TIFs)\n"
      "\n"
      "  --device auto  try GPU OpenCL, then CPU OpenCL (PoCL), then OpenMP\n"
      "  --device gpu   require GPU OpenCL\n"
      "  --device cpu   use CPU OpenCL (PoCL)\n"
      "  --device omp   bypass OpenCL, use OpenMP only\n";
}

static Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto need = [&]() -> std::string {
            if (i + 1 >= argc) { usage(); std::exit(2); }
            return std::string(argv[++i]);
        };
        if      (s == "--weights") a.weights_dir = need();
        else if (s == "--in")      a.in_path     = need();
        else if (s == "--out")     a.out_path    = need();
        else if (s == "--device")  a.device      = need();
        else if (s == "--threads") a.threads     = std::stoi(need());
        else if (s == "--co")      a.co_opts.push_back(need());
        else if (s == "--dump") {
            std::string spec = need();
            auto eq = spec.find('=');
            if (eq == std::string::npos) {
                std::cerr << "--dump requires layer_id=path\n"; std::exit(2);
            }
            a.dumps[spec.substr(0, eq)] = spec.substr(eq + 1);
        }
        else if (s == "-h" || s == "--help") { usage(); std::exit(0); }
        else { std::cerr << "unknown arg: " << s << "\n"; usage(); std::exit(2); }
    }
    if (a.weights_dir.empty() || a.in_path.empty() || a.out_path.empty()) {
        usage(); std::exit(2);
    }
    return a;
}

// ---- main ------------------------------------------------------------------

int main(int argc, char** argv) {
    Args a = parse_args(argc, argv);

    if (a.threads > 0) omp_set_num_threads(a.threads);
    GDALAllRegister();

    // ---- Load graph and input ----
    std::string graph_path = a.weights_dir + "/graph.json";
    std::cerr << "[infer] loading graph: " << graph_path << "\n";
    Graph graph = load_graph(graph_path, a.weights_dir);
    std::cerr << "[infer] arch=" << graph.arch
              << "  ops=" << graph.ops.size() << "\n";

    std::cerr << "[infer] loading input: " << a.in_path << "\n";
    Tensor input = load_geotiff(a.in_path);
    std::cerr << "[infer] input: C=" << input.C
              << " H=" << input.H << " W=" << input.W << "\n";

    // ---- Choose backend ----
    bool use_ocl = false;
#ifdef HAVE_OPENCL
    OCLCtx ocl_ctx;
    if (a.device != "omp") {
        bool prefer_gpu = (a.device == "auto" || a.device == "gpu");
        use_ocl = ocl_ctx_init(ocl_ctx, prefer_gpu);
        if (!use_ocl && a.device == "gpu") {
            std::cerr << "[infer] GPU requested but not available\n"; return 1;
        }
        if (!use_ocl)
            std::cerr << "[infer] OpenCL unavailable, falling back to OpenMP\n";
    }
#else
    (void)use_ocl;
#endif

    // ---- Build reference counts (for tensor GC) ----
    auto rc = ref_counts(graph);
    // Mark dumped tensors as extra-referenced so they survive until written.
    for (auto& [id, _] : a.dumps) rc[id]++;

    // ---- Tensor store ----
    std::unordered_map<std::string, Tensor> store;
    store[graph.input_id] = std::move(input);

    // ---- Execution loop ----
    auto t_start = std::chrono::steady_clock::now();
    int step = 0;

    for (const auto& op : graph.ops) {
        ++step;
        std::cerr << "[" << step << "/" << graph.ops.size() << "] "
                  << op.id << " (" ;
        switch (op.type) {
            case OpType::SCALE:         std::cerr << "scale"; break;
            case OpType::CONV:          std::cerr << "conv"; break;
            case OpType::DEPTHWISE_CONV:std::cerr << "dw_conv"; break;
            case OpType::MAXPOOL:       std::cerr << "maxpool"; break;
            case OpType::UPSAMPLE:      std::cerr << "upsample"; break;
            case OpType::ADD:           std::cerr << "add"; break;
            case OpType::CONCAT:        std::cerr << "concat"; break;
            case OpType::SOFTMAX:       std::cerr << "softmax"; break;
        }
        std::cerr << ")\n";

        Tensor out;
#ifdef HAVE_OPENCL
        if (use_ocl) {
            out = ocl_execute(ocl_ctx, op, store);
        } else {
            out = cpu_execute(op, store);
        }
#else
        out = cpu_execute(op, store);
#endif

        // Optional dump.
        auto dit = a.dumps.find(op.id);
        if (dit != a.dumps.end()) {
            std::cerr << "[infer] dumping " << op.id << " → " << dit->second << "\n";
            save_geotiff(dit->second, out, a.co_opts);
        }

        store[op.id] = std::move(out);

        // Release consumed inputs when their refcount reaches zero.
        for (const auto& in_id : op.ins) {
            auto it = rc.find(in_id);
            if (it != rc.end() && --it->second == 0) {
                store.erase(in_id);
            }
        }
    }

    // ---- Write output ----
    auto it = store.find(graph.output_id);
    if (it == store.end()) {
        std::cerr << "[infer] output tensor '" << graph.output_id << "' not found\n";
        return 1;
    }
    std::cerr << "[infer] writing output: " << a.out_path << "\n";
    save_geotiff(a.out_path, it->second, a.co_opts);

    auto t_end = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t_end - t_start).count();
    std::cerr << "[infer] done in " << elapsed << " s\n";
    return 0;
}
