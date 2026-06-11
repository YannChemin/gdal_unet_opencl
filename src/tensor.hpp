// tensor.hpp — in-memory float32 tensor with GDAL spatial metadata (NCHW).
#pragma once

#include <cstring>
#include <vector>

// Forward-declare to avoid pulling all GDAL headers everywhere.
class OGRSpatialReference;

struct Tensor {
    int C = 0, H = 0, W = 0;
    double gt[6] = {0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    bool has_gt = false;
    const OGRSpatialReference* srs = nullptr;
    std::vector<float> data;  // NCHW, contiguous

    float*       ptr()       { return data.data(); }
    const float* ptr() const { return data.data(); }
    size_t       numel() const { return data.size(); }
    bool         empty() const { return data.empty(); }

    // Copy spatial metadata from another tensor (for ops that preserve CRS).
    void copy_meta(const Tensor& src) {
        std::memcpy(gt, src.gt, sizeof(gt));
        has_gt = src.has_gt;
        srs = src.srs;
    }
};
