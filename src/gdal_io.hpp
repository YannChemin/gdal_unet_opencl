// gdal_io.hpp — load / save full-image Tensors via GDAL (Float16 on disk, Float32 in RAM).
#pragma once

#include "tensor.hpp"

#include <gdal.h>
#include <gdal_priv.h>
#include <cpl_string.h>
#include <ogr_spatialref.h>

#include <iostream>
#include <string>
#include <vector>

// Load entire raster into a Tensor (NCHW, float32).
inline Tensor load_geotiff(const std::string& path) {
    GDALDataset* ds = static_cast<GDALDataset*>(
        GDALOpenEx(path.c_str(), GDAL_OF_RASTER | GDAL_OF_READONLY,
                   nullptr, nullptr, nullptr));
    if (!ds) {
        std::cerr << "cannot open " << path << "\n"; std::exit(2);
    }

    Tensor t;
    t.W = ds->GetRasterXSize();
    t.H = ds->GetRasterYSize();
    t.C = ds->GetRasterCount();
    t.has_gt = (ds->GetGeoTransform(t.gt) == CE_None);
    t.srs = ds->GetSpatialRef();
    t.data.resize(static_cast<size_t>(t.C) * t.H * t.W);

    std::vector<int> bands(t.C);
    for (int i = 0; i < t.C; ++i) bands[i] = i + 1;

    CPLErr err = ds->RasterIO(
        GF_Read, 0, 0, t.W, t.H, t.ptr(),
        t.W, t.H, GDT_Float32, t.C, bands.data(),
        sizeof(float),
        static_cast<GSpacing>(sizeof(float)) * t.W,
        static_cast<GSpacing>(sizeof(float)) * t.W * t.H,
        nullptr);
    if (err != CE_None) {
        std::cerr << "RasterIO read failed on " << path << "\n"; std::exit(2);
    }
    GDALClose(ds);
    return t;
}

// Write Tensor to a Float16 GeoTIFF (same as gdal-conv2d convention).
inline void save_geotiff(const std::string& path, const Tensor& t,
                         const std::vector<std::string>& co_opts = {}) {
    GDALDriver* drv = GetGDALDriverManager()->GetDriverByName("GTiff");
    if (!drv) { std::cerr << "GTiff driver missing\n"; std::exit(2); }

    char** opts = nullptr;
    for (auto& s : co_opts) opts = CSLAddString(opts, s.c_str());
    // Default creation options when none supplied.
    if (co_opts.empty()) {
        opts = CSLAddString(opts, "BIGTIFF=IF_SAFER");
        opts = CSLAddString(opts, "INTERLEAVE=BAND");
    }

    GDALDataset* ds = drv->Create(path.c_str(), t.W, t.H, t.C, GDT_Float32, opts);
    CSLDestroy(opts);
    if (!ds) { std::cerr << "create output failed: " << path << "\n"; std::exit(2); }

    if (t.has_gt) ds->SetGeoTransform(const_cast<double*>(t.gt));
    if (t.srs)    ds->SetSpatialRef(t.srs);

    std::vector<int> bands(t.C);
    for (int i = 0; i < t.C; ++i) bands[i] = i + 1;

    CPLErr err = ds->RasterIO(
        GF_Write, 0, 0, t.W, t.H, const_cast<float*>(t.ptr()),
        t.W, t.H, GDT_Float32, t.C, bands.data(),
        sizeof(float),
        static_cast<GSpacing>(sizeof(float)) * t.W,
        static_cast<GSpacing>(sizeof(float)) * t.W * t.H,
        nullptr);
    if (err != CE_None) {
        std::cerr << "RasterIO write failed on " << path << "\n"; std::exit(2);
    }
    GDALClose(ds);
}

// Adjust geotransform for a strided conv/pool op (corner-aligned, stride-scaled).
inline void gt_for_conv(const double in_gt[6], int S, double out_gt[6]) {
    out_gt[0] = in_gt[0];
    out_gt[3] = in_gt[3];
    out_gt[1] = in_gt[1] * S;
    out_gt[2] = in_gt[2] * S;
    out_gt[4] = in_gt[4] * S;
    out_gt[5] = in_gt[5] * S;
}

// Adjust geotransform for nearest upsample by integer factor F.
inline void gt_for_upsample(const double in_gt[6], int F, double out_gt[6]) {
    for (int i = 0; i < 6; ++i) out_gt[i] = in_gt[i];
    out_gt[1] /= F; out_gt[2] /= F;
    out_gt[4] /= F; out_gt[5] /= F;
}
