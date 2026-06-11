// test_geotiff_io.cpp — roundtrip: save Tensor to GeoTIFF, load it back, compare.

#include "common_test.hpp"
#include "gdal_io.hpp"
#include "tensor.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

static Tensor make_tensor(int C, int H, int W) {
    Tensor t; t.C = C; t.H = H; t.W = W;
    t.data.resize(static_cast<size_t>(C) * H * W);
    for (size_t i = 0; i < t.numel(); ++i)
        t.data[i] = static_cast<float>(i) * 0.5f - 100.0f;
    return t;
}

// ── basic roundtrip ──────────────────────────────────────────────────────────

static void test_roundtrip_basic() {
    suite("GeoTIFF roundtrip 4-band 8×8");

    std::string path = "/tmp/gdal_unet_test_io.tif";
    auto orig = make_tensor(4, 8, 8);
    save_geotiff(path, orig);
    auto loaded = load_geotiff(path);

    CHECK_EQ(loaded.C, 4);
    CHECK_EQ(loaded.H, 8);
    CHECK_EQ(loaded.W, 8);
    CHECK_EQ((int)loaded.numel(), 4 * 8 * 8);

    for (size_t i = 0; i < orig.numel(); ++i)
        CHECK_NEAR(loaded.data[i], orig.data[i], 1e-4f);

    std::remove(path.c_str());
}

// ── geotransform preserved ───────────────────────────────────────────────────

static void test_roundtrip_geotransform() {
    suite("GeoTIFF roundtrip geotransform");

    std::string path = "/tmp/gdal_unet_test_gt.tif";
    auto orig = make_tensor(1, 4, 4);
    orig.has_gt = true;
    orig.gt[0] = 500000.0; orig.gt[1] = 1.0; orig.gt[2] = 0.0;
    orig.gt[3] = 4000000.0; orig.gt[4] = 0.0; orig.gt[5] = -1.0;

    save_geotiff(path, orig);
    auto loaded = load_geotiff(path);

    CHECK(loaded.has_gt);
    CHECK_NEAR(loaded.gt[0], 500000.0, 1e-3);
    CHECK_NEAR(loaded.gt[1], 1.0, 1e-9);
    CHECK_NEAR(loaded.gt[3], 4000000.0, 1e-3);
    CHECK_NEAR(loaded.gt[5], -1.0, 1e-9);

    std::remove(path.c_str());
}

// ── single-band ──────────────────────────────────────────────────────────────

static void test_roundtrip_single_band() {
    suite("GeoTIFF roundtrip single-band 16×16");

    std::string path = "/tmp/gdal_unet_test_1band.tif";
    auto orig = make_tensor(1, 16, 16);
    save_geotiff(path, orig);
    auto loaded = load_geotiff(path);

    CHECK_EQ(loaded.C, 1);
    CHECK_EQ(loaded.H, 16);
    for (size_t i = 0; i < orig.numel(); ++i)
        CHECK_NEAR(loaded.data[i], orig.data[i], 1e-4f);

    std::remove(path.c_str());
}

// ── GDAL creation options ────────────────────────────────────────────────────

static void test_roundtrip_compressed() {
    suite("GeoTIFF roundtrip with DEFLATE compression");

    std::string path = "/tmp/gdal_unet_test_compressed.tif";
    auto orig = make_tensor(2, 32, 32);
    save_geotiff(path, orig, {"COMPRESS=DEFLATE", "TILED=YES", "BLOCKXSIZE=32", "BLOCKYSIZE=32"});
    auto loaded = load_geotiff(path);

    CHECK_EQ(loaded.C, 2);
    CHECK_EQ(loaded.H, 32);
    for (size_t i = 0; i < orig.numel(); ++i)
        CHECK_NEAR(loaded.data[i], orig.data[i], 1e-4f);

    std::remove(path.c_str());
}

// ── main ─────────────────────────────────────────────────────────────────────

int main() {
    GDALAllRegister();
    test_roundtrip_basic();
    test_roundtrip_geotransform();
    test_roundtrip_single_band();
    test_roundtrip_compressed();
    return test_summary();
}
