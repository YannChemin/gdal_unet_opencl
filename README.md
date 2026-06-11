# gdal-unet-infer

Single-process U-Net inference over GeoTIFFs — the spiritual successor to the
135-subprocess bash pipeline from [gdal-unet](https://github.com/isaaccorley/gdal-unet).

Instead of forking `gdal-conv2d` once per layer, one binary loads the full
network graph from `graph.json`, executes every op in-process, and writes only
the final (and any explicitly requested intermediate) GeoTIFFs to disk.

## Architecture

![gdal-unet-infer data-flow](arch.png)

**Encoder**: ResNet-18/50 backbone — 7×7 stem + max-pool + 4 residual stages.  
**Decoder**: 5 blocks of upsample → concat(skip) → conv3×3 × 2. The last block
has no skip connection (the input is already at full resolution).  
**Head**: 1×1 conv → per-pixel softmax.

Skip connections from encoder stages are kept in RAM and freed as soon as the
decoder has consumed them.

## Compute backend

| Priority | Backend | Notes |
|----------|---------|-------|
| 1 (default) | OpenCL GPU | Any OpenCL 1.2+ GPU |
| 2 | OpenCL CPU | [PoCL](http://portablecl.org/) — LLVM-JIT SIMD on CPU |
| 3 (fallback) | OpenMP | Pure C++, no OpenCL required |

Select with `--device auto|gpu|cpu|omp`.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
# binary: build/gdal-unet-infer
```

**Dependencies** (Debian/Ubuntu):
```bash
apt install libgdal-dev libomp-dev ocl-icd-opencl-dev opencl-clhpp-headers pocl-opencl-icd
```

See [INSTALL.md](INSTALL.md) for full dependency details, GPU driver options,
and troubleshooting.

## Tests

```bash
ctest --test-dir build          # run all 5 test targets
ctest --test-dir build -V       # verbose — shows per-check pass/fail counts
```

The suite covers CPU ops (363 checks), GeoTIFF I/O roundtrip (2573 checks),
graph.json parsing (43 checks), OpenCL vs CPU agreement (36 checks), and an
end-to-end black-box test using a synthetic GeoTIFF (7 checks).

## Usage

### 1. Export weights (one-time, Python needed once)

```bash
pip install 'gdal-unet @ ./export'          # run from the repo root
gdal-unet export unet-resnet18.pt --arch resnet18 -o weights/
# produces: weights/graph.json  weights/shapes.txt  weights/*.bin
# also produces: weights/predict_resnet18.sh  (bash pipeline, kept for compat)
```

### 2. Run inference

```bash
# Full forward pass — no intermediate writes
gdal-unet-infer --weights weights/ --in scene.tif --out probs.tif

# Dump any intermediate layer to a georeferenced GeoTIFF (--dump is repeatable)
gdal-unet-infer --weights weights/ --in scene.tif --out probs.tif \
    --dump stem=stem_features.tif \
    --dump l4b1=bottleneck.tif \
    --dump dec0=decoder_stage0.tif

# Control thread count (default: all hardware threads)
gdal-unet-infer --weights weights/ --in scene.tif --out probs.tif --threads 4

# Force OpenMP-only (no OpenCL dependency at runtime)
gdal-unet-infer --weights weights/ --in scene.tif --out probs.tif --device omp

# GDAL creation options for output TIFs
gdal-unet-infer --weights weights/ --in scene.tif --out probs.tif \
    --co COMPRESS=DEFLATE --co TILED=YES
```

## Layer IDs available for `--dump`

The table below uses the chesapeakersc reference model (4-band NAIP input,
2 output classes — road / background). Other exported models will have
different channel counts but the same ID naming convention.

| ID | Tensor | Shape (ResNet-18, 512²) |
|----|--------|------------------------|
| `pre` | normalized input | `[4, 512, 512]` |
| `stem` | 7×7 conv | `[64, 256, 256]` |
| `mp` | max-pool | `[64, 128, 128]` |
| `l1b1` | encoder stage 1 | `[64, 128, 128]` |
| `l2b1` | encoder stage 2 | `[128, 64, 64]` |
| `l3b1` | encoder stage 3 | `[256, 32, 32]` |
| `l4b1` | bottleneck | `[512, 16, 16]` |
| `dec0` | decoder block 0 | `[256, 32, 32]` |
| `dec1` | decoder block 1 | `[128, 64, 64]` |
| `dec2` | decoder block 2 | `[64, 128, 128]` |
| `dec3` | decoder block 3 | `[32, 256, 256]` |
| `dec4` | decoder block 4 | `[16, 512, 512]` |
| `logits` | pre-softmax logits | `[2, 512, 512]` |

All dumped tensors are Float32 GeoTIFFs with the same CRS and geotransform
as the input — open directly in QGIS to inspect activations on the map.

## Performance vs the bash pipeline

Benchmarks from the [original gdal-unet post](https://geospatialml.com/posts/unet-in-gdal/);
the `gdal-unet-infer` row is an estimate based on removing fork/exec and disk I/O overhead.

| Pipeline | Wall time | Subprocesses | Disk writes |
|----------|-----------|-------------|-------------|
| Pure gdal CLI | 520 s | ~2185 | per-channel |
| VRT per layer | 131 s | 31 | none (lazy) |
| `predict_resnet18.sh` (gdal-conv2d) | 5.5 s | ~135 | per-layer |
| **gdal-unet-infer** (OpenCL/PoCL) | ~2–3 s *(est.)* | 1 | output only |

No fork/exec overhead, no between-layer disk I/O, OpenCL SIMD across output channels.

## Improvements over the original gdal-unet

1. **Single process** — all 135 ops run inside one binary.
2. **In-process tensor store** — intermediate feature maps stay in RAM, freed as
   soon as their consumers finish.
3. **OpenCL compute** — direct conv / pool / softmax kernels run on GPU (if
   present) or PoCL CPU OpenCL (when PoCL is installed).
4. **OpenMP fallback** — pure C++ fallback when no OpenCL platform is available.
5. **Per-layer dump** — any named tensor can be saved to a georeferenced
   GeoTIFF with `--dump id=path.tif`.
6. **graph.json** — machine-readable network graph decouples the topology from
   both the Python emitter and the C++ runner.

## Limitations

- **Full in-memory** — the entire input and all live intermediates are held in
  RAM. For a 512×512×4 NAIP patch the peak is well under 1 GB. Very large
  scenes (10k × 10k) will require a streaming variant (strip-based, skip
  connections buffered to disk) — not implemented yet. Workaround: tile with
  `gdal_translate -srcwin` before inference.
- **OpenCL conv kernel** — direct conv without Winograd / im2col+GEMM. Fast
  enough for typical 512² inference patches; oneDNN would win on large channel
  counts.
- **Architectures** — ResNet-18 and ResNet-50 backbones only (same as the
  original).

## Proposed further improvements

| Improvement | Effort | Impact |
|-------------|--------|--------|
| im2col + CLBlast GEMM for conv | medium | 3–5× faster conv for large channels |
| Winograd 3×3 OpenCL kernel | high | Best throughput on GPU |
| Strip-streaming with skip-buffer eviction | high | Enables scenes > RAM |
| FP16 storage + FP32 accumulation in OCL | low | ~2× lower memory, negligible accuracy loss |
| ONNX export path | medium | Enables generic architectures |
| Multi-image batch mode | low | Throughput for large datasets |

## Source files

| File | Language | Purpose |
|------|----------|---------|
| `src/gdal_unet_infer.cpp` | C++ | Main: parse args → load graph → execute loop → dump tensors |
| `src/graph.hpp` | C++ | Load `graph.json` (GDAL CPL JSON); read f16 `.bin` weights into host vectors |
| `src/tensor.hpp` | C++ | In-memory NCHW float32 tensor with GDAL spatial metadata |
| `src/ops_cpu.hpp` | C++ | OpenMP: scale, conv, depthwise\_conv, maxpool, upsample, add, concat, softmax |
| `src/ops_ocl.hpp` | C++ | OpenCL context struct; op function declarations |
| `src/ops_ocl.cpp` | C++ | OpenCL op implementations (device selection, buffer upload, kernel dispatch) |
| `src/ocl_kernels.h` | C/OpenCL | Embedded kernel source: conv2d, depthwise, maxpool, upsample\_nn, eltwise\_add, eltwise\_scale, softmax\_channels |
| `src/gdal_io.hpp` | C++ | `load_geotiff` / `save_geotiff`; geotransform helpers for strided ops |
| `src/common.hpp` | C++ | f16→f32 decoder; `Act` enum; `apply_act`; `parse_act` |
| `export/gdal_unet/graph_emit.py` | Python | Emit `graph.json` alongside `.bin` files during `gdal-unet export` |
| `export/gdal_unet/sh_emit.py` | Python | Emit `predict_<arch>.sh` (bash pipeline — kept for backward compat) |
| `export/gdal_unet/archs/resnet.py` | Python | ResNet state-dict walker; BN folding; weight `.bin` export |
| `export/gdal_unet/cli.py` | Python | `gdal-unet export` entry point; calls both `sh_emit` and `graph_emit` |
| `tests/test_ops_cpu.cpp` | C++ | Unit tests for all OpenMP ops (363 checks) |
| `tests/test_ops_ocl.cpp` | C++ | OpenCL vs CPU agreement tests (36 checks) |
| `tests/test_graph_load.cpp` | C++ | graph.json parsing and ref-count tests (43 checks) |
| `tests/test_geotiff_io.cpp` | C++ | GeoTIFF save/load roundtrip tests (2573 checks) |
| `tests/test_e2e.sh` | Bash | End-to-end black-box test with synthetic GeoTIFF |
| `CMakeLists.txt` | CMake | Build: finds GDAL, OpenMP, OpenCL (optional); sets RPATH |
| `arch.dot` / `arch.png` | Graphviz | Data-flow diagram of the full inference graph |

## License

This project is released into the public domain under [The Unlicense](LICENSE).
