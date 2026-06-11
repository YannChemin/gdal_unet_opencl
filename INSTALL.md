# Installation

## Runtime dependencies

| Library | Debian package | Why |
|---------|---------------|-----|
| libgdal | `libgdal36` | GeoTIFF I/O, CPL JSON |
| libOpenCL | `ocl-icd-libopencl1` | OpenCL ICD loader |
| PoCL | `pocl-opencl-icd` | CPU OpenCL backend (always-available fallback) |
| libgomp | `libgomp1` | OpenMP — GCC runtime, usually already installed |

`libgdal36` is the GDAL 3.x package on Debian bookworm/trixie. On other
distributions the package name may differ (e.g. `libgdal35` or just `libgdal`).

PoCL is the key optional package: it provides a CPU OpenCL platform via LLVM
JIT, so OpenCL kernels run even without a GPU.

## Build dependencies (compile time only)

```bash
apt install \
  libgdal-dev \
  ocl-icd-opencl-dev \
  opencl-clhpp-headers \
  libomp-dev \
  cmake \        # ≥ 3.15 required
  g++
```

Optional GPU support (install the driver for your hardware):

| GPU | Package |
|-----|---------|
| Intel integrated | `intel-opencl-icd` |
| AMD | `mesa-opencl-icd` |
| NVIDIA | proprietary driver (`nvidia-opencl-icd-*`) |

To list all OpenCL devices visible on the system, install `clinfo`:
```bash
apt install clinfo
clinfo | grep -E "Platform|Device Name"
```

## Build

```bash
git clone <this-repo> gdal_unet      # replace <this-repo> with the actual URL
cd gdal_unet

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)

# Optional: install to /usr/local/bin
sudo cmake --install build
```

The binary is `build/gdal-unet-infer`.  It is self-contained: RPATH points to
`$ORIGIN/../lib` (Linux) or `@loader_path/../lib` (macOS), so copying the
binary next to a `lib/` directory containing `libgdal.so` is enough for a
portable deployment.

## Run tests

```bash
ctest --test-dir build          # run all 5 test targets
ctest --test-dir build -V       # verbose — shows per-check pass/fail counts
```

The end-to-end test (`test_e2e`) requires Python 3 with `python3-gdal` and
`numpy` installed:

```bash
apt install python3-gdal python3-numpy
```

## Python export tool (one-time use)

The C++ binary only needs `graph.json` and the `.bin` weight files.
The Python tool is used once, offline, to export a `.pt` checkpoint:

```bash
# Run from the repo root (./export resolves relative to the working directory)
pip install 'gdal-unet @ ./export'
gdal-unet export model.pt --arch resnet18 -o weights/
```

Requires: `torch` (CPU-only build is fine), `numpy`.

## Verify the build

```bash
# Print usage
./build/gdal-unet-infer --help

# Run the test suite (includes a synthetic end-to-end inference check)
ctest --test-dir build

# Quick manual test — needs a weights/ dir from `gdal-unet export`
./build/gdal-unet-infer \
    --weights weights/ \
    --in /path/to/your/scene.tif \
    --out /tmp/probs.tif \
    --device cpu
```

## Troubleshooting

**`[OCL] no platforms found`** — OpenCL ICD not installed or not in library
path.  Install `ocl-icd-libopencl1` and `pocl-opencl-icd`, then run
`ldconfig`.

**`[OCL] build failed`** — PoCL kernel compilation error.  The full build log
is printed; check that `opencl-clhpp-headers` and `ocl-icd-opencl-dev` match
versions.  As a workaround, use `--device omp`.

**Large scene runs out of memory** — the current implementation loads the full
input into RAM and keeps all live intermediate tensors there.  Peak usage for a
512×512×4 input is under 1 GB.  For larger scenes, reduce the tile size before
calling `gdal-unet-infer` (e.g. with `gdal_translate -srcwin`).
