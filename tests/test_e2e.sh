#!/usr/bin/env bash
# test_e2e.sh — end-to-end test for gdal-unet-infer.
#
# Uses a synthetic 4-band GeoTIFF and the fixtures/tiny_graph.json
# (scale → softmax, no model weights needed).
#
# Verifies:
#   1. Binary exits 0.
#   2. Output has the correct band count, dimensions, and dtype.
#   3. Softmax probabilities sum to 1.0 at every pixel (within 1e-5).
#   4. --dump writes the intermediate tensor and its values are scale * input.
#
# Usage: test_e2e.sh <gdal-unet-infer binary> <fixtures dir>
set -euo pipefail

BIN="${1:?pass path to gdal-unet-infer binary}"
FIXTURES="${2:?pass path to tests/fixtures dir}"

PASS=0; FAIL=0
ok()   { echo "  PASS: $1"; PASS=$((PASS+1)); }
fail() { echo "  FAIL: $1"; FAIL=$((FAIL+1)); }

TMPDIR_E2E=$(mktemp -d)
trap 'rm -rf "$TMPDIR_E2E"' EXIT

IN="$TMPDIR_E2E/in.tif"
OUT="$TMPDIR_E2E/out.tif"
DUMP="$TMPDIR_E2E/scaled.tif"
WEIGHTS="$TMPDIR_E2E/weights"   # ephemeral weights dir for this test
mkdir -p "$WEIGHTS"
# The binary always looks for graph.json in the weights dir.
cp "$FIXTURES/tiny_graph.json" "$WEIGHTS/graph.json"

# ── Create synthetic input ────────────────────────────────────────────────────
# 4 bands, 8×8, each band filled with 100 × band_index (so [100, 200, 300, 400]).
# After scale × 0.01 → [1, 2, 3, 4] per pixel.
# Softmax of [1, 2, 3, 4] sums to 1 by definition.
python3 - "$IN" <<'EOF'
import sys
from osgeo import gdal
import numpy as np
path = sys.argv[1]
drv = gdal.GetDriverByName("GTiff")
ds = drv.Create(path, 8, 8, 4, gdal.GDT_Float32)
ds.SetGeoTransform([500000.0, 1.0, 0.0, 4000000.0, 0.0, -1.0])
for b in range(1, 5):
    ds.GetRasterBand(b).Fill(100.0 * b)
ds = None
EOF

echo "=== test_e2e ==="

# ── Test 1: basic inference ───────────────────────────────────────────────────
"$BIN" --weights "$WEIGHTS" --in "$IN" --out "$OUT" --device omp \
  2>/dev/null && ok "binary exits 0" || fail "binary exited non-zero"

# ── Test 2: output dimensions ────────────────────────────────────────────────
python3 - "$OUT" <<'EOF'
import sys; from osgeo import gdal
ds = gdal.Open(sys.argv[1])
assert ds is not None, "output not found"
assert ds.RasterCount == 4,            f"bands: expected 4, got {ds.RasterCount}"
assert ds.RasterXSize == 8,            f"width: expected 8, got {ds.RasterXSize}"
assert ds.RasterYSize == 8,            f"height: expected 8, got {ds.RasterYSize}"
print("  dims OK")
EOF
ok "output dimensions correct" 2>/dev/null || fail "output dimensions wrong"

# ── Test 3: softmax sums to 1.0 ──────────────────────────────────────────────
python3 - "$OUT" <<'PYEOF'
import sys, numpy as np
from osgeo import gdal
ds = gdal.Open(sys.argv[1])
bands = np.stack([ds.GetRasterBand(b+1).ReadAsArray() for b in range(ds.RasterCount)])
sums = bands.sum(axis=0)
ok = np.allclose(sums, 1.0, atol=1e-5)
if not ok:
    print(f"  softmax sum: min={sums.min():.8f} max={sums.max():.8f}", file=sys.stderr)
    sys.exit(1)
PYEOF
ok "softmax sums to 1.0" 2>/dev/null || fail "softmax sum != 1.0"

# ── Test 4: probabilities in [0, 1] ─────────────────────────────────────────
python3 - "$OUT" <<'PYEOF'
import sys, numpy as np
from osgeo import gdal
ds = gdal.Open(sys.argv[1])
for b in range(ds.RasterCount):
    arr = ds.GetRasterBand(b+1).ReadAsArray()
    assert arr.min() >= 0.0 - 1e-7, f"band {b+1} has value < 0: {arr.min()}"
    assert arr.max() <= 1.0 + 1e-7, f"band {b+1} has value > 1: {arr.max()}"
PYEOF
ok "all probabilities in [0,1]" 2>/dev/null || fail "probability out of [0,1]"

# ── Test 5: --dump intermediate layer ────────────────────────────────────────
"$BIN" --weights "$WEIGHTS" --in "$IN" --out "$OUT" \
  --dump scaled="$DUMP" --device omp 2>/dev/null
if [[ -f "$DUMP" ]]; then
    ok "--dump created file"
    # Verify scaled values: input band b has value 100*b; after ×0.01 → b.
    python3 - "$DUMP" <<'PYEOF'
import sys, numpy as np
from osgeo import gdal
ds = gdal.Open(sys.argv[1])
for b in range(1, ds.RasterCount + 1):
    arr = ds.GetRasterBand(b).ReadAsArray()
    expected = float(b)
    if not np.allclose(arr, expected, atol=1e-5):
        print(f"  dump band {b}: expected {expected}, got min={arr.min()}", file=sys.stderr)
        sys.exit(1)
PYEOF
    ok "--dump values correct (scale × 0.01)" 2>/dev/null || fail "--dump values wrong"
else
    fail "--dump did not create file"
fi

# ── Test 6: geotransform propagated ──────────────────────────────────────────
python3 - "$OUT" <<'PYEOF'
import sys
from osgeo import gdal
ds = gdal.Open(sys.argv[1])
gt = ds.GetGeoTransform()
# scale × softmax don't change dimensions, so gt should be preserved
assert abs(gt[0] - 500000.0) < 1.0, f"origin X wrong: {gt[0]}"
assert abs(gt[3] - 4000000.0) < 1.0, f"origin Y wrong: {gt[3]}"
PYEOF
ok "geotransform propagated" 2>/dev/null || fail "geotransform wrong"

# ── Test 7: OpenCL device path (if available) ────────────────────────────────
if "$BIN" --weights "$WEIGHTS" --in "$IN" --out /dev/null \
          --device cpu 2>&1 | grep -q "OCL\|device"; then
    ok "OpenCL CPU (PoCL) path runs"
else
    echo "  NOTE: OpenCL CPU path not available (PoCL missing?)"
fi

# ── Summary ──────────────────────────────────────────────────────────────────
echo ""
echo "${PASS} passed, ${FAIL} failed"
[[ $FAIL -eq 0 ]]
