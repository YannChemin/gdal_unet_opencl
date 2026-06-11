"""Emit graph.json for gdal-unet-infer alongside the weight .bin files.

The graph encodes all ops in topological order so the C++ runner can
execute them without any shell script.  Weight paths are relative to
the weights directory so the directory can be moved freely.
"""
import json
from pathlib import Path

from .archs.resnet import _num_blocks, _is_bottleneck


def _bn_keys(out: Path, key: str) -> dict:
    """Return the JSON fragment for BN params if they exist."""
    bn_a = f"{key}.bn_a.bin"
    bn_b = f"{key}.bn_b.bin"
    if (out / bn_a).exists():
        return {"bn_a": bn_a, "bn_b": bn_b}
    bias = f"{key}.bias.bin"
    if (out / bias).exists():
        return {"bias": bias}
    return {}


def _shape_to_dims(shape_str: str) -> dict:
    """'64,4,7,7' → {'Cout':64,'Cin':4,'kH':7,'kW':7}"""
    parts = [int(x) for x in shape_str.split(",")]
    return {"Cout": parts[0], "Cin": parts[1], "kH": parts[2], "kW": parts[3]}


def emit_graph(out: Path, *, arch: str, sd: dict):
    """Write graph.json to *out* (same directory as the .bin weight files)."""
    # Read the shapes.txt manifest produced by the export step.
    shapes = {}
    shapes_txt = out / "shapes.txt"
    for line in shapes_txt.read_text().splitlines():
        key, val = line.split(None, 1)
        shapes[key] = val  # e.g. "stem" → "64,4,7,7"

    bottleneck = _is_bottleneck(sd)
    nb = _num_blocks(sd)
    n_dec = int((out / "n_decoder_blocks.txt").read_text().strip())

    ops = []

    # ---- preprocessing ----
    ops.append({
        "id": "pre", "op": "scale", "in": ["_INPUT"],
        "scale": 1.0 / 255.0
    })

    # ---- stem conv + BN ----
    stem_dims = _shape_to_dims(shapes["stem"])
    ops.append({
        "id": "stem", "op": "conv", "in": ["pre"],
        **stem_dims,
        "stride": 2, "padding": 3, "activation": "relu",
        "kernel": "stem.kernel.bin",
        **_bn_keys(out, "stem"),
    })

    # ---- maxpool ----
    ops.append({
        "id": "mp", "op": "maxpool", "in": ["stem"],
        "kernel_size": 3, "stride": 2, "padding": 1,
    })

    # ---- encoder layers ----
    in_id = "mp"
    feat_ids = ["pre", "stem"]   # input + stem (used as decoder skips)

    for L in (1, 2, 3, 4):
        for b in range(nb[L]):
            pk = f"l{L}b{b}"
            stride = 2 if (L > 1 and b == 0) else 1
            has_ds = f"encoder.layer{L}.{b}.downsample.0.weight" in sd

            if bottleneck:
                # 1×1 → 3×3 → 1×1
                c1_dims = _shape_to_dims(shapes[f"{pk}_c1"])
                ops.append({
                    "id": f"{pk}_c1", "op": "conv", "in": [in_id],
                    **c1_dims, "stride": 1, "padding": 0, "activation": "relu",
                    "kernel": f"{pk}_c1.kernel.bin",
                    **_bn_keys(out, f"{pk}_c1"),
                })
                c2_dims = _shape_to_dims(shapes[f"{pk}_c2"])
                ops.append({
                    "id": f"{pk}_c2", "op": "conv", "in": [f"{pk}_c1"],
                    **c2_dims, "stride": stride, "padding": 1, "activation": "relu",
                    "kernel": f"{pk}_c2.kernel.bin",
                    **_bn_keys(out, f"{pk}_c2"),
                })
                c3_dims = _shape_to_dims(shapes[f"{pk}_c3"])
                ops.append({
                    "id": f"{pk}_c3", "op": "conv", "in": [f"{pk}_c2"],
                    **c3_dims, "stride": 1, "padding": 0, "activation": "none",
                    "kernel": f"{pk}_c3.kernel.bin",
                    **_bn_keys(out, f"{pk}_c3"),
                })
                residual_src = f"{pk}_c3"
            else:
                # 3×3 → 3×3
                c1_dims = _shape_to_dims(shapes[f"{pk}_c1"])
                ops.append({
                    "id": f"{pk}_c1", "op": "conv", "in": [in_id],
                    **c1_dims, "stride": stride, "padding": 1, "activation": "relu",
                    "kernel": f"{pk}_c1.kernel.bin",
                    **_bn_keys(out, f"{pk}_c1"),
                })
                c2_dims = _shape_to_dims(shapes[f"{pk}_c2"])
                ops.append({
                    "id": f"{pk}_c2", "op": "conv", "in": [f"{pk}_c1"],
                    **c2_dims, "stride": 1, "padding": 1, "activation": "none",
                    "kernel": f"{pk}_c2.kernel.bin",
                    **_bn_keys(out, f"{pk}_c2"),
                })
                residual_src = f"{pk}_c2"

            if has_ds:
                ds_dims = _shape_to_dims(shapes[f"{pk}_ds"])
                ops.append({
                    "id": f"{pk}_ds", "op": "conv", "in": [in_id],
                    **ds_dims, "stride": stride, "padding": 0, "activation": "none",
                    "kernel": f"{pk}_ds.kernel.bin",
                    **_bn_keys(out, f"{pk}_ds"),
                })
                ops.append({
                    "id": pk, "op": "add",
                    "in": [residual_src, f"{pk}_ds"],
                    "activation": "relu",
                })
            else:
                ops.append({
                    "id": pk, "op": "add",
                    "in": [residual_src, in_id],
                    "activation": "relu",
                })

            in_id = pk

        feat_ids.append(in_id)   # record output of each layer group

    # ---- decoder ----
    # feat_ids = [pre, stem, l1, l2, l3, l4]  (6 entries for 4 encoder layers)
    # Decoder consumes in reverse: l4 as base, then l3, l2, l1, stem skips.
    rev = list(reversed(feat_ids[1:]))   # [l4, l3, l2, l1, stem]
    cur = rev[0]
    skips = rev[1:] + [None]            # [l3, l2, l1, stem, None]

    for i in range(n_dec):
        up_id  = f"dec{i}_up"
        cat_id = f"dec{i}_cat"
        c1_id  = f"dec{i}_c1"
        blk_id = f"dec{i}"

        ops.append({
            "id": up_id, "op": "upsample", "in": [cur],
            "scale": 2, "method": "nearest",
        })

        if skips[i] is not None:
            ops.append({
                "id": cat_id, "op": "concat",
                "in": [up_id, skips[i]],
            })
            blk_in = cat_id
        else:
            blk_in = up_id

        c1_dims = _shape_to_dims(shapes[f"dec{i}_c1"])
        ops.append({
            "id": c1_id, "op": "conv", "in": [blk_in],
            **c1_dims, "stride": 1, "padding": 1, "activation": "relu",
            "kernel": f"dec{i}_c1.kernel.bin",
            **_bn_keys(out, f"dec{i}_c1"),
        })
        c2_dims = _shape_to_dims(shapes[f"dec{i}_c2"])
        ops.append({
            "id": blk_id, "op": "conv", "in": [c1_id],
            **c2_dims, "stride": 1, "padding": 1, "activation": "relu",
            "kernel": f"dec{i}_c2.kernel.bin",
            **_bn_keys(out, f"dec{i}_c2"),
        })
        cur = blk_id

    # ---- segmentation head + softmax ----
    head_dims = _shape_to_dims(shapes["head"])
    ops.append({
        "id": "logits", "op": "conv", "in": [cur],
        **head_dims, "stride": 1, "padding": 1, "activation": "none",
        "kernel": "head.kernel.bin",
        **_bn_keys(out, "head"),
    })
    ops.append({
        "id": "_OUTPUT", "op": "softmax", "in": ["logits"],
    })

    doc = {
        "arch": arch,
        "input":  "_INPUT",
        "output": "_OUTPUT",
        "ops": ops,
    }
    (out / "graph.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(f"[export] wrote graph.json  ({len(ops)} ops)")
