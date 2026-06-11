"""gdal-unet CLI: convert PyTorch U-Net checkpoints into a weights dir.

Emits both the original predict_<arch>.sh (bash pipeline, 135 subprocesses)
and graph.json (consumed by gdal-unet-infer's single in-process loop).
"""
import argparse
import sys
from pathlib import Path

import torch

from .archs import resnet as resnet_arch
from . import sh_emit
from . import graph_emit


SUPPORTED = ("resnet18", "resnet50")


def _cmd_export(args: argparse.Namespace) -> int:
    args.output.mkdir(parents=True, exist_ok=True)
    sd_raw = torch.load(str(args.ckpt), map_location="cpu", weights_only=True)
    sd = sd_raw["state_dict"] if "state_dict" in sd_raw else sd_raw

    (args.output / "arch.txt").write_text(args.arch + "\n")

    if args.arch in ("resnet18", "resnet50"):
        resnet_arch.export(sd, args.output, arch=args.arch)
        sh_emit.emit_resnet(args.output, arch=args.arch, sd=sd)
        graph_emit.emit_graph(args.output, arch=args.arch, sd=sd)
    else:
        print(f"unsupported arch: {args.arch}", file=sys.stderr)
        return 2

    print(f"[done] exported to {args.output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="gdal-unet",
        description="Convert a PyTorch U-Net checkpoint into Float16 .bin weights "
                    "+ predict_<arch>.sh (bash) + graph.json (gdal-unet-infer).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("export",
                        help="convert .pt to weights/ + predict scripts + graph.json")
    sp.add_argument("ckpt", type=Path, help="Path to .pt state_dict")
    sp.add_argument("--arch", required=True, choices=SUPPORTED,
                    help="Backbone architecture")
    sp.add_argument("-o", "--output", type=Path, required=True,
                    help="Output weights directory")
    sp.set_defaults(func=_cmd_export)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
