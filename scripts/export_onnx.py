"""Export the classifier to ONNX.

Why ONNX: the serving image can then drop torch entirely if you only need
``/predict``, and inference runs on the ONNX Runtime across CPU/GPU without
Python-level autograd. Grad-CAM is *not* exported -- it needs gradients, so
``/explain`` keeps running on PyTorch. That split is intentional and documented
in the README rather than hidden.

Usage::

    python scripts/export_onnx.py --checkpoint models/resnet50_xray.pth --out models/model.onnx
    pip install onnx onnxruntime   # only needed for --verify
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from xray.config import PROJECT_ROOT
from xray.model import ModelBundle


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a checkpoint to ONNX.")
    parser.add_argument(
        "--checkpoint", type=Path, default=PROJECT_ROOT / "models" / "resnet50_xray.pth"
    )
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "models" / "xray.onnx")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--verify", action="store_true", help="Compare against PyTorch outputs.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    bundle = ModelBundle.load(args.checkpoint, device="cpu")
    bundle.model.eval()

    size = bundle.img_size
    dummy = torch.randn(1, 3, size, size)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        bundle.model,
        dummy,
        str(args.out),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=args.opset,
        do_constant_folding=True,
    )
    print(f"exported {args.out}  ({args.out.stat().st_size / 1e6:.1f} MB, opset {args.opset})")
    print(f"input: (batch, 3, {size}, {size}) float32, normalised with ImageNet mean/std")

    if not args.verify:
        print("(pass --verify to compare against PyTorch outputs)")
        return 0

    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime is not installed: pip install onnxruntime")
        return 1

    session = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        torch_logits = bundle.model(dummy).numpy()
    onnx_logits = session.run(None, {"input": dummy.numpy()})[0]
    delta = float(np.abs(torch_logits - onnx_logits).max())
    print(f"max |torch - onnx| = {delta:.3e}  ({'OK' if delta < 1e-4 else 'TOO LARGE'})")
    return 0 if delta < 1e-4 else 1


if __name__ == "__main__":
    raise SystemExit(main())
