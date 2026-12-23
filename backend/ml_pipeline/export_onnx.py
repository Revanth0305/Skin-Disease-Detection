"""Export trained PyTorch DermaLensClassifier to dual-output ONNX + Grad-CAM weights.

Exports:
  1. dermalens_ham10000.onnx      — Inputs: `input` [B, 3, 224, 224]
                                    Outputs: `logits` [B, 7], `feature_maps` [B, C, 7, 7]
  2. classifier_weights.npy       — Final linear head weights [7, C] for exact Grad-CAM
  3. export_manifest.json         — Checksum, arch, temperature, parity error
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.constants import CLASS_CODES, IMAGE_SIZE, NUM_CLASSES  # noqa: E402
from ml_pipeline.model import DermaLensClassifier  # noqa: E402


class DualOutputWrapper(torch.nn.Module):
    """Thin wrapper exposing `(logits, feature_maps)` cleanly to torch.onnx.export."""

    def __init__(self, model: DermaLensClassifier) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor):
        return self.model.forward_with_features(x)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export DermaLens AI checkpoint to ONNX")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("backend/artifacts"))
    parser.add_argument("--temperature-json", type=Path, default=None)
    parser.add_argument("--opset", type=int, default=17)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    dropout = float(ckpt["dropout"])

    model = DermaLensClassifier(
        num_classes=NUM_CLASSES,
        arch=arch,
        dropout=dropout,
        pretrained=False,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    wrapper = DualOutputWrapper(model)
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)

    onnx_path = args.artifacts_dir / "dermalens_ham10000.onnx"
    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits", "feature_maps"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
            "feature_maps": {0: "batch_size"},
        },
        opset_version=args.opset,
        do_constant_folding=True,
    )

    # Ensure single self-contained ONNX file (inline any external .data tensor file)
    import onnx

    proto = onnx.load(str(onnx_path), load_external_data=True)
    onnx.save_model(proto, str(onnx_path), save_as_external_data=False)
    ext_data_path = onnx_path.with_suffix(".onnx.data")
    if ext_data_path.exists():
        ext_data_path.unlink()

    # Save exact linear classifier weights [7, C] for Grad-CAM in ONNX Runtime
    weights = model.get_classifier_weights()
    weights_path = args.artifacts_dir / "classifier_weights.npy"
    np.save(weights_path, weights)

    # Numerical parity verification between PyTorch and ONNX Runtime
    with torch.no_grad():
        pt_logits, pt_feats = wrapper(dummy)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_logits, ort_feats = session.run(None, {"input": dummy.numpy()})

    max_logit_err = float(np.max(np.abs(pt_logits.numpy() - ort_logits)))
    max_feat_err = float(np.max(np.abs(pt_feats.numpy() - ort_feats)))
    if max_logit_err > 1e-3:
        raise RuntimeError(f"ONNX parity check failed! max_logit_err={max_logit_err:.6f}")

    temperature = 1.0
    if args.temperature_json and args.temperature_json.exists():
        temperature = float(json.loads(args.temperature_json.read_text())["temperature"])

    manifest = {
        "model_file": onnx_path.name,
        "classifier_weights_file": weights_path.name,
        "arch": arch,
        "classes": CLASS_CODES,
        "img_size": IMAGE_SIZE,
        "feature_map_shape": list(ort_feats.shape[1:]),
        "temperature": round(temperature, 4),
        "onnx_sha256": sha256_file(onnx_path),
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "max_logit_parity_error": round(max_logit_err, 7),
        "max_feature_parity_error": round(max_feat_err, 7),
    }
    (args.artifacts_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[export] ONNX exported: {onnx_path} ({manifest['onnx_size_mb']} MB)")
    print(f"[export] Parity OK: max_logit_err={max_logit_err:.2e}, max_feat_err={max_feat_err:.2e}")


if __name__ == "__main__":
    main()
