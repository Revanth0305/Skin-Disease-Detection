# Archived Legacy Prototype

These files are preserved strictly for historical reference from the initial prototype before the **DermaLens AI** reorganization.

## Key Issues Audited & Fixed in the New Architecture

| Category | Legacy Issue | New Fix |
|---|---|---|
| Broken Runtime | `send_from_directory('static', 'index.html')` returned 404 (no `static/` dir) | Dedicated React + Vite frontend (`frontend/`) + FastAPI API (`backend/`) |
| Broken Runtime | `os.makedirs('uploads')` only ran under `if __name__ == "__main__"` | Strictly in-memory (`io.BytesIO`) processing — zero disk writes |
| Crash on PNG / Grayscale | Missing `.convert('RGB')` crashed `Normalize` on RGBA/L images | Shared `preprocess.py` with EXIF transpose + forced RGB conversion |
| Silent Random Model | Missing `best_model.pth` silently served untrained random weights | Explicit `model_ready: false` health state + HTTP `503` fail-closed `/api/analyze` |
| ML Bug (Dropout) | `nn.Dropout(p=0.5)` applied *after* final `fc` layer (on logits!) | Dropout placed inside classifier head *before* `nn.Linear` |
| ML Bug (Mismatch) | Training used `dropout`, inference omitted it with `strict=False`; `Resize((224, 224))` vs `Resize(256)+CenterCrop(224)` | Single shared `preprocess.py` and `model.py`; strict checkpoint loading |
| No Calibration | `torch.max()` only — no softmax, top-k, or uncertainty gate | Temperature-scaled softmax, full 7-class distribution, uncertainty gate |
| Unsafe Medical Copy | Hardcoded `'stage': 'Advanced Melanoma'` from binary classifier | Educational risk tier + ABCDE self-check + non-diagnostic medical disclaimer |
| No Real Metrics | Tracked only `valid_acc` | Macro-F1, ROC-AUC (OvR), Sensitivity, Specificity, Confusion Matrix, ECE |
| Security | Raw `file.filename` path traversal, no MIME/size checks, `debug=True`, leaked uploads on error | Magic-byte validation, max byte limit, zero disk persistence, CORS allowlist |
| Typo / Docs Drift | `predicition.py` typo; README claimed TensorFlow/Keras | Clean module layout, accurate docs, real `MODEL_CARD.md` |
