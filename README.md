# DermaLens AI

Explainable, privacy-first **7-class HAM10000 skin lesion screening research workbench** — rebuilt from the ground up from the original flat Flask prototype (archived in [`legacy/`](legacy/)).

- **Live Web App (Netlify):** https://dermalens-ai.netlify.app
- **Live Inference API (Render Free Docker + ONNX):** https://dermalens-ai-api.onrender.com/api/health
- **Colab GPU Notebook:** [DermaLens_HAM10000_Colab.ipynb](https://colab.research.google.com/github/Revanth0305/Skin-Disease-Detection/blob/main/backend/ml_pipeline/DermaLens_HAM10000_Colab.ipynb)

> **Note:** The Render free-tier backend spins down after idle periods; the first request after sleep may take ~30–50 seconds to wake up.

> **Medical Disclaimer:** DermaLens AI is an educational machine learning demonstration — **not** a medical device and **not** a substitute for clinical diagnosis. It cannot stage skin cancer or replace in-person dermoscopy and biopsy by a board-certified dermatologist.

## What Changed (Audit Fixes)

Every defect identified in the original 5-file prototype has been engineered out:

- **Fixed broken runtime & paths:** Replaced missing `static/index.html` 404 and `__main__`-only `uploads/` creation with a modern FastAPI backend + React/TypeScript/Vite frontend.
- **Privacy-first in-memory processing:** Zero disk writes (`io.BytesIO`), magic-byte validation (`JPEG`/`PNG`/`WebP`), 10 MB & decompression-bomb caps, EXIF/GPS metadata stripping, and `Cache-Control: no-store`.
- **Fixed ML bugs:** Moved `Dropout` strictly *before* the final linear layer (no longer applied to output logits!), unified `Resize(256) → CenterCrop(224)` + RGB conversion across train/eval/serve, eliminated `strict=False`, and switched split strategy to **lesion-grouped `StratifiedGroupKFold`** (zero leakage!).
- **Fail-closed safety:** Never silently serves random untrained weights. Reports `model_ready` transparently via `/api/health` and returns HTTP `503` on `/api/analyze` until verified ONNX artifacts are installed.
- **Explainability without PyTorch in prod:** Exports a dual-output ONNX graph (`logits`, `feature_maps`) + exact linear weights so **Grad-CAM** overlays run inside a lightweight ONNX Runtime + OpenCV container (~300 MB vs ~2 GB PyTorch).
- **OpenCV Image Quality Gate:** Checks every upload in RAM for blur (Laplacian variance), brightness/underexposure, flash glare/overexposure, contrast, and minimum resolution.
- **Calibrated confidence & responsible AI:** Temperature-scaled 7-class probabilities, uncertainty gating, educational risk tiers (no fake `'Advanced Melanoma'` staging!), and an interactive ABCDE self-check guide.

## Verified HAM10000 Test Results (`efficientnet_b0`, Zero Lesion Leakage)

Evaluated strictly on the held-out **lesion-grouped** test split (`992` images across `747` unique lesions — zero `lesion_id` overlap with train/val). Full per-class breakdown in [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

| Metric | Score |
|---|---|
| **Macro ROC-AUC (OvR, 7 classes)** | **0.9608** |
| **Balanced Accuracy** | **81.54%** |
| **Macro-F1** | **0.6220** |
| **Binary Screening Sensitivity (`mel+bcc+akiec`)** | **90.70%** (Spec: **76.83%**, AUC: **0.9325**) |
| **Melanoma (`mel`) Sensitivity / ROC-AUC** | **82.88%** / **0.9273** |
| **Calibration ECE (Before → After Temp Scaling)** | **0.1584 → 0.1213** (`T = 0.7879`) |
| **ONNX Artifact Size / Parity Error** | **15.83 MB** / **`3.10e-06`** |

## Repository Structure

```text
Skin-Disease-Detection/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI app, CORS, security headers, /api/health
│   │   ├── config.py                # Pydantic settings (limits, thresholds, paths)
│   │   ├── constants.py             # Shared 7-class HAM10000 metadata & transforms
│   │   ├── schemas.py               # Pydantic v2 API contracts
│   │   ├── routers/                 # analyze.py, samples.py, model_info.py
│   │   └── services/                # preprocess.py, quality.py, inference.py, gradcam.py
│   ├── ml_pipeline/
│   │   ├── dataset.py               # Lesion-grouped StratifiedGroupKFold (zero leakage)
│   │   ├── model.py                 # EfficientNet-B0 / ResNet-18 (pre-linear dropout)
│   │   ├── train.py                 # Focal Loss, AMP, cosine LR, Macro-F1 early stop, temp scaling
│   │   ├── evaluate.py              # Held-out CM, ROC-AUC, Sensitivity/Specificity, ECE -> model_card.json
│   │   ├── export_onnx.py           # Dual-output ONNX + classifier_weights.npy + parity check
│   │   ├── generate_samples.py      # Generates 6 labeled synthetic quality-gate phantoms
│   │   └── DermaLens_HAM10000_Colab.ipynb  # Ready-to-run free T4 GPU notebook
│   ├── artifacts/                   # model_card.json, calibration phantoms, drop-in .onnx
│   ├── tests/                       # Pytest suite (security, RGB/RGBA, quality gate, Grad-CAM, API)
│   ├── Dockerfile                   # Lightweight ONNX Runtime image (no PyTorch!)
│   └── railway.json                 # sleepApplication: true ($0 idle)
├── frontend/                        # React 18 + TypeScript + Vite + Recharts dark-slate workbench
├── docs/
│   ├── ARCHITECTURE.md
│   └── MODEL_CARD.md
├── legacy/                          # Archived original prototype + audit notes
├── docker-compose.yml
└── netlify.toml
```

## Quick Start (Local Development)

### 1. Backend (FastAPI + OpenCV + ONNX Runtime)

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate      # Windows (source .venv/bin/activate on macOS/Linux)
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 8000
```

Run backend tests:

```bash
pytest -v
```

### 2. Frontend (React + Vite)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Run frontend tests & build:

```bash
npm test
npm run build
```

## Training the Real 7-Class HAM10000 Weights (Colab / Kaggle GPU)

1. Open [`backend/ml_pipeline/DermaLens_HAM10000_Colab.ipynb`](backend/ml_pipeline/DermaLens_HAM10000_Colab.ipynb) on Google Colab or Kaggle (T4 GPU, ~8–12 min).
2. Run all cells to download HAM10000, train with lesion-grouped splitting, evaluate on held-out test lesions, and export ONNX + Grad-CAM weights.
3. Unzip the downloaded `dermalens_artifacts.zip` into `backend/artifacts/`:
   - `dermalens_ham10000.onnx`
   - `classifier_weights.npy`
   - `export_manifest.json`
   - `model_card.json`
4. Restart the backend — `/api/health` flips to `model_ready: true`, Grad-CAM heatmaps activate, and the **Model Lab** displays your real held-out Confusion Matrix, ROC curve, Sensitivity/Specificity, and ECE calibration!

## Documentation

- [Architecture Overview](docs/ARCHITECTURE.md)
- [Model Card & Ethical Notes](docs/MODEL_CARD.md)
- [Legacy Audit Notes](legacy/README.md)
