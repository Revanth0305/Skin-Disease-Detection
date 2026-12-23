# DermaLens AI — Architecture

```mermaid
flowchart LR
    U[User Upload / Sample Phantom] --> FE[React + Vite Frontend]
    FE -->|POST /api/analyze| API[FastAPI Backend]
    API --> SEC[Magic-Byte & Size Guard]
    SEC --> PREP[In-Memory Preprocess: EXIF Strip, RGB, Resize 256, CenterCrop 224]
    PREP --> CV[OpenCV Quality Gate: Blur, Brightness, Glare, Contrast, Resolution]
    CV --> CHECK{ONNX Model Ready?}
    CHECK -->|No| FAIL[HTTP 503 Fail-Closed + Quality Report + Preview]
    CHECK -->|Yes| ORT[ONNX Runtime Dual-Output: logits + feature_maps]
    ORT --> CAL[Temperature-Scaled Softmax + Uncertainty Gate]
    ORT --> CAM[Exact Grad-CAM via NumPy + OpenCV COLORMAP_TURBO]
    CAL --> RESP[JSON Response: Cache-Control no-store]
    CAM --> RESP
    RESP --> FE
```

## Key Engineering Highlights

1. **Mathematically Exact Grad-CAM Without PyTorch in Production**
   Because both ResNet-18 and EfficientNet-B0 use `GlobalAveragePool → Dropout → Linear`, the gradient of logit $c$ with respect to the last convolutional feature map $A_k$ equals the classifier weight $W_{c,k}$ (up to a positive constant). Exporting `(logits, feature_maps)` from ONNX plus `classifier_weights.npy` yields exact Grad-CAM maps inside a ~300 MB container.

2. **Strict In-Memory Privacy (`io.BytesIO`)**
   Medical/skin photos are never written to disk. Every request validates magic bytes (`JPEG`, `PNG`, `WebP`), caps upload size (10 MB) and decoded pixel count (25 MP), transposes EXIF orientation, strips metadata, and sets `Cache-Control: no-store`.

3. **Fail-Closed Safety**
   Unlike the legacy prototype (which silently served random untrained weights when `best_model.pth` was missing), `/api/health` transparently reports `model_ready: false` and `/api/analyze` returns HTTP `503` with real OpenCV quality diagnostics rather than inventing predictions.

4. **Single Source of Truth**
   `backend/app/constants.py` defines canonical HAM10000 class indices, ImageNet normalization constants, and geometry (`Resize(256) → CenterCrop(224)`). Both `ml_pipeline/` and FastAPI inference import it directly, preventing train/serve skew.
