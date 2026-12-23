import { useState } from 'react';
import { Eye, Layers } from 'lucide-react';
import type { GradCamPayload } from '../types/api';

interface Props {
  gradcam?: GradCamPayload;
  previewDataUrl?: string;
  modelReady: boolean;
}

type ViewMode = 'original' | 'heatmap' | 'blend';

export function GradCamViewer({ gradcam, previewDataUrl, modelReady }: Props) {
  const [mode, setMode] = useState<ViewMode>('blend');
  const [alpha, setAlpha] = useState<number>(55);

  if (!gradcam) {
    return (
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              <Layers size={15} style={{ display: 'inline', marginRight: 6, color: '#38bdf8' }} />
              Normalized Crop &amp; Grad-CAM Viewer
            </h2>
            <p className="panel-sub">Shared Resize(256) → CenterCrop(224) input alignment</p>
          </div>
          <span className="badge badge-neutral">
            {modelReady ? 'Ready' : 'Awaiting ONNX Weights'}
          </span>
        </div>

        {previewDataUrl ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div className="cam-stage">
              <img src={previewDataUrl} alt="Preprocessed 224x224 RGB crop" className="cam-layer" />
            </div>
            <p style={{ fontSize: 12, color: 'var(--text-secondary)', textAlign: 'center' }}>
              Metadata-free RGB 224×224 preview verified. Exact Grad-CAM attribution heatmaps activate
              automatically once the trained <code className="mono">dermalens_ham10000.onnx</code>{' '}
              checkpoint is placed in <code className="mono">backend/artifacts/</code>.
            </p>
          </div>
        ) : (
          <div style={{ textAlign: 'center', padding: '42px 16px', color: 'var(--text-muted)' }}>
            <Eye size={28} style={{ marginBottom: 8, opacity: 0.6 }} />
            <div style={{ fontSize: 13 }}>
              Upload a photo or click any calibration sample to inspect OpenCV quality diagnostics and
              the normalized 224×224 frame.
            </div>
          </div>
        )}
      </section>
    );
  }

  return (
    <section className="panel">
      <div className="panel-header">
        <div>
          <h2 className="panel-title">Exact Grad-CAM Explainability</h2>
          <p className="panel-sub">
            Target class <code className="mono">{gradcam.target_class.toUpperCase()}</code> · Peak at (
            {(gradcam.peak_activation_x * 100).toFixed(0)}%, {(gradcam.peak_activation_y * 100).toFixed(0)}%)
            · High-focus area {(gradcam.high_focus_ratio * 100).toFixed(1)}%
          </p>
        </div>
        <div className="tabs" role="tablist" aria-label="Grad-CAM view mode">
          {(['original', 'blend', 'heatmap'] as ViewMode[]).map((item) => (
            <button
              key={item}
              type="button"
              role="tab"
              aria-selected={mode === item}
              className={`tab-btn ${mode === item ? 'active' : ''}`}
              onClick={() => setMode(item)}
            >
              {item[0].toUpperCase() + item.slice(1)}
            </button>
          ))}
        </div>
      </div>

      <div className="cam-stage">
        <img src={gradcam.original_data_url} alt="Original normalized lesion crop" className="cam-layer" />
        {mode !== 'original' && (
          <img
            src={gradcam.heatmap_data_url}
            alt="Grad-CAM activation heatmap"
            className="cam-layer"
            style={{
              opacity: mode === 'heatmap' ? 1 : alpha / 100,
              transition: 'opacity 0.12s ease',
            }}
          />
        )}
      </div>

      {mode === 'blend' && (
        <div style={{ maxWidth: 380, margin: '14px auto 0' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 4 }}>
            <span style={{ color: 'var(--text-secondary)' }}>Heatmap Overlay Opacity</span>
            <span className="mono">{alpha}%</span>
          </div>
          <input
            type="range"
            min={0}
            max={100}
            value={alpha}
            aria-label="Heatmap overlay opacity"
            onChange={(e) => setAlpha(Number(e.target.value))}
          />
        </div>
      )}
    </section>
  );
}
