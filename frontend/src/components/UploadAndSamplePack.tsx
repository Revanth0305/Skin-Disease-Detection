import { useRef, useState } from 'react';
import { ShieldCheck, Sparkles, UploadCloud } from 'lucide-react';
import { apiUrl } from '../services/api';
import type { SampleItem } from '../types/api';

interface Props {
  samples: SampleItem[];
  sampleNotice: string;
  selectedSampleId: string | null;
  loading: boolean;
  onUploadFile: (file: File) => void;
  onSelectSample: (sampleId: string) => void;
}

const QUALITY_BADGE: Record<SampleItem['expected_quality'], string> = {
  pass: 'badge-pass',
  warn: 'badge-warn',
  poor: 'badge-poor',
};

export function UploadAndSamplePack({
  samples,
  sampleNotice,
  selectedSampleId,
  loading,
  onUploadFile,
  onSelectSample,
}: Props) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);

  const handleFiles = (files: FileList | null) => {
    const file = files?.[0];
    if (file) onUploadFile(file);
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Upload Dermoscopy or Lesion Photo</h2>
            <p className="panel-sub">JPEG, PNG, or WebP · Max 10 MB · Processed strictly in RAM</p>
          </div>
          <span className="badge badge-pass">
            <ShieldCheck size={12} /> Zero Disk Storage
          </span>
        </div>

        <div
          className={`dropzone ${dragging ? 'dragging' : ''}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            handleFiles(e.dataTransfer.files);
          }}
        >
          <UploadCloud size={30} color="#38bdf8" />
          <div style={{ fontSize: 13.5, fontWeight: 600 }}>
            Drop an image here, or choose a file from your device
          </div>
          <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
            Magic-byte validated · EXIF/GPS metadata stripped · RGBA &amp; grayscale safe
          </div>
          <input
            ref={inputRef}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            onChange={(e) => {
              handleFiles(e.target.files);
              e.target.value = '';
            }}
          />
          <button
            type="button"
            className="btn btn-primary"
            disabled={loading}
            onClick={() => inputRef.current?.click()}
          >
            {loading ? 'Processing in memory…' : 'Select Image File'}
          </button>
        </div>
      </section>

      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              <Sparkles size={14} style={{ display: 'inline', marginRight: 6, color: '#22d3ee' }} />
              1-Click Calibration Sample Pack
            </h2>
            <p className="panel-sub">
              Test the OpenCV quality gate (sharp, blurry, dark, glare, low-res) instantly
            </p>
          </div>
          <span className="badge badge-info">Synthetic Phantoms</span>
        </div>

        <div className="sample-grid">
          {samples.map((s) => (
            <button
              key={s.id}
              type="button"
              disabled={loading}
              className={`sample-card ${selectedSampleId === s.id ? 'selected' : ''}`}
              onClick={() => onSelectSample(s.id)}
            >
              <img src={apiUrl(s.image_url)} alt={s.title} className="sample-thumb" />
              <div className="sample-meta">
                <div className="sample-title">{s.title}</div>
                <div className="sample-desc">{s.description}</div>
                <span className={`badge ${QUALITY_BADGE[s.expected_quality]}`}>
                  Expected: {s.expected_quality}
                </span>
              </div>
            </button>
          ))}
        </div>

        {sampleNotice && (
          <p style={{ marginTop: 12, fontSize: 11, color: 'var(--text-muted)', lineHeight: 1.45 }}>
            {sampleNotice}
          </p>
        )}
      </section>
    </div>
  );
}
