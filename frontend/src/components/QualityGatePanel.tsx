import { AlertCircle, CheckCircle2, ShieldCheck } from 'lucide-react';
import type { QualityReport } from '../types/api';

interface Props {
  quality: QualityReport;
}

export function QualityGatePanel({ quality }: Props) {
  const badgeClass =
    quality.status === 'pass'
      ? 'badge-pass'
      : quality.status === 'warn'
        ? 'badge-warn'
        : 'badge-poor';

  const statusLabel =
    quality.status === 'pass'
      ? 'Quality Gate Passed'
      : quality.status === 'warn'
        ? 'Caution — Quality Warning'
        : 'Poor Quality — Retake Advised';

  return (
    <section className="panel" aria-label="OpenCV Image Quality Gate">
      <div className="panel-header">
        <div>
          <h2 className="panel-title">OpenCV Image Quality Gate</h2>
          <p className="panel-sub">
            {quality.width}×{quality.height}px · {quality.mime_type} · Mode {quality.original_mode} → RGB ·{' '}
            {(quality.file_size_bytes / 1024).toFixed(1)} KB
          </p>
        </div>
        <span className={`badge ${badgeClass}`}>
          {quality.status === 'pass' ? <CheckCircle2 size={12} /> : <AlertCircle size={12} />}
          {statusLabel}
        </span>
      </div>

      <div className="quality-metrics">
        <div className="metric-chip">
          <div className="metric-chip-label">Sharpness (Laplacian)</div>
          <div className="metric-chip-val mono">{quality.blur_score.toFixed(1)}</div>
        </div>
        <div className="metric-chip">
          <div className="metric-chip-label">Brightness Mean</div>
          <div className="metric-chip-val mono">{quality.brightness_mean.toFixed(1)}/255</div>
        </div>
        <div className="metric-chip">
          <div className="metric-chip-label">Contrast Std</div>
          <div className="metric-chip-val mono">{quality.contrast_std.toFixed(1)}</div>
        </div>
        <div className="metric-chip">
          <div className="metric-chip-label">Glare Clipped</div>
          <div className="metric-chip-val mono">{(quality.overexposed_pixel_ratio * 100).toFixed(1)}%</div>
        </div>
      </div>

      {quality.issues.length > 0 && (
        <ul className="list-clean" style={{ marginBottom: 12 }}>
          {quality.issues.map((issue) => (
            <li key={issue.code}>
              <span className={`badge ${issue.severity === 'poor' ? 'badge-poor' : 'badge-warn'}`}>
                {issue.severity}
              </span>
              <span style={{ color: 'var(--text-primary)' }}>{issue.message}</span>
            </li>
          ))}
        </ul>
      )}

      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          justifyContent: 'space-between',
          gap: 10,
          alignItems: 'center',
          paddingTop: 10,
          borderTop: '1px solid var(--border)',
          fontSize: 12,
          color: 'var(--text-secondary)',
        }}
      >
        <span>{quality.recommendations[0]}</span>
        {quality.exif_stripped && (
          <span className="badge badge-info">
            <ShieldCheck size={11} /> EXIF / Metadata Stripped
          </span>
        )}
      </div>
    </section>
  );
}
