import { AlertTriangle, CheckCircle2, Download, ShieldAlert } from 'lucide-react';
import {
  Bar,
  BarChart,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { AnalysisResponse } from '../types/api';

interface Props {
  result: AnalysisResponse;
}

export function PredictionResults({ result }: Props) {
  const chartData = result.probabilities.map((p) => ({
    code: p.code.toUpperCase(),
    name: p.short_name,
    pct: Number((p.probability * 100).toFixed(1)),
    color: p.color,
  }));

  const riskBadge =
    result.top_class.risk_tier === 'high_attention'
      ? { cls: 'badge-poor', label: 'High Attention — Clinical Review' }
      : result.top_class.risk_tier === 'moderate_attention'
        ? { cls: 'badge-warn', label: 'Moderate Attention — Monitor' }
        : { cls: 'badge-pass', label: 'Typically Benign Category' };

  const exportSummary = () => {
    const payload = {
      analysis_id: result.analysis_id,
      architecture: result.architecture,
      temperature: result.confidence_temperature,
      is_uncertain: result.is_uncertain,
      top_class: result.top_class,
      probabilities: result.probabilities,
      high_attention_probability: result.high_attention_probability,
      quality: result.quality,
      disclaimer: result.disclaimer,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `dermalens-screening-${result.analysis_id.slice(0, 8)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section className="panel">
      <div className="panel-header">
        <div>
          <h2 className="panel-title">Calibrated 7-Class Screening Distribution</h2>
          <p className="panel-sub">
            Temperature-scaled softmax (T = {result.confidence_temperature.toFixed(2)}) ·{' '}
            {result.architecture}
          </p>
        </div>
        <button type="button" className="btn btn-sm" onClick={exportSummary}>
          <Download size={13} /> Export JSON
        </button>
      </div>

      {result.is_uncertain ? (
        <div className="banner banner-error" style={{ marginBottom: 14 }}>
          <ShieldAlert size={18} style={{ flexShrink: 0 }} />
          <div>
            <strong>Uncertain / Inconclusive Result.</strong> {result.uncertainty_reason}
          </div>
        </div>
      ) : (
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 12,
            padding: '13px 15px',
            borderRadius: 12,
            background: 'rgba(10, 18, 33, 0.72)',
            border: '1px solid var(--border)',
            marginBottom: 14,
          }}
        >
          <div>
            <div style={{ fontSize: 11, color: 'var(--text-muted)', textTransform: 'uppercase' }}>
              Top Predicted Pattern (Non-Diagnostic)
            </div>
            <div style={{ fontSize: 18, fontWeight: 700, marginTop: 2 }}>
              {result.top_class.short_name}{' '}
              <span className="mono" style={{ fontSize: 15, color: '#67e8f9' }}>
                {(result.top_class.probability * 100).toFixed(1)}%
              </span>
            </div>
          </div>
          <span className={`badge ${riskBadge.cls}`}>
            {result.top_class.risk_tier === 'high_attention' ? (
              <AlertTriangle size={12} />
            ) : (
              <CheckCircle2 size={12} />
            )}
            {riskBadge.label}
          </span>
        </div>
      )}

      <div style={{ width: '100%', height: 250, marginBottom: 14 }}>
        <ResponsiveContainer>
          <BarChart data={chartData} layout="vertical" margin={{ left: 6, right: 20, top: 4, bottom: 4 }}>
            <XAxis type="number" domain={[0, 100]} unit="%" stroke="#64748b" fontSize={11} />
            <YAxis type="category" dataKey="code" stroke="#cbd5e1" fontSize={11} width={48} />
            <Tooltip
              formatter={(value: number) => [`${value.toFixed(1)}%`, 'Probability']}
              contentStyle={{
                background: '#0f182c',
                border: '1px solid rgba(148,163,184,0.28)',
                borderRadius: 8,
                fontSize: 12,
              }}
            />
            <Bar dataKey="pct" radius={[0, 6, 6, 0]}>
              {chartData.map((entry) => (
                <Cell key={entry.code} fill={entry.color} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(2, minmax(0, 1fr))',
          gap: 12,
          paddingTop: 12,
          borderTop: '1px solid var(--border)',
        }}
      >
        <div>
          <div style={{ fontSize: 11.5, fontWeight: 600, marginBottom: 6 }}>Educational Context</div>
          <p style={{ fontSize: 12, color: 'var(--text-secondary)', lineHeight: 1.5 }}>
            {result.educational_description}
          </p>
          <div style={{ marginTop: 8, fontSize: 11.5, color: 'var(--text-muted)' }}>
            Combined malignant/pre-cancerous score (MEL + BCC + AKIEC):{' '}
            <strong className="mono" style={{ color: 'var(--text-primary)' }}>
              {(result.high_attention_probability * 100).toFixed(1)}%
            </strong>
          </div>
        </div>
        <div>
          <div style={{ fontSize: 11.5, fontWeight: 600, marginBottom: 6 }}>Recommended Next Steps</div>
          <ul className="list-clean">
            {result.guidance.map((tip) => (
              <li key={tip}>
                <span style={{ color: '#22d3ee' }}>•</span>
                <span>{tip}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </section>
  );
}
