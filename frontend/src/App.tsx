import { useEffect, useState } from 'react';
import {
  Activity,
  AlertCircle,
  BookOpen,
  FlaskConical,
  RefreshCw,
  ScanSearch,
  ShieldCheck,
} from 'lucide-react';
import { DisclaimerBanner } from './components/DisclaimerBanner';
import { GradCamViewer } from './components/GradCamViewer';
import { ModelLab } from './components/ModelLab';
import { PredictionResults } from './components/PredictionResults';
import { QualityGatePanel } from './components/QualityGatePanel';
import { UploadAndSamplePack } from './components/UploadAndSamplePack';
import {
  analyzeSample,
  analyzeUpload,
  fetchHealth,
  fetchModelInfo,
  fetchSamples,
} from './services/api';
import type {
  AbcdeItem,
  AnalyzeOutcome,
  HealthResponse,
  ModelInfoResponse,
  SampleItem,
} from './types/api';

type NavTab = 'screening' | 'model-lab' | 'abcde';

const FALLBACK_ABCDE: AbcdeItem[] = [
  { letter: 'A', title: 'Asymmetry', prompt: 'One half of the spot does not match the other half in shape or appearance.' },
  { letter: 'B', title: 'Border', prompt: 'Edges are irregular, scalloped, notched, blurry, or poorly defined.' },
  { letter: 'C', title: 'Color', prompt: 'Uneven distribution of shades (brown, black, tan, red, white, or blue).' },
  { letter: 'D', title: 'Diameter', prompt: 'Spot is larger than 6 mm (roughly a pencil eraser), though melanomas can be smaller.' },
  { letter: 'E', title: 'Evolving', prompt: 'Any noticeable change in size, shape, color, elevation, bleeding, or itching over weeks.' },
];

export function App() {
  const [tab, setTab] = useState<NavTab>('screening');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [sampleNotice, setSampleNotice] = useState('');
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null);
  const [outcome, setOutcome] = useState<AnalyzeOutcome | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadBootstrap = async () => {
    setError(null);
    try {
      const [h, s, m] = await Promise.all([fetchHealth(), fetchSamples(), fetchModelInfo()]);
      setHealth(h);
      setSamples(s.samples);
      setSampleNotice(s.notice);
      setModelInfo(m);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to reach DermaLens AI backend API.');
    }
  };

  useEffect(() => {
    void loadBootstrap();
  }, []);

  const handleUpload = async (file: File) => {
    setLoading(true);
    setError(null);
    setSelectedSampleId(null);
    try {
      const res = await analyzeUpload(file);
      setOutcome(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Image processing failed.');
    } finally {
      setLoading(false);
    }
  };

  const handleSelectSample = async (sampleId: string) => {
    setLoading(true);
    setError(null);
    setSelectedSampleId(sampleId);
    try {
      const res = await analyzeSample(sampleId);
      setOutcome(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Sample analysis failed.');
    } finally {
      setLoading(false);
    }
  };

  const abcdeItems = modelInfo?.abcde_checklist ?? FALLBACK_ABCDE;
  const activeQuality =
    outcome?.kind === 'analyzed'
      ? outcome.data.quality
      : outcome?.kind === 'model_not_ready'
        ? outcome.quality
        : null;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">
            <ScanSearch size={20} strokeWidth={2.4} />
          </div>
          <div>
            <div className="brand-title">DermaLens AI</div>
            <div className="brand-sub">HAM10000 · ONNX · CV</div>
          </div>
        </div>

        <nav className="nav-list" aria-label="Primary navigation">
          <button
            type="button"
            className={`nav-item ${tab === 'screening' ? 'active' : ''}`}
            onClick={() => setTab('screening')}
          >
            <Activity size={16} /> Screening Lab
          </button>
          <button
            type="button"
            className={`nav-item ${tab === 'model-lab' ? 'active' : ''}`}
            onClick={() => setTab('model-lab')}
          >
            <FlaskConical size={16} /> Model Lab
          </button>
          <button
            type="button"
            className={`nav-item ${tab === 'abcde' ? 'active' : ''}`}
            onClick={() => setTab('abcde')}
          >
            <BookOpen size={16} /> ABCDE &amp; Ethics
          </button>
        </nav>

        <div className="sidebar-footer">
          <div className="footer-row">
            <span style={{ color: 'var(--text-secondary)' }}>API Status</span>
            <span>
              <span className={`status-dot ${health ? (health.model_ready ? 'ok' : 'warn') : 'err'}`} />
              {health ? (health.model_ready ? 'Model Ready' : 'CV Ready') : 'Offline'}
            </span>
          </div>
          <div className="footer-row">
            <span style={{ color: 'var(--text-secondary)' }}>Privacy</span>
            <span className="mono" style={{ color: '#6ee7b7' }}>
              RAM-Only
            </span>
          </div>
          <div className="footer-row">
            <span style={{ color: 'var(--text-secondary)' }}>Classes</span>
            <span className="mono">7 (ISIC)</span>
          </div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div>
            <h1>
              {tab === 'screening'
                ? 'Screening Workbench'
                : tab === 'model-lab'
                  ? 'Model Card & Evaluation Lab'
                  : 'ABCDE Self-Check & Responsible AI'}
            </h1>
            <p>
              In-memory OpenCV quality gating · Calibrated 7-class ONNX inference · Exact Grad-CAM explainability
            </p>
          </div>
          <button type="button" className="btn btn-sm" onClick={() => void loadBootstrap()}>
            <RefreshCw size={13} /> Refresh Status
          </button>
        </header>

        <main className="content">
          <DisclaimerBanner text={modelInfo?.disclaimer} />

          {error && (
            <div className="banner banner-error" role="alert">
              <AlertCircle size={16} style={{ flexShrink: 0 }} />
              <span>{error}</span>
            </div>
          )}

          {health && !health.model_ready && tab === 'screening' && (
            <div className="banner banner-info">
              <ShieldCheck size={17} style={{ flexShrink: 0 }} />
              <div>
                <strong>Fail-Closed Safety Active:</strong> Trained ONNX weights are not installed yet, so{' '}
                <code className="mono">/api/analyze</code> refuses to serve random predictions. The real{' '}
                <strong>OpenCV Image Quality Gate</strong>, EXIF stripping, RGB normalization, and all 6
                calibration phantoms work live right now — inspect the{' '}
                <button
                  type="button"
                  style={{
                    background: 'none',
                    border: 'none',
                    color: '#67e8f9',
                    textDecoration: 'underline',
                    padding: 0,
                    fontSize: 'inherit',
                  }}
                  onClick={() => setTab('model-lab')}
                >
                  Model Lab
                </button>{' '}
                for the 1-click Colab/Kaggle GPU training instructions.
              </div>
            </div>
          )}

          {tab === 'screening' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
              <div className="grid-workbench">
                <UploadAndSamplePack
                  samples={samples}
                  sampleNotice={sampleNotice}
                  selectedSampleId={selectedSampleId}
                  loading={loading}
                  onUploadFile={(f) => void handleUpload(f)}
                  onSelectSample={(id) => void handleSelectSample(id)}
                />

                <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
                  <GradCamViewer
                    gradcam={outcome?.kind === 'analyzed' ? outcome.data.gradcam : undefined}
                    previewDataUrl={
                      outcome?.kind === 'model_not_ready' ? outcome.preview_data_url : undefined
                    }
                    modelReady={Boolean(health?.model_ready)}
                  />

                  {activeQuality && <QualityGatePanel quality={activeQuality} />}
                </div>
              </div>

              {outcome?.kind === 'analyzed' && <PredictionResults result={outcome.data} />}

              {outcome?.kind === 'model_not_ready' && (
                <section className="panel">
                  <div className="panel-header">
                    <h2 className="panel-title">Model Artifacts Pending — Quality Pipeline Verified</h2>
                    <span className="badge badge-warn">HTTP 503 Fail-Closed</span>
                  </div>
                  <p style={{ fontSize: 12.5, color: 'var(--text-secondary)', lineHeight: 1.55 }}>
                    {outcome.detail}
                  </p>
                </section>
              )}
            </div>
          )}

          {tab === 'model-lab' && <ModelLab info={modelInfo} />}

          {tab === 'abcde' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
              <section className="panel">
                <div className="panel-header">
                  <div>
                    <h2 className="panel-title">ABCDE Self-Check Guide for Pigmented Lesions</h2>
                    <p className="panel-sub">
                      Recognized dermatology education checklist for knowing when to seek an in-person exam
                    </p>
                  </div>
                  <span className="badge badge-info">Non-Diagnostic</span>
                </div>

                <div className="abcde-grid">
                  {abcdeItems.map((item) => (
                    <div key={item.letter} className="abcde-card">
                      <div className="abcde-letter">{item.letter}</div>
                      <div style={{ fontSize: 13.5, fontWeight: 600 }}>{item.title}</div>
                      <p style={{ fontSize: 12, color: 'var(--text-secondary)', lineHeight: 1.45 }}>
                        {item.prompt}
                      </p>
                    </div>
                  ))}
                </div>
              </section>

              <div className="grid-2">
                <section className="panel">
                  <h2 className="panel-title" style={{ marginBottom: 10 }}>
                    Privacy-First Architecture
                  </h2>
                  <ul className="list-clean">
                    <li>
                      <span style={{ color: '#10b981' }}>•</span>
                      <span>
                        Uploaded photos stay strictly inside <code className="mono">io.BytesIO</code> RAM
                        buffers — zero writes to disk, zero retained medical photos.
                      </span>
                    </li>
                    <li>
                      <span style={{ color: '#10b981' }}>•</span>
                      <span>
                        EXIF / GPS metadata is stripped automatically upon decoding before any crop is
                        encoded back as a preview PNG.
                      </span>
                    </li>
                    <li>
                      <span style={{ color: '#10b981' }}>•</span>
                      <span>
                        Magic-byte inspection enforces JPEG, PNG, and WebP only with strict byte-size and
                        decompression-bomb pixel limits.
                      </span>
                    </li>
                    <li>
                      <span style={{ color: '#10b981' }}>•</span>
                      <span>
                        All analysis responses return <code className="mono">Cache-Control: no-store</code>.
                      </span>
                    </li>
                  </ul>
                </section>

                <section className="panel">
                  <h2 className="panel-title" style={{ marginBottom: 10 }}>
                    Clinical Safety &amp; Bias Disclosure
                  </h2>
                  <ul className="list-clean">
                    <li>
                      <span style={{ color: '#f59e0b' }}>•</span>
                      <span>
                        Replaces the legacy prototype&apos;s unsafe hardcoded &ldquo;Advanced Melanoma&rdquo;
                        staging label with calibrated risk categories and clinical referral guidance.
                      </span>
                    </li>
                    <li>
                      <span style={{ color: '#f59e0b' }}>•</span>
                      <span>
                        Uncertainty gating flags predictions below the confidence threshold as{' '}
                        <em>Inconclusive — Consult a Dermatologist</em>.
                      </span>
                    </li>
                    <li>
                      <span style={{ color: '#f59e0b' }}>•</span>
                      <span>
                        Skin-tone equity: HAM10000 skews heavily toward Fitzpatrick I–III skin types.
                        Performance on darker skin tones (IV–VI) is not guaranteed without external validation.
                      </span>
                    </li>
                  </ul>
                </section>
              </div>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
