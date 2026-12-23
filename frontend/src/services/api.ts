import type {
  AnalysisResponse,
  AnalyzeOutcome,
  HealthResponse,
  ModelInfoResponse,
  SampleListResponse,
} from '../types/api';

const BASE_URL = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') ?? '';

export function apiUrl(path: string): string {
  return `${BASE_URL}${path}`;
}

async function parseJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const err = (await res.json()) as { detail?: string };
      if (err.detail) message = err.detail;
    } catch {
      // keep default message
    }
    throw new Error(message);
  }
  return (await res.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(apiUrl('/api/health'));
  return parseJson<HealthResponse>(res);
}

export async function fetchSamples(): Promise<SampleListResponse> {
  const res = await fetch(apiUrl('/api/samples'));
  return parseJson<SampleListResponse>(res);
}

export async function fetchModelInfo(): Promise<ModelInfoResponse> {
  const res = await fetch(apiUrl('/api/model-info'));
  return parseJson<ModelInfoResponse>(res);
}

async function handleAnalyzeResponse(res: Response): Promise<AnalyzeOutcome> {
  if (res.status === 503) {
    const body = await res.json();
    if (body && body.error_code === 'MODEL_NOT_READY' && body.quality) {
      return {
        kind: 'model_not_ready',
        detail: body.detail ?? 'Trained ONNX model artifacts are not installed yet.',
        quality: body.quality,
        preview_data_url: body.preview_data_url,
        disclaimer: body.disclaimer,
      };
    }
  }
  const data = await parseJson<AnalysisResponse>(res);
  return { kind: 'analyzed', data };
}

export async function analyzeUpload(file: File): Promise<AnalyzeOutcome> {
  const form = new FormData();
  form.append('file', file);
  const res = await fetch(apiUrl('/api/analyze'), {
    method: 'POST',
    body: form,
  });
  return handleAnalyzeResponse(res);
}

export async function analyzeSample(sampleId: string): Promise<AnalyzeOutcome> {
  const res = await fetch(apiUrl(`/api/samples/${encodeURIComponent(sampleId)}/analyze`), {
    method: 'POST',
  });
  return handleAnalyzeResponse(res);
}
