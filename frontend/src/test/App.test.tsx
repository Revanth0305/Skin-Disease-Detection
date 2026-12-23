import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { App } from '../App';

const mockHealth = {
  status: 'degraded',
  service: 'DermaLens AI',
  version: '2.0.0',
  model_ready: false,
  architecture: null,
  model_reason: 'ONNX weights not installed yet.',
  classes: ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'],
};

const mockSamples = {
  samples: [
    {
      id: 'sharp-symmetric',
      title: 'Sharp & Well-Lit Phantom',
      description: '512x512 balanced lighting test target.',
      expected_quality: 'pass',
      is_synthetic: true,
      notes: 'Synthetic calibration image',
      image_url: '/api/samples/sharp-symmetric/image',
    },
  ],
  notice: 'Synthetic calibration phantoms for quality gate verification.',
};

const mockModelInfo = {
  model_ready: false,
  model_reason: 'ONNX weights not installed yet.',
  card: {
    project: 'DermaLens AI',
    status: 'awaiting_training',
    model_ready: false,
    generated_at: null,
    architecture: 'efficientnet_b0',
    dataset: {
      name: 'HAM10000 (ISIC 2018 Task 3)',
      num_classes: 7,
      classes: ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'],
      split_strategy: 'StratifiedGroupKFold (lesion_id)',
      test_images: null,
      test_unique_lesions: null,
    },
    training: null,
    metrics: null,
    limitations: ['Fitzpatrick skin-tone representation gap'],
  },
  classes: [
    {
      code: 'mel',
      name: 'Melanoma',
      short_name: 'Melanoma',
      risk_tier: 'high_attention',
      category: 'Malignant (melanocytic)',
      description: 'Pigment-producing skin cancer.',
      guidance: ['See a dermatologist'],
      color: '#f43f5e',
    },
  ],
  abcde_checklist: [
    { letter: 'A', title: 'Asymmetry', prompt: 'One half differs from the other.' },
    { letter: 'B', title: 'Border', prompt: 'Irregular or notched border.' },
    { letter: 'C', title: 'Color', prompt: 'Uneven pigmentation.' },
    { letter: 'D', title: 'Diameter', prompt: 'Larger than 6 mm.' },
    { letter: 'E', title: 'Evolving', prompt: 'Changing over time.' },
  ],
  disclaimer: 'Not a medical diagnosis.',
};

describe('DermaLens AI Workbench', () => {
  beforeEach(() => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith('/api/health')) {
          return new Response(JSON.stringify(mockHealth), { status: 200 });
        }
        if (url.endsWith('/api/samples')) {
          return new Response(JSON.stringify(mockSamples), { status: 200 });
        }
        if (url.endsWith('/api/model-info')) {
          return new Response(JSON.stringify(mockModelInfo), { status: 200 });
        }
        if (url.includes('/api/samples/sharp-symmetric/analyze')) {
          return new Response(
            JSON.stringify({
              error_code: 'MODEL_NOT_READY',
              detail: 'Drop trained ONNX model into backend/artifacts/.',
              preview_data_url: 'data:image/png;base64,AAAA',
              quality: {
                status: 'pass',
                width: 512,
                height: 512,
                mime_type: 'image/png',
                original_mode: 'RGB',
                file_size_bytes: 12000,
                blur_score: 210.4,
                brightness_mean: 162.1,
                contrast_std: 36.2,
                dark_pixel_ratio: 0,
                overexposed_pixel_ratio: 0,
                exif_stripped: true,
                issues: [],
                recommendations: ['Image passes focus, lighting, contrast, and resolution checks.'],
              },
            }),
            { status: 503 }
          );
        }
        return new Response(JSON.stringify({ detail: 'Not found' }), { status: 404 });
      })
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('renders medical disclaimer and fail-closed safety banner when untrained', async () => {
    render(<App />);
    expect(screen.getByRole('note', { name: /medical disclaimer/i })).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByText(/Fail-Closed Safety Active/i)).toBeInTheDocument();
    });
  });

  it('runs OpenCV quality check when clicking a sample phantom even without weights', async () => {
    render(<App />);
    const sampleBtn = await screen.findByText('Sharp & Well-Lit Phantom');
    fireEvent.click(sampleBtn);

    await waitFor(() => {
      expect(screen.getByText('Quality Gate Passed')).toBeInTheDocument();
      expect(screen.getByText('210.4')).toBeInTheDocument();
      expect(screen.getByText(/HTTP 503 Fail-Closed/i)).toBeInTheDocument();
    });
  });

  it('switches to Model Lab and shows honest awaiting-training state', async () => {
    render(<App />);
    fireEvent.click(screen.getByRole('button', { name: /Model Lab/i }));
    await waitFor(() => {
      expect(screen.getByText(/Zero Synthetic Metrics/i)).toBeInTheDocument();
    });
  });

  it('switches to ABCDE & Ethics tab and displays all 5 ABCDE criteria', async () => {
    render(<App />);
    fireEvent.click(screen.getByRole('button', { name: /ABCDE & Ethics/i }));
    await waitFor(() => {
      expect(screen.getByText('Asymmetry')).toBeInTheDocument();
      expect(screen.getByText('Evolving')).toBeInTheDocument();
    });
  });
});
