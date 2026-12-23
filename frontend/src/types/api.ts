export interface HealthResponse {
  status: 'ok' | 'degraded';
  service: string;
  version: string;
  model_ready: boolean;
  architecture: string | null;
  model_reason: string | null;
  classes: string[];
}

export interface QualityIssue {
  code: string;
  severity: 'warn' | 'poor';
  message: string;
}

export interface QualityReport {
  status: 'pass' | 'warn' | 'poor';
  width: number;
  height: number;
  mime_type: string;
  original_mode: string;
  file_size_bytes: number;
  blur_score: number;
  brightness_mean: number;
  contrast_std: number;
  dark_pixel_ratio: number;
  overexposed_pixel_ratio: number;
  exif_stripped: boolean;
  issues: QualityIssue[];
  recommendations: string[];
}

export interface ClassProbability {
  code: string;
  name: string;
  short_name: string;
  probability: number;
  risk_tier: 'high_attention' | 'moderate_attention' | 'typically_benign' | string;
  category: string;
  color: string;
}

export interface GradCamPayload {
  target_class: string;
  method: string;
  peak_activation_x: number;
  peak_activation_y: number;
  high_focus_ratio: number;
  original_data_url: string;
  heatmap_data_url: string;
  overlay_data_url: string;
}

export interface AbcdeItem {
  letter: string;
  title: string;
  prompt: string;
}

export interface AnalysisResponse {
  analysis_id: string;
  source: string;
  top_class: ClassProbability;
  probabilities: ClassProbability[];
  high_attention_probability: number;
  confidence_temperature: number;
  uncertainty_threshold: number;
  is_uncertain: boolean;
  uncertainty_reason: string | null;
  educational_description: string;
  guidance: string[];
  abcde_checklist: AbcdeItem[];
  quality: QualityReport;
  gradcam: GradCamPayload;
  architecture: string;
  disclaimer: string;
}

export interface ModelNotReadyResult {
  kind: 'model_not_ready';
  detail: string;
  quality: QualityReport;
  preview_data_url: string;
  disclaimer: string;
}

export type AnalyzeOutcome =
  | { kind: 'analyzed'; data: AnalysisResponse }
  | ModelNotReadyResult;

export interface SampleItem {
  id: string;
  title: string;
  description: string;
  expected_quality: 'pass' | 'warn' | 'poor';
  is_synthetic: boolean;
  notes: string;
  image_url: string;
}

export interface SampleListResponse {
  samples: SampleItem[];
  notice: string;
}

export interface ClassMeta {
  code: string;
  name: string;
  short_name: string;
  risk_tier: string;
  category: string;
  description: string;
  guidance: string[];
  color: string;
}

export interface PerClassMetric {
  code: string;
  name: string;
  risk_tier: string;
  precision: number;
  sensitivity: number;
  specificity: number;
  f1: number;
  roc_auc: number;
  support: number;
}

export interface RocPoint {
  fpr: number;
  tpr: number;
}

export interface ModelMetrics {
  accuracy: number;
  balanced_accuracy: number;
  macro_f1: number;
  weighted_f1: number;
  macro_roc_auc: number;
  ece_uncalibrated: number;
  ece_calibrated: number;
  binary_screening: {
    positive_classes: string[];
    sensitivity: number;
    specificity: number;
    roc_auc: number;
    roc_curve: RocPoint[];
  };
  per_class: PerClassMetric[];
  confusion_matrix: number[][];
  roc_curves: Record<string, RocPoint[]>;
}

export interface ModelCard {
  project: string;
  status: 'trained' | 'awaiting_training' | string;
  model_ready: boolean;
  generated_at: string | null;
  architecture: string;
  dataset: {
    name: string;
    num_classes: number;
    classes: string[];
    split_strategy: string;
    test_images: number | null;
    test_unique_lesions: number | null;
  };
  training: {
    best_epoch: number;
    loss: string;
    dropout_before_linear: number;
    seed: number;
    temperature: number;
  } | null;
  metrics: ModelMetrics | null;
  limitations: string[];
}

export interface ModelInfoResponse {
  model_ready: boolean;
  model_reason: string | null;
  card: ModelCard;
  classes: ClassMeta[];
  abcde_checklist: AbcdeItem[];
  disclaimer: string;
}
