import { AlertTriangle } from 'lucide-react';

interface Props {
  text?: string;
}

export function DisclaimerBanner({ text }: Props) {
  return (
    <div className="banner banner-disclaimer" role="note" aria-label="Medical disclaimer">
      <AlertTriangle size={17} style={{ flexShrink: 0, marginTop: 1 }} />
      <div>
        <strong>Educational Research Prototype — Not a Medical Diagnosis.</strong>{' '}
        {text ??
          'DermaLens AI cannot diagnose, stage, or rule out skin cancer. Always consult a board-certified dermatologist for concerning or changing skin lesions.'}
      </div>
    </div>
  );
}
