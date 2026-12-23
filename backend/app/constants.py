"""Canonical preprocessing constants and HAM10000 class metadata.

Shared across training (`ml_pipeline`), ONNX export, FastAPI inference, and
the Model Lab metadata endpoint so label order and transforms never drift.
"""

from __future__ import annotations

from typing import Dict, List, TypedDict

# Fixed canonical class order (alphabetical — matches ImageFolder / sklearn default)
CLASS_CODES: List[str] = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
NUM_CLASSES: int = len(CLASS_CODES)
CLASS_TO_IDX: Dict[str, int] = {code: i for i, code in enumerate(CLASS_CODES)}

# Shared ImageNet normalization & geometry (used identically in val, test, and inference)
IMAGE_RESIZE_SHORT_SIDE: int = 256
IMAGE_SIZE: int = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Screening grouping for secondary clinical sensitivity metric
MALIGNANT_OR_PRECANCEROUS_CODES = ("mel", "bcc", "akiec")


class ClassMeta(TypedDict):
    code: str
    name: str
    short_name: str
    risk_tier: str  # "high_attention" | "moderate_attention" | "typically_benign"
    category: str
    description: str
    guidance: List[str]
    color: str


CLASS_METADATA: Dict[str, ClassMeta] = {
    "akiec": {
        "code": "akiec",
        "name": "Actinic Keratoses / Intraepithelial Carcinoma",
        "short_name": "Actinic Keratosis",
        "risk_tier": "high_attention",
        "category": "Pre-cancerous / Non-melanoma",
        "description": (
            "Sun-damaged scaly or crusty lesions (including Bowen's disease) "
            "that carry potential to progress into squamous cell carcinoma if untreated."
        ),
        "guidance": [
            "Schedule a non-urgent evaluation with a board-certified dermatologist.",
            "Protect the area from UV exposure with broad-spectrum SPF 30+ sunscreen.",
            "Photograph the spot monthly to track scaling, thickening, or bleeding.",
        ],
        "color": "#f97316",
    },
    "bcc": {
        "code": "bcc",
        "name": "Basal Cell Carcinoma",
        "short_name": "Basal Cell Carcinoma",
        "risk_tier": "high_attention",
        "category": "Malignant (non-melanoma)",
        "description": (
            "The most common form of skin cancer, often appearing as a pearly, "
            "waxy bump or flat flesh-colored lesion on sun-exposed skin."
        ),
        "guidance": [
            "Book an in-person dermatology appointment for dermoscopic examination.",
            "Do not pick at, scratch, or attempt to treat the lesion at home.",
            "Note any slow growth, crusting, or sores that do not heal within 4 weeks.",
        ],
        "color": "#fb7185",
    },
    "bkl": {
        "code": "bkl",
        "name": "Benign Keratosis-like Lesions",
        "short_name": "Benign Keratosis",
        "risk_tier": "typically_benign",
        "category": "Benign",
        "description": (
            "Includes seborrheic keratoses, solar lentigines, and lichen-planus-like "
            "keratoses — common non-cancerous growths that can occasionally mimic melanoma."
        ),
        "guidance": [
            "Monitor for rapid color, border, or texture changes over time.",
            "If the spot becomes irritated, itchy, or looks different from nearby spots, have a clinician check it.",
            "Maintain routine sun protection and annual skin self-exams.",
        ],
        "color": "#38bdf8",
    },
    "df": {
        "code": "df",
        "name": "Dermatofibroma",
        "short_name": "Dermatofibroma",
        "risk_tier": "typically_benign",
        "category": "Benign",
        "description": (
            "A common, harmless fibrous skin nodule, often small, firm, and "
            "slightly hyperpigmented, frequently appearing on the lower legs."
        ),
        "guidance": [
            "Generally no action is needed unless the nodule changes rapidly or causes discomfort.",
            "Keep notes if it enlarges, darkens significantly, or begins to bleed.",
            "A dermatologist can confirm the lesion safely during a routine checkup.",
        ],
        "color": "#a78bfa",
    },
    "mel": {
        "code": "mel",
        "name": "Melanoma",
        "short_name": "Melanoma",
        "risk_tier": "high_attention",
        "category": "Malignant (melanocytic)",
        "description": (
            "A serious form of skin cancer originating in pigment-producing melanocytes. "
            "Visual AI tools cannot stage melanoma or replace biopsy confirmation."
        ),
        "guidance": [
            "Seek prompt evaluation by a dermatologist or primary care clinician for a full skin exam.",
            "Review the ABCDE checklist and note how long the lesion has been present or changing.",
            "Avoid sun exposure on the area and do not delay medical follow-up based on an AI score.",
        ],
        "color": "#f43f5e",
    },
    "nv": {
        "code": "nv",
        "name": "Melanocytic Nevi (Common Mole)",
        "short_name": "Melanocytic Nevi",
        "risk_tier": "typically_benign",
        "category": "Benign",
        "description": (
            "Common benign proliferations of melanocytes (moles). Most are harmless, "
            "though atypical or evolving moles warrant clinical monitoring."
        ),
        "guidance": [
            "Use the ABCDE self-check guide to monitor moles every 1–3 months.",
            "Apply broad-spectrum SPF 30+ sunscreen daily and avoid tanning beds.",
            "Consult a dermatologist for any 'ugly duckling' mole that differs from your others.",
        ],
        "color": "#10b981",
    },
    "vasc": {
        "code": "vasc",
        "name": "Vascular Lesions",
        "short_name": "Vascular Lesion",
        "risk_tier": "moderate_attention",
        "category": "Benign (vascular)",
        "description": (
            "Includes cherry angiomas, angiokeratomas, pyogenic granulomas, and hemorrhages "
            "involving superficial skin blood vessels."
        ),
        "guidance": [
            "Most vascular lesions are benign, though rapidly growing or bleeding spots should be examined.",
            "Protect the lesion from friction or trauma to avoid minor bleeding.",
            "Consult a clinician if a red/purple spot appears suddenly or changes in size.",
        ],
        "color": "#22d3ee",
    },
}

ABCDE_CHECKLIST = [
    {
        "letter": "A",
        "title": "Asymmetry",
        "prompt": "One half of the spot does not match the other half in shape or appearance.",
    },
    {
        "letter": "B",
        "title": "Border",
        "prompt": "Edges are irregular, scalloped, notched, blurry, or poorly defined.",
    },
    {
        "letter": "C",
        "title": "Color",
        "prompt": "Uneven distribution of shades (brown, black, tan, red, white, or blue).",
    },
    {
        "letter": "D",
        "title": "Diameter",
        "prompt": "Spot is larger than 6 mm (roughly a pencil eraser), though melanomas can be smaller.",
    },
    {
        "letter": "E",
        "title": "Evolving",
        "prompt": "Any noticeable change in size, shape, color, elevation, bleeding, or itching over weeks.",
    },
]

DISCLAIMER_TEXT = (
    "DermaLens AI is an educational machine learning demonstration — NOT a medical device "
    "and NOT a substitute for clinical diagnosis. It cannot stage skin cancer or replace "
    "in-person dermoscopy and biopsy by a qualified dermatologist."
)
