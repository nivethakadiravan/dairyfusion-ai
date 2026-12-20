"""Shared paths and constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_ZIP = ROOT / "data" / "raw" / "archive.zip"
RAW_DIR = ROOT / "data" / "raw" / "extracted"
PROCESSED_DIR = ROOT / "data" / "processed"
DATA_YAML = PROCESSED_DIR / "data.yaml"
PREPROCESS_REPORT = PROCESSED_DIR / "preprocess_report.json"

MODELS_DIR = ROOT / "models"
BEST_WEIGHTS = MODELS_DIR / "best.pt"
RUNS_DIR = ROOT / "runs"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_JSON = REPORTS_DIR / "metrics.json"

KB_JSON = ROOT / "knowledge_base" / "defect_knowledge_base.json"
VECTOR_DIR = ROOT / "knowledge_base" / "vector_store"

# Raw split folder -> clean split name
SPLITS = {"train_balanced": "train", "val_balanced": "val", "test": "test"}

CLASS_NAMES = [
    "cup", "dustparticle", "eyelash", "foam", "hair", "insect",
    "overfill", "plasticparticle", "residue", "underfill", "waterbubble", "waterlayer",
]

IMG_SIZE = 640
