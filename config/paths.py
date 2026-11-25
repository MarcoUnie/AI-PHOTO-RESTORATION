"""Default project and external storage paths."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"

DEFAULT_DATASETS_DIR = DATASETS_DIR
DEFAULT_MODEL_CACHE_DIR = MODELS_DIR / "pretrained"
DEFAULT_EXPORT_DIR = PROJECT_ROOT / "exports"
