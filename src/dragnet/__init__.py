"""DragNet: learning the missing drag physics in satellite orbit prediction."""

from pathlib import Path

# Repo root = two levels above this file (src/dragnet/__init__.py -> repo).
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = REPO_ROOT / "models"
FIGURES_DIR = REPO_ROOT / "figures"
APP_DATA_DIR = REPO_ROOT / "app" / "data"

__version__ = "0.1.0"
