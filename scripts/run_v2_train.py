
"""Isolated training entry point for PPE-YOLO11 v2."""

from pathlib import Path
import os
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Set before importing src.models.train or src.config.
os.environ["PPE_ARTIFACT_DIR"] = str(
    PROJECT_ROOT / "artifacts" / "experiments" / "ppe-yolo11-v2"
)

os.environ["PPE_MLFLOW_RUN_NAME"] = "ppe-yolo11-v2-training"

from src.models.train import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
