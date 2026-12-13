from pathlib import Path
import os
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

V2_ARTIFACT_DIR = (
    PROJECT_ROOT / "artifacts" / "experiments" / "ppe-yolo11-v2"
)

os.environ["PPE_ARTIFACT_DIR"] = str(V2_ARTIFACT_DIR)
os.environ.setdefault("MLFLOW_RUN_NAME", "ppe-yolo11-v2-evaluate")

from src.models.evaluate import main  # noqa: E402


if __name__ == "__main__":
    main()
