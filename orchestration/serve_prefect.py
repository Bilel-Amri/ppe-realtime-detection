
"""Register and serve the daily PPE MLOps verification deployment."""

from __future__ import annotations

import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault(
    "PREFECT_API_URL",
    "http://127.0.0.1:4200/api",
)

from prefect.client.schemas.schedules import CronSchedule

from orchestration.prefect_flow import ppe_v2_mlops_pipeline


def main() -> None:
    schedule = CronSchedule(
        cron="0 8 * * *",
        timezone="Africa/Tunis",
    )

    print("Registering PPE daily MLOps deployment.")
    print("Schedule: Every day at 08:00 (Africa/Tunis)")
    print("Dataset preparation: disabled")
    print("Model training: disabled")
    print("Evaluation recomputation: disabled")
    print("V2 artifact verification: enabled")
    print("V2 model quality gate: enabled")
    print("Evidently production drift report: enabled")
    print("Production drift monitoring model: V1 ONNX")
    print("Automatic model promotion: disabled")

    ppe_v2_mlops_pipeline.serve(
        name="ppe-v2-daily-quality-check",
        schedules=[schedule],
        parameters={
            "run_prepare": False,
            "recompute_evaluation": False,
            "generate_drift_report": True,
        },
        description=(
            "Daily verification of PPE v2 artifacts and test-set "
            "quality thresholds, plus Evidently data-drift monitoring "
            "of the deployed V1 ONNX production predictions. "
            "Does not train or automatically promote models."
        ),
        tags=[
            "ppe",
            "mlops",
            "quality-gate",
            "data-drift",
            "daily",
        ],
        limit=1,
        pause_on_shutdown=True,
    )


if __name__ == "__main__":
    main()
