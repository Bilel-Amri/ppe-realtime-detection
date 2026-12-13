from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.params import load_params  # noqa: E402
from src.models.evaluate import evaluate_on_test_split, print_test_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the selected PPE model on the held-out test split"
    )
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()

    params = load_params(args.params)
    evaluate_params = params["evaluate"]

    checkpoint = Path(args.model)
    dataset_yaml = Path(args.data)

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    if not dataset_yaml.is_file():
        raise FileNotFoundError(dataset_yaml)

    _, metrics = evaluate_on_test_split(
        checkpoint=checkpoint,
        dataset_yaml=dataset_yaml,
        imgsz=int(evaluate_params["imgsz"]),
        split="test",
    )

    report = print_test_report(metrics)

    payload = {
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "dataset_version": params["data"]["dataset_version"],
        "evaluated_split": "test",
        "checkpoint": str(checkpoint),
        "dataset_yaml": str(dataset_yaml),
        "imgsz": int(evaluate_params["imgsz"]),
        **report,
    }

    output = (
        PROJECT_ROOT
        / "artifacts"
        / "experiments"
        / "ppe-yolo11-v2"
        / "metrics-test.json"
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\nTest metrics saved to: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
