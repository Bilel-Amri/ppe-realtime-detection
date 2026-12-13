"""Lightweight release gate for the PPE v2 test-set metrics."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

THRESHOLDS = {
    "mAP50": 0.70,
    "mAP50_95": 0.48,
    "precision": 0.80,
    "recall": 0.55,
}


def evaluate_metrics(payload: dict[str, Any]) -> list[str]:
    """Return gate failures; an empty list means all checks passed."""
    failures: list[str] = []

    if payload.get("evaluated_split") != "test":
        failures.append("evaluated_split must be 'test'")
    if payload.get("dataset_version") != "css-ppe-v2":
        failures.append("dataset_version must be 'css-ppe-v2'")

    metrics = payload.get("metrics", payload)
    if not isinstance(metrics, dict):
        return failures + ["metrics must be a JSON object"]

    for metric_name, minimum in THRESHOLDS.items():
        value = metrics.get(metric_name)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            failures.append(f"{metric_name}: missing or invalid value")
            continue
        status = "PASS" if value >= minimum else "FAIL"
        print(
            f"{status:4} {metric_name:10} "
            f"actual={value:.4f} minimum={minimum:.4f}"
        )
        if value < minimum:
            failures.append(
                f"{metric_name} {value:.4f} is below {minimum:.4f}"
            )

    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("reports/v2-test-metrics.json"),
        help="JSON metrics file (default: reports/v2-test-metrics.json)",
    )
    args = parser.parse_args()

    if not args.metrics.is_file():
        print(
            f"ERROR: metrics file not found: {args.metrics}",
            file=sys.stderr,
        )
        return 2

    try:
        payload = json.loads(args.metrics.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: cannot read metrics JSON: {exc}", file=sys.stderr)
        return 2

    if not isinstance(payload, dict):
        print(
            "ERROR: metrics file must contain a JSON object",
            file=sys.stderr,
        )
        return 2

    print(f"PPE v2 model quality gate: {args.metrics}")
    failures = evaluate_metrics(payload)
    if failures:
        print("\nQUALITY GATE FAILED:")
        for failure in failures:
            print(f"- {failure}")
        return 1

    print("\nQUALITY GATE PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
