
from __future__ import annotations

import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "monitoring" / "data"
REPORT_DIR = ROOT / "monitoring" / "reports"

REFERENCE_PATH = DATA_DIR / "reference_predictions.jsonl"
PRODUCTION_PATH = DATA_DIR / "predictions.jsonl"
WINDOW_PATH = DATA_DIR / "production_monitoring_start.txt"

HTML_REPORT = REPORT_DIR / "data_drift.html"
JSON_REPORT = REPORT_DIR / "data_drift.json"

MIN_REFERENCE_SAMPLES = 100
MIN_CURRENT_SAMPLES = 30

FEATURE_COLUMNS = [
    "image_width",
    "image_height",
    "image_mean_luminance",
    "image_std_luminance",
    "image_aspect_ratio",
    "detection_count",
    "unique_detected_classes",
    "mean_confidence",
    "max_confidence",
    "min_confidence",
    "unknown_class_count",
    "class_count_hardhat",
    "class_count_mask",
    "class_count_no_hardhat",
    "class_count_no_mask",
    "class_count_no_safety_vest",
    "class_count_person",
    "class_count_safety_cone",
    "class_count_safety_vest",
    "class_count_machinery",
    "class_count_vehicle",
]


def load_jsonl(path: Path, required: bool = True) -> list[dict]:
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"Missing file: {path}")
        return []

    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}: {exc}"
                ) from exc

            if isinstance(record, dict):
                records.append(record)

    return records


def initialize_monitoring_window() -> datetime:
    """
    Create the monitoring start marker once.
    Older experimental predictions are excluded from future comparisons.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not WINDOW_PATH.exists():
        start_time = datetime.now(timezone.utc)
        WINDOW_PATH.write_text(
            start_time.isoformat(),
            encoding="utf-8",
        )
        print("Initialized production monitoring window.")
    else:
        value = WINDOW_PATH.read_text(encoding="utf-8").strip()
        start_time = pd.Timestamp(value).to_pydatetime()

        if start_time.tzinfo is None:
            start_time = start_time.replace(tzinfo=timezone.utc)

    return start_time.astimezone(timezone.utc)


def filter_prediction_records(records: list[dict]) -> list[dict]:
    return [
        record
        for record in records
        if record.get("endpoint") == "/predict"
    ]


def prepare_features(
    records: list[dict],
    dataset_name: str,
) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=FEATURE_COLUMNS)

    frame = pd.DataFrame(records)

    missing = [
        column
        for column in FEATURE_COLUMNS
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name} is missing feature columns: {missing}"
        )

    for column in FEATURE_COLUMNS:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

    frame[FEATURE_COLUMNS] = frame[FEATURE_COLUMNS].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    before = len(frame)
    frame = frame.dropna(subset=FEATURE_COLUMNS).copy()

    removed = before - len(frame)
    if removed:
        print(
            f"{dataset_name}: removed {removed} records "
            "with invalid feature values."
        )

    return frame[FEATURE_COLUMNS].reset_index(drop=True)


def write_waiting_report(
    reference_count: int,
    current_count: int,
    monitoring_start: datetime,
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    remaining = max(0, MIN_CURRENT_SAMPLES - current_count)

    start_text = html.escape(monitoring_start.isoformat())

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>PPE Data Drift Monitoring</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 40px; color: #222; }}
main {{ max-width: 850px; margin: auto; }}
h1 {{ color: #243b53; }}
.metric {{ padding: 16px; background: #f2f5f8; margin: 12px 0; }}
.note {{ border-left: 4px solid #d69e2e; padding: 12px; background: #fffaf0; }}
</style>
</head>
<body>
<main>
<h1>PPE Model Data Drift Report</h1>
<h2>Status: Waiting for production observations</h2>

<p>The reference dataset is ready, but the minimum production sample
threshold has not yet been reached. No statistical drift conclusion
has been calculated.</p>

<div class="metric">
<strong>Reference records:</strong> {reference_count}
</div>

<div class="metric">
<strong>Production records:</strong> {current_count}
</div>

<div class="metric">
<strong>Minimum required:</strong> {MIN_CURRENT_SAMPLES}
</div>

<div class="metric">
<strong>Additional records needed:</strong> {remaining}
</div>

<p><strong>Monitoring window begins (UTC):</strong> {start_text}</p>

<div class="note">
The reference dataset contains predictions from V1 ONNX on held-out
test images. Production records are filtered to include only
observations after the monitoring start time.
</div>

<p>This is a waiting state, not a finding that the model has no drift.</p>
</main>
</body>
</html>
"""

    HTML_REPORT.write_text(document, encoding="utf-8")

    status = {
        "status": "WAITING_FOR_PRODUCTION_DATA",
        "reference_samples": reference_count,
        "production_samples": current_count,
        "minimum_production_samples": MIN_CURRENT_SAMPLES,
        "additional_samples_needed": remaining,
        "monitoring_start_utc": monitoring_start.isoformat(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "drift_computed": False,
    }

    JSON_REPORT.write_text(
        json.dumps(status, indent=2),
        encoding="utf-8",
    )


def main() -> int:
    try:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)

        monitoring_start = initialize_monitoring_window()

        reference_records = filter_prediction_records(
            load_jsonl(REFERENCE_PATH)
        )

        production_records = filter_prediction_records(
            load_jsonl(PRODUCTION_PATH, required=False)
        )

        reference = prepare_features(
            reference_records,
            "Reference dataset",
        )

        if len(reference) < MIN_REFERENCE_SAMPLES:
            raise ValueError(
                f"Only {len(reference)} valid reference records. "
                f"At least {MIN_REFERENCE_SAMPLES} are required."
            )

        if not reference_records:
            raise ValueError("No /predict reference records found.")

        reference_versions = {
            str(record.get("model_version"))
            for record in reference_records
        }

        if len(reference_versions) != 1:
            raise ValueError(
                f"Reference contains multiple model versions: "
                f"{reference_versions}"
            )

        reference_version = next(iter(reference_versions))

        production_frame = pd.DataFrame(production_records)

        if not production_frame.empty:
            if "timestamp" not in production_frame.columns:
                raise ValueError(
                    "Production records are missing timestamps."
                )

            production_frame["_timestamp"] = pd.to_datetime(
                production_frame["timestamp"],
                utc=True,
                errors="coerce",
            )

            production_frame = production_frame[
                production_frame["_timestamp"] >= monitoring_start
            ]

            production_records = production_frame.drop(
                columns=["_timestamp"]
            ).to_dict(orient="records")

        current_versions = {
            str(record.get("model_version"))
            for record in production_records
        }

        if current_versions and current_versions != {reference_version}:
            raise ValueError(
                "Production and reference model versions differ. "
                f"Reference={reference_version}, "
                f"production={current_versions}. "
                "Generate a separate reference for the new model."
            )

        current = prepare_features(
            production_records,
            "Production dataset",
        )

        print(f"Reference records: {len(reference)}")
        print(f"Production records in monitoring window: {len(current)}")
        print(f"Model version: {reference_version}")

        if len(current) < MIN_CURRENT_SAMPLES:
            write_waiting_report(
                reference_count=len(reference),
                current_count=len(current),
                monitoring_start=monitoring_start,
            )

            print("\nSTATUS: WAITING_FOR_PRODUCTION_DATA")
            print(
                f"Need {MIN_CURRENT_SAMPLES - len(current)} "
                "more valid production predictions."
            )
            print(f"Report: {HTML_REPORT}")
            return 0

        varying_features = [
            column
            for column in FEATURE_COLUMNS
            if reference[column].nunique(dropna=True) > 1
        ]

        if not varying_features:
            raise ValueError(
                "No varying reference features are available for drift."
            )

        reference = reference[varying_features]
        current = current[varying_features]

        print(f"Features analyzed: {len(varying_features)}")

        report = Report(
            metrics=[DataDriftPreset(method="psi", threshold=0.1, drift_share=0.5)],
            metadata={
                "project": "PPE Real-time Detection",
                "model_version": reference_version,
                "reference_dataset": "140 held-out test images scored by V1 ONNX",
                "monitoring_start_utc": monitoring_start.isoformat(),
            },
            include_tests=True,
        )

        snapshot = report.run(
            current_data=current,
            reference_data=reference,
        )

        snapshot.save_html(str(HTML_REPORT))
        snapshot.save_json(str(JSON_REPORT))

        print("\nSTATUS: DRIFT_REPORT_GENERATED")
        print(f"Reference samples: {len(reference)}")
        print(f"Production samples: {len(current)}")
        print(f"Features analyzed: {len(varying_features)}")
        print(f"HTML report: {HTML_REPORT}")
        print(f"JSON report: {JSON_REPORT}")
        print(
            "Note: this report measures feature and prediction "
            "distribution changes, not concept drift."
        )

        return 0

    except Exception as exc:
        print(f"\nERROR: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
