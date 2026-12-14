
from __future__ import annotations

import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]

REPORT_PATH = ROOT / "monitoring" / "reports" / "data_drift.json"
REFERENCE_PATH = ROOT / "monitoring" / "data" / "reference_predictions.jsonl"
PRODUCTION_PATH = ROOT / "monitoring" / "data" / "predictions.jsonl"
WINDOW_PATH = ROOT / "monitoring" / "data" / "production_monitoring_start.txt"

PUSHGATEWAY_URL = os.getenv(
    "PPE_PUSHGATEWAY_URL",
    "http://127.0.0.1:9091",
).rstrip("/")

PUSH_JOB = "ppe_data_drift"

MIN_REFERENCE_SAMPLES = 100
MIN_CURRENT_SAMPLES = 30


def read_jsonl(path: Path) -> list[dict]:
    """Read JSONL records without modifying the source file."""
    if not path.is_file():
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


def parse_timestamp(value: str) -> datetime:
    """Parse an ISO timestamp and normalize it to UTC."""
    result = datetime.fromisoformat(
        value.strip().replace("Z", "+00:00")
    )

    if result.tzinfo is None:
        result = result.replace(tzinfo=timezone.utc)

    return result.astimezone(timezone.utc)


def get_sample_counts() -> tuple[int, int]:
    """Count reference and current /predict records."""
    reference_records = [
        record
        for record in read_jsonl(REFERENCE_PATH)
        if record.get("endpoint") == "/predict"
    ]

    if not WINDOW_PATH.is_file():
        raise FileNotFoundError(
            f"Monitoring window not found: {WINDOW_PATH}"
        )

    monitoring_start = parse_timestamp(
        WINDOW_PATH.read_text(encoding="utf-8")
    )

    current_count = 0

    for record in read_jsonl(PRODUCTION_PATH):
        if record.get("endpoint") != "/predict":
            continue

        timestamp = record.get("timestamp")

        if not timestamp:
            continue

        try:
            record_time = parse_timestamp(str(timestamp))
        except (TypeError, ValueError):
            continue

        if record_time >= monitoring_start:
            current_count += 1

    return len(reference_records), current_count


def escape_label(value: str) -> str:
    """Escape a Prometheus label value."""
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace('"', '\\"')
    )


def format_number(value: float) -> str:
    """Format a finite number for Prometheus exposition."""
    value = float(value)

    if not math.isfinite(value):
        raise ValueError(f"Non-finite metric value: {value}")

    return format(value, ".15g")


def add_metric(
    lines: list[str],
    name: str,
    help_text: str,
    value: float,
    labels: dict[str, str] | None = None,
) -> None:
    """Append a Prometheus gauge metric."""
    if labels is None:
        labels = {}

    label_text = ""

    if labels:
        parts = [
            f'{key}="{escape_label(val)}"'
            for key, val in sorted(labels.items())
        ]
        label_text = "{" + ",".join(parts) + "}"

    lines.append(f"# HELP {name} {help_text}")
    lines.append(f"# TYPE {name} gauge")
    lines.append(
        f"{name}{label_text} {format_number(value)}"
    )


def load_report() -> dict:
    if not REPORT_PATH.is_file():
        raise FileNotFoundError(
            f"Drift report not found: {REPORT_PATH}"
        )

    with REPORT_PATH.open("r", encoding="utf-8") as file:
        report = json.load(file)

    if not isinstance(report, dict):
        raise ValueError("Drift report must contain a JSON object.")

    return report


def extract_drift_metrics(report: dict) -> tuple[
    bool,
    float,
    float,
    dict[str, tuple[float, str]],
    dict[str, float],
]:
    """Extract overall and per-feature metrics from Evidently JSON."""
    metrics = report.get("metrics", [])
    tests = report.get("tests", [])

    drift_share = 0.0
    drifted_columns = 0.0
    computed = False

    feature_scores: dict[str, tuple[float, str]] = {}
    feature_status: dict[str, float] = {}

    for metric in metrics:
        name = str(metric.get("metric_name", ""))
        value = metric.get("value")

        if name.startswith("DriftedColumnsCount("):
            if isinstance(value, dict):
                drift_share = float(value.get("share", 0.0))
                drifted_columns = float(value.get("count", 0.0))
                computed = True

        elif name.startswith("ValueDrift("):
            config = metric.get("config", {})
            column = config.get("column")
            method = str(config.get("method", "unknown"))

            if column is not None and isinstance(value, (int, float)):
                feature_scores[str(column)] = (
                    float(value),
                    method,
                )

    for test in tests:
        params = (
            test.get("metric_config", {}).get("params", {})
        )

        column = params.get("column")
        status = test.get("status")

        if column is not None and status in {"FAIL", "SUCCESS"}:
            feature_status[str(column)] = (
                1.0 if status == "FAIL" else 0.0
            )

    return (
        computed,
        drift_share,
        drifted_columns,
        feature_scores,
        feature_status,
    )


def build_payload() -> str:
    report = load_report()

    reference_count, current_count = get_sample_counts()

    (
        computed,
        drift_share,
        drifted_columns,
        feature_scores,
        feature_status,
    ) = extract_drift_metrics(report)

    waiting = report.get("status") == "WAITING_FOR_PRODUCTION_DATA"

    ready = (
        computed
        and reference_count >= MIN_REFERENCE_SAMPLES
        and current_count >= MIN_CURRENT_SAMPLES
        and not waiting
    )

    # Use report modification time as the actual last-run timestamp.
    last_run_timestamp = REPORT_PATH.stat().st_mtime

    if not ready:
        computed = False
        drift_share = 0.0
        drifted_columns = 0.0
        feature_scores = {}
        feature_status = {}

    lines = [
        "# PPE Evidently data drift metrics",
        "# TYPE ppe_data_drift_computed gauge",
        f"ppe_data_drift_computed {int(computed)}",
        "# TYPE ppe_data_monitoring_ready gauge",
        f"ppe_data_monitoring_ready {int(ready)}",
        "# TYPE ppe_data_drift_share gauge",
        f"ppe_data_drift_share {format_number(drift_share)}",
        "# TYPE ppe_data_drifted_columns gauge",
        f"ppe_data_drifted_columns {format_number(drifted_columns)}",
        "# TYPE ppe_data_drift_reference_samples gauge",
        f"ppe_data_drift_reference_samples {reference_count}",
        "# TYPE ppe_data_drift_current_samples gauge",
        f"ppe_data_drift_current_samples {current_count}",
        "# TYPE ppe_data_drift_last_run_timestamp_seconds gauge",
        (
            "ppe_data_drift_last_run_timestamp_seconds "
            f"{format_number(last_run_timestamp)}"
        ),
    ]

    model_version = "unknown"

    if computed:
        for metric in report.get("metrics", []):
            name = str(metric.get("metric_name", ""))

            if name.startswith("DriftedColumnsCount("):
                config = metric.get("config", {})
                model_version = str(
                    report.get("metadata", {}).get(
                        "model_version",
                        config.get("model_version", "1.0.0"),
                    )
                )
                break

    lines.extend(
        [
            "# TYPE ppe_data_drift_report_info gauge",
            (
                "ppe_data_drift_report_info"
                f'{{model_version="{escape_label(model_version)}"}} 1'
            ),
        ]
    )

    if computed:
        for feature, (score, method) in sorted(feature_scores.items()):
            feature_label = {
                "feature": feature,
                "method": method,
            }

            label_text = (
                "{"
                + ",".join(
                    f'{key}="{escape_label(value)}"'
                    for key, value in sorted(feature_label.items())
                )
                + "}"
            )

            lines.append(
                f"ppe_data_drift_feature_score{label_text} "
                f"{format_number(score)}"
            )

            if feature in feature_status:
                lines.append(
                    "ppe_data_drift_feature_drifted"
                    f'{{feature="{escape_label(feature)}"}} '
                    f"{format_number(feature_status[feature])}"
                )

    return "\n".join(lines) + "\n"


def publish(payload: str) -> None:
    endpoint = (
        f"{PUSHGATEWAY_URL}/metrics/job/{PUSH_JOB}"
    )

    request = Request(
        endpoint,
        data=payload.encode("utf-8"),
        headers={
            "Content-Type": (
                "text/plain; version=0.0.4; charset=utf-8"
            )
        },
        method="PUT",
    )

    try:
        with urlopen(request, timeout=15) as response:
            if response.status not in (200, 202):
                raise RuntimeError(
                    f"Unexpected Pushgateway status: {response.status}"
                )

            print(f"Pushgateway response: HTTP {response.status}")

    except HTTPError as exc:
        raise RuntimeError(
            f"Pushgateway HTTP error: {exc.code} {exc.reason}"
        ) from exc

    except URLError as exc:
        raise RuntimeError(
            f"Cannot reach Pushgateway at {endpoint}: {exc.reason}"
        ) from exc


def main() -> int:
    try:
        payload = build_payload()
        publish(payload)

        print("\nDrift metrics published successfully.")
        print(f"Report: {REPORT_PATH}")
        print(f"Pushgateway: {PUSHGATEWAY_URL}")
        print(f"Job: {PUSH_JOB}")
        print("\nPublished metrics:\n")
        print(payload)

        return 0

    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
    ) as exc:
        print(f"\nERROR: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
