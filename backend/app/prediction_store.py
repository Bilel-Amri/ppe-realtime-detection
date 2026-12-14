
"""Persistent prediction-event logging for PPE model monitoring.

Stores structured prediction metadata as JSON Lines (JSONL).

Privacy:
    - Uploaded images are never stored.
    - Raw image filenames are never stored.
    - Prediction statistics are retained for drift analysis.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageStat


logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_LOG_PATH = (
    REPO_ROOT / "monitoring" / "data" / "predictions.jsonl"
)

LOG_PATH = Path(
    os.getenv("PPE_PREDICTION_LOG_PATH", str(DEFAULT_LOG_PATH))
).expanduser()

LOG_LOCK = threading.Lock()


# Stable feature names shared by reference and production datasets.
PPE_CLASSES = {
    "Hardhat": "class_count_hardhat",
    "Mask": "class_count_mask",
    "NO-Hardhat": "class_count_no_hardhat",
    "NO-Mask": "class_count_no_mask",
    "NO-Safety Vest": "class_count_no_safety_vest",
    "Person": "class_count_person",
    "Safety Cone": "class_count_safety_cone",
    "Safety Vest": "class_count_safety_vest",
    "Machinery": "class_count_machinery",
    "Vehicle": "class_count_vehicle",
}


def _finite_float(value: Any, default: float = 0.0) -> float:
    """Convert a value to a finite float."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default

    if not math.isfinite(result):
        return default

    return result


def _image_statistics(image: Image.Image) -> Dict[str, float]:
    """Extract lightweight image features without storing the image."""

    grayscale = image.convert("L")
    statistics = ImageStat.Stat(grayscale)

    width, height = image.size

    return {
        "image_mean_luminance": round(
            _finite_float(statistics.mean[0]), 4
        ),
        "image_std_luminance": round(
            _finite_float(statistics.stddev[0]), 4
        ),
        "image_aspect_ratio": round(
            width / height, 6
        ),
    }


def build_prediction_record(
    image: Image.Image,
    detections: List[Dict[str, Any]],
    inference_time_ms: float,
    endpoint: str,
    model_metadata: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Build one structured prediction-monitoring record."""

    model_metadata = model_metadata or {}

    confidences = [
        _finite_float(det.get("confidence"))
        for det in detections
    ]

    class_counts = {
        feature: 0
        for feature in PPE_CLASSES.values()
    }

    unknown_class_count = 0

    for detection in detections:
        label = str(detection.get("label", "unknown"))

        feature = PPE_CLASSES.get(label)

        if feature is None:
            unknown_class_count += 1
        else:
            class_counts[feature] += 1

    width, height = image.size

    record: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "model_version": str(
            model_metadata.get("model_version", "unknown")
        ),
        "model_kind": str(
            model_metadata.get("model_kind", "unknown")
        ),
        "backend": str(
            model_metadata.get("backend", "unknown")
        ),
        "image_width": int(width),
        "image_height": int(height),
        "inference_time_ms": round(
            max(_finite_float(inference_time_ms), 0.0), 4
        ),
        "detection_count": len(detections),
        "unique_detected_classes": len(
            {
                str(item.get("label", "unknown"))
                for item in detections
            }
        ),
        "mean_confidence": round(
            sum(confidences) / len(confidences)
            if confidences else 0.0,
            6,
        ),
        "max_confidence": round(
            max(confidences) if confidences else 0.0,
            6,
        ),
        "min_confidence": round(
            min(confidences) if confidences else 0.0,
            6,
        ),
        "unknown_class_count": unknown_class_count,
    }

    record.update(_image_statistics(image))
    record.update(class_counts)

    return record


def append_prediction_event(
    image: Image.Image,
    detections: List[Dict[str, Any]],
    inference_time_ms: float,
    endpoint: str,
    model_metadata: Dict[str, Any] | None = None,
) -> Path:
    """Append a prediction event to the JSONL monitoring log.

    The parent folder is created automatically.

    A lock protects concurrent requests handled by the same process.
    Logging failures are raised to the caller, which must not allow
    them to interrupt model inference responses.
    """

    record = build_prediction_record(
        image=image,
        detections=detections,
        inference_time_ms=inference_time_ms,
        endpoint=endpoint,
        model_metadata=model_metadata,
    )

    line = json.dumps(
        record,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ) + "\n"

    LOG_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with LOG_LOCK:
        with LOG_PATH.open(
            "a",
            encoding="utf-8",
            newline="\n",
        ) as file:
            file.write(line)

    return LOG_PATH


__all__ = [
    "PPE_CLASSES",
    "LOG_PATH",
    "build_prediction_record",
    "append_prediction_event",
]
