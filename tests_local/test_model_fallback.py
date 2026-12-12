"""Regression tests for the committed-model / committed-metrics fallback.

A fresh clone has no ``artifacts/`` folder (it is git-ignored), but it *does*
ship ``models/best.onnx``, ``models/best.pt`` and ``models/metrics.json``.
These tests pin the resolution order:

    artifacts/.../best.onnx  ->  models/best.onnx  ->  COCO fallback

and the metrics resolution:

    models/metrics.json (baseline)  ->  artifacts/metrics.json (override)

They never instantiate ONNX Runtime or Ultralytics: the ONNX detector is
replaced by a recorder and the COCO fallback is booby-trapped.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest import mock

from src.config import CFG, FALLBACK_ONNX, METRICS_FALLBACK_JSON, MODELS_DIR
from src.inference import onnx_detector, predictor
from src.inference.predictor import Detector

EXPECTED_CLASSES = [
    "Hardhat",
    "Mask",
    "NO-Hardhat",
    "NO-Mask",
    "NO-Safety Vest",
    "Person",
    "Safety Cone",
    "Safety Vest",
    "Machinery",
    "Vehicle",
]


class _RecorderOnnx:
    """Stands in for ``OnnxYoloDetector`` and records the chosen path."""

    def __init__(self, path, **_kwargs):
        self.path = Path(path)


def _fail_coco(_self):
    raise AssertionError("the COCO fallback must not be used")


def _make_weights(root: Path) -> tuple[Path, Path]:
    fallback = root / "models" / "best.onnx"
    fallback.parent.mkdir(parents=True, exist_ok=True)
    fallback.write_bytes(b"committed-onnx")
    artifact = root / "artifacts" / "runs" / "detect" / "train" / "weights"
    artifact.mkdir(parents=True, exist_ok=True)
    return fallback, artifact / "best.onnx"


def test_detector_resolves_committed_onnx_when_artifact_is_absent() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        fallback, artifact = _make_weights(Path(tmp))

        with mock.patch.object(predictor, "BEST_ONNX", artifact), mock.patch.object(
            predictor, "FALLBACK_ONNX", fallback
        ), mock.patch.object(
            onnx_detector, "OnnxYoloDetector", _RecorderOnnx
        ), mock.patch.object(
            Detector, "_load_coco_fallback", _fail_coco
        ):
            detector = Detector(backend="onnx")
            detector.load()

        assert detector.model_path == fallback
        assert detector.model_kind == "ppe-finetuned"
        assert detector.backend_request == "onnx"
        assert detector.num_classes == CFG.NUM_CLASSES == 10
        assert detector.class_names == EXPECTED_CLASSES


def test_detector_prefers_the_artifact_copy_when_it_exists() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        fallback, artifact = _make_weights(Path(tmp))
        artifact.write_bytes(b"artifact-onnx")

        with mock.patch.object(predictor, "BEST_ONNX", artifact), mock.patch.object(
            predictor, "FALLBACK_ONNX", fallback
        ), mock.patch.object(onnx_detector, "OnnxYoloDetector", _RecorderOnnx):
            detector = Detector(backend="onnx")
            detector.load()

        assert detector.model_path == artifact
        assert detector.model_kind == "ppe-finetuned"


def test_committed_metrics_are_tracked_with_the_measured_values() -> None:
    assert METRICS_FALLBACK_JSON == MODELS_DIR / "metrics.json"
    assert METRICS_FALLBACK_JSON.is_file()

    data = json.loads(METRICS_FALLBACK_JSON.read_text(encoding="utf-8"))
    assert data["test_mAP50"] == 0.7439
    assert data["test_mAP50_95"] == 0.4873
    assert data["precision"] == 0.8278
    assert data["recall"] == 0.6754
    assert data["test_images"] == 140
    assert data["test_instances"] == 1843
    assert sorted(data["per_class_ap50_95"]) == sorted(EXPECTED_CLASSES)


def test_metadata_uses_committed_metrics_when_artifact_metrics_are_absent() -> None:
    missing = MODELS_DIR / "definitely-not-present.json"

    with mock.patch.object(predictor, "METRICS_JSON", missing), mock.patch.object(
        predictor, "METRICS_FALLBACK_JSON", METRICS_FALLBACK_JSON
    ):
        detector = Detector(backend="onnx")
        detector.model_kind = "ppe-finetuned"
        metadata = detector.metadata()

    assert metadata["metrics"]["test_mAP50"] == 0.7439
    assert metadata["metrics"]["test_mAP50_95"] == 0.4873
    assert metadata["metrics"]["precision"] == 0.8278
    assert metadata["metrics"]["recall"] == 0.6754
    assert metadata["metrics"]["test_images"] == 140
    assert metadata["metrics"]["test_instances"] == 1843
    assert metadata["num_classes"] == 10
    assert [c["name"] for c in metadata["classes"]] == EXPECTED_CLASSES
    assert [c["id"] for c in metadata["classes"]] == list(range(10))


def test_artifact_metrics_override_the_committed_baseline() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        artifact_metrics = Path(tmp) / "metrics.json"
        artifact_metrics.write_text(
            json.dumps({"test_mAP50": 0.9, "test_images": 7}), encoding="utf-8"
        )

        with mock.patch.object(predictor, "METRICS_JSON", artifact_metrics), mock.patch.object(
            predictor, "METRICS_FALLBACK_JSON", METRICS_FALLBACK_JSON
        ):
            detector = Detector(backend="onnx")
            detector.model_kind = "ppe-finetuned"
            metrics = detector.metadata()["metrics"]

        assert metrics["test_mAP50"] == 0.9  # fresh evaluation wins
        assert metrics["test_images"] == 7
        assert metrics["test_instances"] == 1843  # baseline still fills the gaps
        assert metrics["recall"] == 0.6754


def test_committed_onnx_and_pt_exist() -> None:
    assert FALLBACK_ONNX.is_file(), f"missing committed ONNX: {FALLBACK_ONNX}"
    assert (MODELS_DIR / "best.pt").is_file()
