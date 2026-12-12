"""Regression tests for the Phase 1 reproducibility foundation.

The suite covers the contracts that make the pipeline reproducible:

* ``params.yaml`` is the single source of truth and is parsed consistently;
* the portable ``dataset.yaml`` never embeds an absolute path;
* the horizontal flip mirrors the labels, the brightness copy keeps them;
* the strict validator rejects orphan files and rotated copies;
* the manifest records hashes, split assignment and augmentation origin;
* two runs of the same preparation produce the same ``content_sha256``;
* ``evaluate.py`` resolves a CPU device instead of assuming ``cuda:0``.

It only needs Pillow and PyYAML (already used by the pipeline) and never
imports torch, Ultralytics, MLflow or onnxruntime.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from src.config import CFG
from src.data.dataset import (
    augment_train_split,
    collect_records,
    flip_entries,
    materialise_split,
    normalise_extension,
    stratified_split,
    write_dataset_yaml,
)
from src.data.manifest import (
    ORIGIN_BRIGHTNESS,
    ORIGIN_FLIP,
    ORIGIN_ORIGINAL,
    build_manifest,
    classify_origin,
    entries_equal,
    sha256_file,
    write_manifest,
)
from src.data.validation import validate_dataset
from src.models.evaluate import normalise_device, resolve_export_device, resolve_half
from src.models.train import build_train_params
from src.params import get_param, load_params, params_fingerprint

REPO_ROOT = Path(__file__).resolve().parent.parent
RATIOS = {"train": 0.80, "valid": 0.15, "test": 0.05}
TEST_PARAMS = {
    "data": {
        "dataset_version": "unit-test-v1",
        "seed": 42,
        "ratios": RATIOS,
        "augmentation": {
            "enabled": True,
            "horizontal_flip": True,
            "brightness": True,
            "brightness_factor": 1.25,
        },
    }
}


# --------------------------------------------------------------------------- #
# Synthetic corpus helpers
# --------------------------------------------------------------------------- #


def _write_image(path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    colour = ((seed * 17) % 256, (seed * 53) % 256, (seed * 97) % 256)
    Image.new("RGB", (16, 16), colour).save(path, format="JPEG", quality=90)


def _write_label(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(
        f"{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n"
        for c, cx, cy, w, h in rows
    )
    path.write_text(text, encoding="utf-8")


def _make_raw_corpus(root: Path, count: int = 20) -> Path:
    """Build a raw CSS-shaped corpus of ``count`` ``Vehicle`` images."""
    images = root / "train" / "images"
    labels = root / "train" / "labels"
    for index in range(count):
        stem = f"veh_{index:03d}"
        _write_image(images / f"{stem}.jpg", index)
        _write_label(labels / f"{stem}.txt", [(9, 0.5, 0.5, 0.3, 0.3)])
    return root


def _build_dataset(raw_root: Path, out_dir: Path, version: str = "unit-test-v1"):
    """Run the preparation functions end-to-end (without argparse)."""
    records = collect_records(raw_root)
    splits = stratified_split(records, ratios=RATIOS, seed=42)
    for name, items in splits.items():
        materialise_split(items, out_dir, name)
    stats = augment_train_split(out_dir / "train", splits["train"])
    write_dataset_yaml(out_dir / "dataset.yaml", out_dir)
    manifest = build_manifest(
        out_dir,
        dataset_version=version,
        params=TEST_PARAMS,
        source_pointer=None,
    )
    write_manifest(out_dir, manifest)
    return manifest, splits, stats


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #


def test_params_file_has_the_required_sections():
    params = load_params(REPO_ROOT / "params.yaml")
    assert params["data"]["ratios"] == RATIOS
    assert isinstance(params["data"]["seed"], int)
    assert params["data"]["augmentation"]["enabled"] is True
    assert params["train"]["imgsz"] == 640
    assert params["evaluate"]["opset"] == 12
    assert abs(sum(params["data"]["ratios"].values()) - 1.0) < 1e-9


def test_missing_params_file_returns_empty_mapping(tmp_path):
    assert load_params(tmp_path / "does-not-exist.yaml") == {}


def test_get_param_reads_nested_values():
    assert get_param(TEST_PARAMS, "data.seed") == 42
    assert get_param(TEST_PARAMS, "data.missing", "fallback") == "fallback"


def test_params_fingerprint_ignores_key_order():
    left = {"a": 1, "b": {"c": 2, "d": 3}}
    right = {"b": {"d": 3, "c": 2}, "a": 1}
    assert params_fingerprint(left) == params_fingerprint(right)
    assert params_fingerprint(left) != params_fingerprint({"a": 2, "b": {}})


# --------------------------------------------------------------------------- #
# Dataset writing
# --------------------------------------------------------------------------- #


def test_normalise_extension_keeps_jpeg():
    assert normalise_extension({"extension": ".jpeg"}) == ".jpeg"
    assert normalise_extension({"extension": "jpg"}) == ".jpg"
    assert normalise_extension({"extension": ".bmp"}) == ".jpg"
    assert normalise_extension({}) == ".jpg"


def test_dataset_yaml_is_portable(tmp_path):
    out = tmp_path / "portable"
    path = write_dataset_yaml(out / "dataset.yaml", out)
    text = path.read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines()]
    assert not any(line.startswith("path:") for line in lines)
    assert "train: train/images" in lines
    assert "val: valid/images" in lines
    assert f"nc: {CFG.NUM_CLASSES}" in lines


# --------------------------------------------------------------------------- #
# Label geometry
# --------------------------------------------------------------------------- #


def test_flip_entries_round_trip():
    entries = [(0, 0.2, 0.4, 0.1, 0.2), (9, 0.75, 0.5, 0.3, 0.4)]
    flipped = flip_entries(entries)
    assert flipped[0][1] == pytest.approx(0.8)
    restored = flip_entries(flipped)
    for original, back in zip(entries, restored):
        assert back[0] == original[0]
        assert back[1] == pytest.approx(original[1])
        assert back[2] == pytest.approx(original[2])


def test_entries_equal_tolerates_decimal_rounding():
    left = [(5, 0.5, 0.5, 0.2, 0.2)]
    right = [(5, 0.5 + 1e-9, 0.5, 0.2, 0.2)]
    assert entries_equal(left, right)
    assert not entries_equal(left, [(9, 0.5, 0.5, 0.2, 0.2)])
    assert not entries_equal(left, [])


def test_classify_origin_detects_copies_and_rejects_rotations():
    stems = {"a", "b"}
    assert classify_origin("a", stems) == (ORIGIN_ORIGINAL, None)
    assert classify_origin("a_flip", stems) == (ORIGIN_FLIP, "a")
    assert classify_origin("b_bright", stems) == (ORIGIN_BRIGHTNESS, "b")
    with pytest.raises(ValueError):
        classify_origin("a_rotated", stems)


# --------------------------------------------------------------------------- #
# Validation and manifests
# --------------------------------------------------------------------------- #


def test_sha256_file_is_stable(tmp_path):
    path = tmp_path / "payload.bin"
    path.write_bytes(b"abc")
    digest = sha256_file(path)
    assert len(digest) == 64
    assert digest == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_validation_and_manifest_are_consistent(tmp_path):
    raw = _make_raw_corpus(tmp_path / "raw")
    out = tmp_path / "dataset"
    manifest, splits, stats = _build_dataset(raw, out)

    report = validate_dataset(out)
    assert report["ok"] is True
    assert report["errors"] == []
    assert report["total_images"] == report["total_labels"]
    assert stats["flipped"] > 0 and stats["brightened"] > 0

    assert manifest["dataset_version"] == "unit-test-v1"
    assert manifest["augmentation"]["horizontal_flip"] == stats["flipped"]
    assert manifest["augmentation"]["brightness"] == stats["brightened"]
    assert manifest["augmentation"]["rotated"] == 0
    assert manifest["content_sha256"]

    origins = {item["origin"] for item in manifest["images"]}
    assert origins == {ORIGIN_ORIGINAL, ORIGIN_FLIP, ORIGIN_BRIGHTNESS}
    for item in manifest["images"]:
        assert len(item["sha256"]) == 64
        if item["origin"] != ORIGIN_ORIGINAL:
            assert item["source_image"] is not None
            assert item["file"].startswith(f"{item['split']}/images/")
    for item in manifest["labels"]:
        assert len(item["sha256"]) == 64
        assert item["instances"] >= 1

    # The manifest is written on disk and is valid JSON.
    on_disk = (out / "dataset_manifest.json").read_text(encoding="utf-8")
    assert manifest["content_sha256"] in on_disk


def test_validator_rejects_orphans_and_rotated_copies(tmp_path):
    raw = _make_raw_corpus(tmp_path / "raw")
    out = tmp_path / "dataset"
    _build_dataset(raw, out)

    rotated_image = out / "train" / "images" / "veh_000_rotated.jpg"
    rotated_label = out / "train" / "labels" / "veh_000_rotated.txt"
    rotated_image.write_bytes((out / "train" / "images" / "veh_000.jpg").read_bytes())
    rotated_label.write_text(
        (out / "train" / "labels" / "veh_000.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    report = validate_dataset(out)
    assert report["ok"] is False
    assert any("forbidden rotated" in error for error in report["errors"])

    rotated_image.unlink()
    rotated_label.unlink()
    (out / "train" / "labels" / "veh_001.txt").unlink()
    report = validate_dataset(out)
    assert report["ok"] is False
    assert any("image without label" in error for error in report["errors"])


def test_prepare_is_deterministic(tmp_path):
    raw = _make_raw_corpus(tmp_path / "raw")
    first, _, _ = _build_dataset(raw, tmp_path / "run-a")
    second, _, _ = _build_dataset(raw, tmp_path / "run-b")

    assert first["content_sha256"] == second["content_sha256"]
    assert first["class_names"] == second["class_names"]
    assert first["augmentation"] == second["augmentation"]
    assert [image["file"] for image in first["images"]] == [
        image["file"] for image in second["images"]
    ]


# --------------------------------------------------------------------------- #
# Training / evaluation portability
# --------------------------------------------------------------------------- #


def test_build_train_params_reads_params_yaml():
    params = load_params(REPO_ROOT / "params.yaml")
    built = build_train_params(params)

    assert built["epochs"] == params["train"]["epochs"]
    assert built["batch"] == params["train"]["batch"]
    assert built["optimizer"] == params["train"]["optimizer"]
    assert built["device"] is None  # "auto" lets Ultralytics choose
    assert built["mosaic"] == params["train"]["augmentation"]["mosaic"]
    assert built["seed"] == params["data"]["seed"]


def test_build_train_params_falls_back_to_cfg():
    built = build_train_params({})
    assert built["epochs"] == CFG.EPOCHS
    assert built["batch"] == CFG.BATCH_SIZE
    assert built["seed"] == CFG.SEED
    assert "optimizer" not in built


def test_evaluate_device_resolution_is_cpu_safe():
    assert resolve_export_device(False) == "cpu"
    assert resolve_export_device(True) == 0
    assert normalise_device("cpu") == "cpu"
    assert normalise_device(0) == 0
    assert resolve_half("cpu") is False
    assert resolve_half("cuda:0") is True
    assert resolve_half(0) is True
