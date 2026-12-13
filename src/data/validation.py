"""Integrity validation for a materialised YOLO dataset.

This module is intentionally independent from the preparation code: it reads
the directory that was actually written and rejects it when the images,
labels, split assignments or YOLO coordinates are inconsistent.

The checks are strict about things that make a dataset unusable (missing
label, orphan label, invalid class id, non-finite coordinate, non-positive
box) and *warn* about boxes that slightly overflow the image (raw Roboflow
labels sometimes do).  Rotated augmentation copies are always rejected: the
historical pipeline produced them with untransformed labels, which corrupts
every bounding box.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from src.config import CFG

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SPLIT_NAMES: Tuple[str, ...] = ("train", "valid", "test")
BOUNDS_TOLERANCE = 1e-3


class DatasetValidationError(ValueError):
    """Raised when a dataset does not satisfy the integrity contract."""


def _iter_files(directory: Path, suffixes: Optional[set] = None) -> List[Path]:
    if not directory.exists():
        return []
    files: List[Path] = []
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        if suffixes is not None and path.suffix.lower() not in suffixes:
            continue
        files.append(path)
    return files


def parse_label_file_strict(
    path: Path,
) -> Tuple[List[Tuple[int, float, float, float, float]], List[str]]:
    """Parse a YOLO label file and return ``(entries, errors)``.

    Unlike :func:`src.data.dataset.parse_label_file`, malformed lines are
    reported instead of silently skipped.
    """
    entries: List[Tuple[int, float, float, float, float]] = []
    errors: List[str] = []
    for line_number, raw in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(
                f"{path}:{line_number}: expected 5 fields, found {len(parts)}"
            )
            continue
        try:
            class_value = float(parts[0])

            if (
                not math.isfinite(class_value)
                or not class_value.is_integer()
            ):
                errors.append(
                    f'{path}:{line_number}: class ID must be a finite integer'
                )
                continue

            class_id = int(class_value)

            cx, cy, width, height = (
                float(value) for value in parts[1:]
            )

        except (ValueError, OverflowError):
            errors.append(
                f'{path}:{line_number}: non-numeric or invalid field'
            )
            continue

        if not 0 <= class_id < CFG.NUM_CLASSES:
            errors.append(
                f"{path}:{line_number}: class id {class_id} outside "
                f"0..{CFG.NUM_CLASSES - 1}"
            )
            continue
        if not all(math.isfinite(value) for value in (cx, cy, width, height)):
            errors.append(f"{path}:{line_number}: non-finite coordinate")
            continue
        if width <= 0 or height <= 0:
            errors.append(f"{path}:{line_number}: non-positive box size")
            continue
        entries.append((class_id, cx, cy, width, height))
    return entries, errors


def _box_overflow(entry: Tuple[int, float, float, float, float]) -> bool:
    _, cx, cy, width, height = entry
    return (
        cx - width / 2 < -BOUNDS_TOLERANCE
        or cx + width / 2 > 1 + BOUNDS_TOLERANCE
        or cy - height / 2 < -BOUNDS_TOLERANCE
        or cy + height / 2 > 1 + BOUNDS_TOLERANCE
    )


def validate_dataset(
    dataset_dir: str | Path,
    expected_counts: Optional[Dict[str, int]] = None,
    splits: Sequence[str] = SPLIT_NAMES,
) -> Dict[str, object]:
    """Validate a materialised dataset and return a JSON-serialisable report.

    The report always contains ``ok``, ``errors``, ``warnings`` and ``splits``.
    The caller decides whether to raise (:func:`assert_dataset_valid`).
    """
    root = Path(dataset_dir)
    errors: List[str] = []
    warnings: List[str] = []
    report: Dict[str, object] = {
        "ok": False,
        "errors": errors,
        "warnings": warnings,
        "splits": {},
        "total_images": 0,
        "total_labels": 0,
        "total_instances": 0,
    }

    if not root.exists():
        errors.append(f"dataset directory does not exist: {root}")
        return report
    yaml_path = root / "dataset.yaml"
    if not yaml_path.exists():
        errors.append(f"missing dataset description: {yaml_path}")

    seen_stems: Dict[str, str] = {}
    total_images = 0
    total_labels = 0
    total_instances = 0
    out_of_bounds = 0

    for split in splits:
        images_dir = root / split / "images"
        labels_dir = root / split / "labels"
        if not images_dir.exists():
            errors.append(f"[{split}] missing images directory: {images_dir}")
        if not labels_dir.exists():
            errors.append(f"[{split}] missing labels directory: {labels_dir}")

        images = _iter_files(images_dir, IMAGE_SUFFIXES)
        labels = _iter_files(labels_dir, {".txt"})
        image_stems = {path.stem for path in images}
        label_stems = {path.stem for path in labels}

        for stem in sorted(image_stems - label_stems):
            errors.append(f"[{split}] image without label: {stem}")
        for stem in sorted(label_stems - image_stems):
            errors.append(f"[{split}] label without image: {stem}")

        for stem in sorted(image_stems & label_stems):
            previous = seen_stems.get(stem)
            if previous is not None:
                errors.append(
                    f"duplicate stem '{stem}' in splits '{previous}' and '{split}' "
                    "(potential train/test leakage)"
                )
            else:
                seen_stems[stem] = split
            if stem.endswith("_rotated") or stem.endswith("_rotate"):
                errors.append(
                    f"[{split}] forbidden rotated augmentation copy: {stem}"
                )

        presence = {name: 0 for name in CFG.class_names()}
        instances = {name: 0 for name in CFG.class_names()}
        split_instances = 0
        for label_path in labels:
            entries, label_errors = parse_label_file_strict(label_path)
            errors.extend(label_errors)
            for entry in entries:
                class_id = entry[0]
                class_name = CFG.PPE_CLASSES[class_id]
                presence[class_name] = 1
                instances[class_name] += 1
                split_instances += 1
                if _box_overflow(entry):
                    out_of_bounds += 1
                    warnings.append(
                        f"{label_path}: box slightly outside the image "
                        f"(class {class_name})"
                    )

        report["splits"][split] = {  # type: ignore[index]
            "images": len(images),
            "labels": len(labels),
            "instances": split_instances,
            "image_presence": presence,
            "instance_count": instances,
        }
        total_images += len(images)
        total_labels += len(labels)
        total_instances += split_instances

    if expected_counts:
        for split, expected in expected_counts.items():
            actual = report["splits"].get(split, {}).get("images")  # type: ignore[union-attr]
            if actual != expected:
                errors.append(
                    f"[{split}] expected {expected} images, found {actual}"
                )

    if total_images == 0:
        errors.append("the dataset contains no image")
    if out_of_bounds:
        warnings.append(
            f"{out_of_bounds} label(s) exceed the image bounds by more than "
            f"{BOUNDS_TOLERANCE}; review before training"
        )

    report["ok"] = not errors
    report["total_images"] = total_images
    report["total_labels"] = total_labels
    report["total_instances"] = total_instances
    return report


def validate_raw_dataset(
    source_dir: str | Path,
    split_names: Sequence[str] = SPLIT_NAMES,
) -> Dict[str, object]:
    """Validate the original dataset before any preprocessing or deletion."""
    root = Path(source_dir)
    errors: List[str] = []
    warnings: List[str] = []
    split_reports: Dict[str, object] = {}
    seen_stems: Dict[str, str] = {}

    total_images = 0
    total_labels = 0
    total_instances = 0

    if not root.is_dir():
        errors.append(f"raw dataset directory does not exist: {root}")

    for split in split_names:
        images_dir = root / split / "images"
        labels_dir = root / split / "labels"

        if not images_dir.is_dir():
            errors.append(f"[{split}] missing images directory")
        if not labels_dir.is_dir():
            errors.append(f"[{split}] missing labels directory")

        images = _iter_files(images_dir, IMAGE_SUFFIXES)
        labels = _iter_files(labels_dir, {".txt"})

        image_map = {p.stem: p for p in images}
        label_map = {p.stem: p for p in labels}

        if len(image_map) != len(images):
            errors.append(f"[{split}] duplicate image filenames/stems")
        if len(label_map) != len(labels):
            errors.append(f"[{split}] duplicate label stems")

        for stem in sorted(set(image_map) - set(label_map)):
            errors.append(f"[{split}] image without annotation: {stem}")

        for stem in sorted(set(label_map) - set(image_map)):
            errors.append(f"[{split}] annotation without image: {stem}")

        instances = 0
        class_counts = {name: 0 for name in CFG.class_names()}

        for stem in sorted(set(image_map) & set(label_map)):
            previous = seen_stems.get(stem)
            if previous is not None:
                errors.append(
                    f"duplicate source stem '{stem}' in {previous} and {split}"
                )
            else:
                seen_stems[stem] = split

            entries, label_errors = parse_label_file_strict(label_map[stem])
            errors.extend(label_errors)

            for entry in entries:
                class_name = CFG.PPE_CLASSES[entry[0]]
                class_counts[class_name] += 1
                instances += 1

                if _box_overflow(entry):
                    warnings.append(
                        f"{label_map[stem]}: bounding box outside image bounds"
                    )

        split_reports[split] = {
            "images": len(images),
            "labels": len(labels),
            "instances": instances,
            "class_instances": class_counts,
        }

        total_images += len(images)
        total_labels += len(labels)
        total_instances += instances

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "splits": split_reports,
        "total_images": total_images,
        "total_labels": total_labels,
        "total_instances": total_instances,
    }


def assert_dataset_valid(report: Dict[str, object]) -> None:
    """Raise :class:`DatasetValidationError` when ``report['ok']`` is false."""
    if report.get("ok"):
        return
    errors = report.get("errors") or []
    details = "\n".join(f"  - {error}" for error in errors)
    raise DatasetValidationError(
        f"dataset integrity validation failed ({len(errors)} error(s)):\n{details}"
    )


__all__ = [
    "DatasetValidationError",
    "IMAGE_SUFFIXES",
    "SPLIT_NAMES",
    "parse_label_file_strict",
    "validate_dataset",
    "assert_dataset_valid",
    "validate_raw_dataset",

]
