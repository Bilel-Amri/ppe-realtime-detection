
"""Integrity validation for raw and materialized YOLO datasets.

Checks:
- Required train/valid/test directory structure.
- One annotation file for every image and no orphan annotations.
- Valid YOLO annotation format and class IDs.
- Finite coordinates and positive box dimensions.
- Duplicate stems across splits.
- Forbidden historical rotated augmentation copies.
- Bounding-box overflow is reported as a warning.

Empty annotation files are allowed: they represent images without objects.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from src.config import CFG


IMAGE_SUFFIXES: Set[str] = {".jpg", ".jpeg", ".png"}
SPLIT_NAMES: Tuple[str, ...] = ("train", "valid", "test")
BOUNDS_TOLERANCE = 1e-3

LabelEntry = Tuple[int, float, float, float, float]


class DatasetValidationError(ValueError):
    """Raised when a dataset fails its integrity contract."""


def _iter_files(
    directory: Path,
    suffixes: Optional[Set[str]] = None,
) -> List[Path]:
    """Return sorted files from a directory, optionally filtered by suffix."""
    if not directory.is_dir():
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
) -> Tuple[List[LabelEntry], List[str]]:
    """Parse a YOLO annotation file without silently ignoring invalid lines.

    Expected format:
        class_id x_center y_center width height

    All coordinates must be finite and width/height must be positive.
    Class IDs must be finite integers in the configured class range.
    """
    entries: List[LabelEntry] = []
    errors: List[str] = []

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        return [], [f"{path}: unable to read annotation file: {exc}"]

    for line_number, raw in enumerate(lines, start=1):
        line = raw.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) != 5:
            errors.append(
                f"{path}:{line_number}: expected 5 fields, "
                f"found {len(parts)}"
            )
            continue

        try:
            class_value = float(parts[0])

            if (
                not math.isfinite(class_value)
                or not class_value.is_integer()
            ):
                errors.append(
                    f"{path}:{line_number}: "
                    "class ID must be a finite integer"
                )
                continue

            class_id = int(class_value)

            cx, cy, width, height = (
                float(value) for value in parts[1:]
            )

        except (ValueError, OverflowError):
            errors.append(
                f"{path}:{line_number}: non-numeric or invalid field"
            )
            continue

        if not 0 <= class_id < CFG.NUM_CLASSES:
            errors.append(
                f"{path}:{line_number}: class ID {class_id} outside "
                f"0..{CFG.NUM_CLASSES - 1}"
            )
            continue

        if not all(
            math.isfinite(value)
            for value in (cx, cy, width, height)
        ):
            errors.append(
                f"{path}:{line_number}: non-finite coordinate"
            )
            continue

        if width <= 0 or height <= 0:
            errors.append(
                f"{path}:{line_number}: non-positive box size"
            )
            continue

        entries.append((class_id, cx, cy, width, height))

    return entries, errors


def _box_overflow(entry: LabelEntry) -> bool:
    """Return whether a normalized YOLO box exceeds image boundaries."""
    _, cx, cy, width, height = entry

    return (
        cx - width / 2 < -BOUNDS_TOLERANCE
        or cx + width / 2 > 1 + BOUNDS_TOLERANCE
        or cy - height / 2 < -BOUNDS_TOLERANCE
        or cy + height / 2 > 1 + BOUNDS_TOLERANCE
    )


def _validate_split_directories(
    root: Path,
    split: str,
    errors: List[str],
) -> Tuple[List[Path], List[Path]]:
    """Check that a split has both images and labels directories."""
    images_dir = root / split / "images"
    labels_dir = root / split / "labels"

    if not images_dir.is_dir():
        errors.append(
            f"[{split}] missing images directory: {images_dir}"
        )

    if not labels_dir.is_dir():
        errors.append(
            f"[{split}] missing labels directory: {labels_dir}"
        )

    return (
        _iter_files(images_dir, IMAGE_SUFFIXES),
        _iter_files(labels_dir, {".txt"}),
    )


def validate_raw_dataset(
    source_dir: str | Path,
    split_names: Sequence[str] = SPLIT_NAMES,
) -> Dict[str, object]:
    """Validate the original dataset before preprocessing.

    This function never modifies the source dataset.

    Missing and malformed annotations are errors. Empty annotation files
    are allowed, since they can represent genuine negative images.
    """
    root = Path(source_dir)

    errors: List[str] = []
    warnings: List[str] = []

    split_reports: Dict[str, object] = {}
    seen_stems: Dict[str, str] = {}

    total_images = 0
    total_labels = 0
    total_instances = 0

    if not root.is_dir():
        errors.append(
            f"raw dataset directory does not exist: {root}"
        )

    for split in split_names:
        images, labels = _validate_split_directories(
            root, split, errors
        )

        image_map = {path.stem: path for path in images}
        label_map = {path.stem: path for path in labels}

        if len(image_map) != len(images):
            errors.append(
                f"[{split}] duplicate image filenames or stems"
            )

        if len(label_map) != len(labels):
            errors.append(
                f"[{split}] duplicate annotation stems"
            )

        image_stems = set(image_map)
        label_stems = set(label_map)

        for stem in sorted(image_stems - label_stems):
            errors.append(
                f"[{split}] image without annotation: {stem}"
            )

        for stem in sorted(label_stems - image_stems):
            errors.append(
                f"[{split}] annotation without image: {stem}"
            )

        class_counts = {
            name: 0 for name in CFG.class_names()
        }

        split_instances = 0

        for stem in sorted(image_stems):
            previous = seen_stems.get(stem)

            if previous is not None:
                errors.append(
                    f"duplicate source stem '{stem}' "
                    f"in splits '{previous}' and '{split}'"
                )
            else:
                seen_stems[stem] = split

        for stem in sorted(image_stems & label_stems):
            entries, label_errors = parse_label_file_strict(
                label_map[stem]
            )

            errors.extend(label_errors)

            for entry in entries:
                class_id, _, _, _, _ = entry
                class_name = CFG.PPE_CLASSES[class_id]

                class_counts[class_name] += 1
                split_instances += 1

                if _box_overflow(entry):
                    warnings.append(
                        f"{label_map[stem]}: bounding box "
                        "slightly exceeds image boundaries"
                    )

        split_reports[split] = {
            "images": len(images),
            "labels": len(labels),
            "instances": split_instances,
            "class_instances": class_counts,
        }

        total_images += len(images)
        total_labels += len(labels)
        total_instances += split_instances

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "splits": split_reports,
        "total_images": total_images,
        "total_labels": total_labels,
        "total_instances": total_instances,
    }


def validate_dataset(
    dataset_dir: str | Path,
    expected_counts: Optional[Dict[str, int]] = None,
    splits: Sequence[str] = SPLIT_NAMES,
) -> Dict[str, object]:
    """Validate a materialized YOLO dataset and produce a report."""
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

    if not root.is_dir():
        errors.append(
            f"dataset directory does not exist: {root}"
        )
        return report

    yaml_path = root / "dataset.yaml"

    if not yaml_path.is_file():
        errors.append(
            f"missing dataset description: {yaml_path}"
        )

    seen_stems: Dict[str, str] = {}

    total_images = 0
    total_labels = 0
    total_instances = 0
    out_of_bounds = 0

    split_reports = report["splits"]

    for split in splits:
        images, labels = _validate_split_directories(
            root, split, errors
        )

        image_map = {path.stem: path for path in images}
        label_map = {path.stem: path for path in labels}

        if len(image_map) != len(images):
            errors.append(
                f"[{split}] duplicate image filenames or stems"
            )

        if len(label_map) != len(labels):
            errors.append(
                f"[{split}] duplicate annotation stems"
            )

        image_stems = set(image_map)
        label_stems = set(label_map)

        for stem in sorted(image_stems - label_stems):
            errors.append(
                f"[{split}] image without label: {stem}"
            )

        for stem in sorted(label_stems - image_stems):
            errors.append(
                f"[{split}] label without image: {stem}"
            )

        # Check overlap between train, validation and test filenames.
        for stem in sorted(image_stems):
            previous = seen_stems.get(stem)

            if previous is not None:
                errors.append(
                    f"duplicate stem '{stem}' in splits "
                    f"'{previous}' and '{split}' "
                    "(potential data leakage)"
                )
            else:
                seen_stems[stem] = split

            if stem.endswith(("_rotated", "_rotate")):
                errors.append(
                    f"[{split}] forbidden rotated augmentation copy: "
                    f"{stem}"
                )

        presence = {
            name: 0 for name in CFG.class_names()
        }

        instances = {
            name: 0 for name in CFG.class_names()
        }

        split_instances = 0

        for label_path in labels:
            entries, label_errors = parse_label_file_strict(
                label_path
            )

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
                        f"{label_path}: box slightly outside "
                        f"image bounds (class {class_name})"
                    )

        split_reports[split] = {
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
            actual = split_reports.get(split)

            actual_count = (
                actual.get("images")
                if isinstance(actual, dict)
                else None
            )

            if actual_count != expected:
                errors.append(
                    f"[{split}] expected {expected} images, "
                    f"found {actual_count}"
                )

    if total_images == 0:
        errors.append("the dataset contains no images")

    if out_of_bounds:
        warnings.append(
            f"{out_of_bounds} bounding box(es) exceed image bounds "
            f"by more than {BOUNDS_TOLERANCE}"
        )

    report["ok"] = not errors
    report["total_images"] = total_images
    report["total_labels"] = total_labels
    report["total_instances"] = total_instances

    return report


def assert_dataset_valid(report: Dict[str, object]) -> None:
    """Raise DatasetValidationError if a validation report has errors."""
    if report.get("ok"):
        return

    errors = report.get("errors") or []

    details = "\n".join(
        f"  - {error}" for error in errors
    )

    raise DatasetValidationError(
        f"dataset integrity validation failed "
        f"({len(errors)} error(s)):\n{details}"
    )


__all__ = [
    "DatasetValidationError",
    "IMAGE_SUFFIXES",
    "SPLIT_NAMES",
    "parse_label_file_strict",
    "validate_dataset",
    "validate_raw_dataset",
    "assert_dataset_valid",
]
