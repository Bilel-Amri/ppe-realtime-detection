"""Dataset manifests: hashes, split assignment and augmentation provenance.

A manifest is the auditable companion of a materialised dataset.  It records
the SHA-256 of every image and label file, the split each file belongs to, the
class distribution and the origin of every generated copy (original,
horizontal flip or brightness).  The manifest is deterministic: it contains no
wall-clock timestamp, uses relative paths and hashes its own content, so two
runs of the same pipeline produce the same file.

The builder also verifies the geometric contract of the augmentation:

* ``_flip`` labels must equal the horizontally mirrored source labels;
* ``_bright`` labels must be identical to the source labels;
* ``_rotated`` / ``_rotate`` copies are rejected outright.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.config import CFG, PROJECT_ROOT
from src.data.dataset import flip_entries
from src.data.validation import (
    IMAGE_SUFFIXES,
    SPLIT_NAMES,
    assert_dataset_valid,
    parse_label_file_strict,
    validate_dataset,
)
from src.params import canonical_json, get_param, params_fingerprint

SCHEMA_VERSION = 1
MANIFEST_FILENAME = "dataset_manifest.json"
ORIGIN_ORIGINAL = "original"
ORIGIN_FLIP = "horizontal_flip"
ORIGIN_BRIGHTNESS = "brightness"
ENTRY_TOLERANCE = 1e-6

Entry = Tuple[int, float, float, float, float]


# --------------------------------------------------------------------------- #
# Hashing helpers
# --------------------------------------------------------------------------- #


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 of a file without loading it entirely in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


# --------------------------------------------------------------------------- #
# DVC pointer
# --------------------------------------------------------------------------- #


def read_dvc_pointer(pointer: str | Path) -> Optional[Dict[str, object]]:
    """Read the single output of a ``.dvc`` pointer file, if it exists."""
    path = Path(pointer)
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    fields: Dict[str, object] = {}
    for key in ("md5", "size", "nfiles", "path"):
        match = re.search(rf"^\s*{key}:\s*(.+?)\s*$", text, flags=re.MULTILINE)
        if match:
            value = match.group(1).strip().strip("\"'")
            fields[key] = int(value) if key in ("size", "nfiles") else value
    if "md5" not in fields:
        return None
    return {
        "dvc_pointer": _relative(path.resolve(), PROJECT_ROOT)
        if path.is_absolute()
        else path.as_posix(),
        **fields,
    }


# --------------------------------------------------------------------------- #
# Label comparison
# --------------------------------------------------------------------------- #


def entries_equal(
    left: Sequence[Entry],
    right: Sequence[Entry],
    eps: float = ENTRY_TOLERANCE,
) -> bool:
    """Compare two YOLO label lists with a tolerance for 6-decimal rounding."""
    if len(left) != len(right):
        return False
    for a, b in zip(left, right):
        if a[0] != b[0]:
            return False
        if any(abs(float(x) - float(y)) > eps for x, y in zip(a[1:], b[1:])):
            return False
    return True


def classify_origin(stem: str, stems: set) -> Tuple[str, Optional[str]]:
    """Return ``(origin, source_stem)`` for a materialised file stem."""
    if stem.endswith("_rotated") or stem.endswith("_rotate"):
        raise ValueError(
            f"rotated augmentation copy '{stem}' is forbidden: its labels were "
            "never transformed and the boxes no longer match the pixels"
        )
    if stem.endswith("_flip") and stem[:-5] in stems:
        return ORIGIN_FLIP, stem[:-5]
    if stem.endswith("_bright") and stem[:-7] in stems:
        return ORIGIN_BRIGHTNESS, stem[:-7]
    return ORIGIN_ORIGINAL, None


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #


def _dataset_spec(params: Optional[Dict[str, Any]], dataset_version: str) -> Dict[str, Any]:
    params = params or {}
    spec = {
        "dataset_version": dataset_version,
        "seed": get_param(params, "data.seed"),
        "ratios": get_param(params, "data.ratios"),
        "augmentation": get_param(params, "data.augmentation"),
    }
    # Keep the specification stable whether or not a params file is present.
    return spec


def build_manifest(
    dataset_dir: str | Path,
    dataset_version: str,
    params: Optional[Dict[str, Any]] = None,
    source_pointer: Optional[str | Path] = "data/raw/css-data.dvc",
    splits: Sequence[str] = SPLIT_NAMES,
) -> Dict[str, Any]:
    """Validate ``dataset_dir`` and return its manifest as a dictionary."""
    root = Path(dataset_dir)
    validation = validate_dataset(root, splits=splits)
    assert_dataset_valid(validation)

    images: List[Dict[str, Any]] = []
    labels: List[Dict[str, Any]] = []
    augmentation_counts = {ORIGIN_FLIP: 0, ORIGIN_BRIGHTNESS: 0, "rotated": 0}

    for split in splits:
        images_dir = root / split / "images"
        labels_dir = root / split / "labels"

        label_entries: Dict[str, List[Entry]] = {}
        for label_path in sorted(labels_dir.iterdir()):
            if not label_path.is_file() or label_path.suffix.lower() != ".txt":
                continue
            entries, errors = parse_label_file_strict(label_path)
            if errors:
                raise ValueError(
                    f"invalid label file '{label_path}': {'; '.join(errors)}"
                )
            label_entries[label_path.stem] = entries

        stems = set(label_entries)
        for image_path in sorted(images_dir.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            stem = image_path.stem
            origin, source_stem = classify_origin(stem, stems)

            if origin == ORIGIN_FLIP:
                expected = flip_entries(label_entries[source_stem])
                if not entries_equal(label_entries[stem], expected):
                    raise ValueError(
                        f"flip copy '{image_path.name}' does not have mirrored labels"
                    )
                augmentation_counts[ORIGIN_FLIP] += 1
            elif origin == ORIGIN_BRIGHTNESS:
                if not entries_equal(label_entries[stem], label_entries[source_stem]):
                    raise ValueError(
                        f"brightness copy '{image_path.name}' changed the label geometry"
                    )
                augmentation_counts[ORIGIN_BRIGHTNESS] += 1

            source_image: Optional[str] = None
            if source_stem is not None:
                source_image = f"{split}/images/{source_stem}{image_path.suffix}"

            images.append(
                {
                    "split": split,
                    "file": _relative(image_path, root),
                    "sha256": sha256_file(image_path),
                    "bytes": image_path.stat().st_size,
                    "origin": origin,
                    "source_image": source_image,
                }
            )

        for label_path in sorted(labels_dir.iterdir()):
            if not label_path.is_file() or label_path.suffix.lower() != ".txt":
                continue
            entries = label_entries[label_path.stem]
            labels.append(
                {
                    "split": split,
                    "file": _relative(label_path, root),
                    "sha256": sha256_file(label_path),
                    "bytes": label_path.stat().st_size,
                    "instances": len(entries),
                    "class_ids": sorted({int(entry[0]) for entry in entries}),
                }
            )

    images.sort(key=lambda item: (item["split"], item["file"]))
    labels.sort(key=lambda item: (item["split"], item["file"]))

    splits_report = validation["splits"]
    augmentation = {
        "horizontal_flip": augmentation_counts[ORIGIN_FLIP],
        "brightness": augmentation_counts[ORIGIN_BRIGHTNESS],
        "rotated": 0,
    }
    content = {
        "images": images,
        "labels": labels,
        "splits": splits_report,
        "augmentation": augmentation,
    }
    content_sha256 = hashlib.sha256(canonical_json(content).encode("utf-8")).hexdigest()

    spec = _dataset_spec(params, dataset_version)
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_version": dataset_version,
        "dataset_spec_sha256": params_fingerprint(spec),
        "params_sha256": params_fingerprint(params) if params else None,
        "source": read_dvc_pointer(source_pointer) if source_pointer else None,
        "class_names": CFG.class_names(),
        "splits": splits_report,
        "augmentation": augmentation,
        "images": images,
        "labels": labels,
        "content_sha256": content_sha256,
        "integrity": {
            "ok": validation["ok"],
            "errors": validation["errors"],
            "warnings": validation["warnings"],
            "total_images": validation["total_images"],
            "total_labels": validation["total_labels"],
            "total_instances": validation["total_instances"],
        },
    }


def write_manifest(dataset_dir: str | Path, manifest: Dict[str, Any]) -> Path:
    """Write ``dataset_manifest.json`` inside the dataset directory."""
    path = Path(dataset_dir) / MANIFEST_FILENAME
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


__all__ = [
    "SCHEMA_VERSION",
    "MANIFEST_FILENAME",
    "ORIGIN_ORIGINAL",
    "ORIGIN_FLIP",
    "ORIGIN_BRIGHTNESS",
    "sha256_file",
    "read_dvc_pointer",
    "entries_equal",
    "classify_origin",
    "build_manifest",
    "write_manifest",
]
