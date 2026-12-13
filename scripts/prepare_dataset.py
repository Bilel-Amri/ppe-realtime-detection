"""Prepare the Construction Site Safety dataset (deterministic, versioned).

The raw dataset (downloaded from Kaggle / Roboflow) is already split into
``train/valid/test`` but **badly stratified**: the rare classes are almost
absent from the validation and test splits.  This script rebuilds a clean,
class-proportional split and writes it in the layout expected by Ultralytics.

Phase 1 additions
-----------------
* every knob is read from ``params.yaml`` (seed, ratios, augmentation);
* the output directory is a *new* versioned directory by default, so the
  deployed ``data/processed/css-ppe`` dataset is never overwritten;
* a ``dataset_manifest.json`` records file hashes, split assignment, class
  distribution, augmentation origin and the dataset version;
* the materialised dataset is validated (1:1 image/label, no leakage, valid
  YOLO coordinates, no rotated copies) before the manifest is written.

Usage::

    python scripts/prepare_dataset.py \
        --source data/raw/css-data \
        --out data/processed/css-ppe-v2 \
        --params params.yaml
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import CFG, DATASET_DIR, ensure_dirs  # noqa: E402
from src.data.dataset import (  # noqa: E402
    augment_train_split,
    collect_records,
    materialise_split,
    split_report,
    stratified_split,
    write_dataset_yaml,
)
from src.data.manifest import build_manifest, write_manifest  # noqa: E402
from src.data.validation import (  # noqa: E402
    assert_dataset_valid,
    validate_dataset,
    validate_raw_dataset,
)  # noqa: E402
from src.params import get_param, load_params  # noqa: E402


def _resolve(path_value: str) -> Path:
    path = Path(path_value).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path)


def _ratios_from_params(params: Dict[str, object]) -> Optional[Dict[str, float]]:
    ratios = get_param(params, "data.ratios")
    if isinstance(ratios, dict):
        names = ("train", "valid", "test")
        if all(name in ratios for name in names):
            return {name: float(ratios[name]) for name in names}
    flat = {
        name: get_param(params, f"data.{name}_ratio")
        for name in ("train", "valid", "test")
    }
    if all(value is not None for value in flat.values()):
        return {name: float(value) for name, value in flat.items()}  # type: ignore[arg-type]
    return None


def _validate_ratios(ratios: Dict[str, float]) -> None:
    if any(value <= 0 for value in ratios.values()):
        raise ValueError(f"split ratios must be positive: {ratios}")
    total = sum(ratios.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"split ratios must sum to 1.0, got {total}: {ratios}")


def _prepare_destination(destination: Path, overwrite: bool, overwrite_deployed: bool) -> bool:
    """Return False (after printing) when writing would be unsafe."""
    resolved = destination.resolve()
    deployed = DATASET_DIR.resolve()
    if resolved == deployed and not overwrite_deployed:
        print(
            "❌ Refusing to overwrite the deployed dataset "
            f"'{destination}'. Use a new --out (for example "
            "data/processed/css-ppe-v2) or pass --overwrite-deployed."
        )
        return False
    if destination.exists() and (not destination.is_dir()):
        print(f"❌ Destination '{destination}' is not a directory.")
        return False
    if destination.exists() and any(destination.iterdir()):
        if not overwrite:
            print(
                f"❌ Destination '{destination}' is not empty. Use --overwrite "
                "to regenerate it (it will be cleared first)."
            )
            return False
        shutil.rmtree(destination)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare the PPE dataset")
    parser.add_argument(
        "--source",
        default="data/raw/css-data",
        help="Root of the raw dataset (containing train/valid/test)",
    )
    parser.add_argument(
        "--out",
        default="data/processed/css-ppe-v2",
        help="Destination of the versioned dataset",
    )
    parser.add_argument(
        "--params",
        default="params.yaml",
        help="YAML file with the pipeline parameters (default: params.yaml)",
    )
    parser.add_argument(
        "--ratios",
        default=None,
        help="Comma separated train,valid,test ratios (overrides params.yaml)",
    )
    parser.add_argument(
        "--no-augmentation",
        action="store_true",
        help="Skip the rebalancing copies of the rare classes",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--version",
        default=None,
        help="Dataset version recorded in the manifest (overrides params.yaml)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Clear a non-empty destination before writing",
    )
    parser.add_argument(
        "--overwrite-deployed",
        action="store_true",
        help="Allow writing into the deployed dataset directory (dangerous)",
    )
    args = parser.parse_args()

    params = load_params(args.params)
    source = _resolve(args.source)
    destination = _resolve(args.out)

    if not source.exists():
        print(f"❌ Raw dataset not found at '{source}'.")
        print("   Download it first:  python scripts/download_dataset.py")
        return 1

    print("Validating raw source annotations...")
    raw_report = validate_raw_dataset(source)
    try:
        assert_dataset_valid(raw_report)
    except ValueError as exc:
        print(f"Raw dataset validation failed: {exc}")
        return 1

    print(
        "Raw dataset valid: {} images, {} labels, {} instances".format(
            raw_report["total_images"],
            raw_report["total_labels"],
            raw_report["total_instances"],
        )
    )

    if not _prepare_destination(destination, args.overwrite, args.overwrite_deployed):
        return 2

    ensure_dirs()

    ratios = None
    if args.ratios:
        parts = [float(value) for value in args.ratios.split(",")]
        if len(parts) != 3:
            print("❌ --ratios expects three values: train,valid,test")
            return 1
        ratios = dict(zip(("train", "valid", "test"), parts))
    else:
        ratios = _ratios_from_params(params)
    ratios = dict(ratios or CFG.TARGET_RATIOS)
    try:
        _validate_ratios(ratios)
    except ValueError as exc:
        print(f"❌ {exc}")
        return 1

    seed = (
        args.seed
        if args.seed is not None
        else int(get_param(params, "data.seed", CFG.SEED))
    )
    dataset_version = str(
        args.version
        or get_param(params, "data.dataset_version", destination.name)
    )

    augmentation = get_param(params, "data.augmentation", {}) or {}
    augmentation_enabled = bool(augmentation.get("enabled", True))
    if args.no_augmentation:
        augmentation_enabled = False

    print(f"▶️  Scanning {source} ...")
    records = collect_records(source)
    if not records:
        print(f"❌ No image found under '{source}'.")
        print("   Expected <source>/train/images/*.jpg and <source>/train/labels/*.txt")
        return 1
    print(f"   {len(records)} source images found.")

    print(f"▶️  Stratifying with ratios {ratios} (seed={seed}) ...")
    splits = stratified_split(records, ratios=ratios, seed=seed)
    for name, items in splits.items():
        print(f"   {name:>6}: {len(items):>5} source images")

    print(f"▶️  Writing the dataset to {destination} ...")
    for name, items in splits.items():
        count = materialise_split(items, destination, name)
        print(f"   {name:>6}: {count} images copied")

    stats = {"candidates": 0, "flipped": 0, "brightened": 0}
    if augmentation_enabled:
        print("▶️  Rebalancing the rare classes (horizontal flip + brightness) ...")
        stats = augment_train_split(
            destination / "train",
            splits["train"],
            apply_flip=bool(augmentation.get("horizontal_flip", True)),
            apply_brightness=bool(augmentation.get("brightness", True)),
            brightness_factor=float(augmentation.get("brightness_factor", 1.25)),
            target_classes=tuple(
                augmentation.get("target_classes") or CFG.AUGMENT_TARGET_CLASSES
            ),
            excluded_classes=tuple(
                augmentation.get("excluded_classes") or CFG.AUGMENT_EXCLUDED_CLASSES
            ),
            max_excluded=int(
                augmentation.get(
                    "max_excluded_instances", CFG.AUGMENT_MAX_EXCLUDED
                )
            ),
        )
        print(
            f"   candidates={stats['candidates']} "
            f"flipped={stats['flipped']} brightened={stats['brightened']}"
        )

    yaml_path = write_dataset_yaml(destination / "dataset.yaml", destination)
    print(f"✅ Dataset description written to {yaml_path}")

    report = split_report(splits, destination / "split_report.json")
    print(f"✅ Source split report written to {destination / 'split_report.json'}")
    print(json.dumps(report, indent=2)[:800])

    print("▶️  Validating the materialised dataset ...")
    validation = validate_dataset(destination)
    try:
        assert_dataset_valid(validation)
    except Exception as exc:
        print(f"❌ {exc}")
        return 1

    manifest = build_manifest(
        destination,
        dataset_version=dataset_version,
        params=params,
        source_pointer=REPO_ROOT / "data" / "raw" / "css-data.dvc",
    )
    manifest_path = write_manifest(destination, manifest)
    print(f"✅ Manifest written to {manifest_path}")

    print("\n📦 Final dataset:")
    for name, info in manifest["splits"].items():
        print(
            f"   {name:>6}: {info['images']:>5} images, "
            f"{info['instances']:>7} instances"
        )
    print(
        "   augmentation: "
        f"flip={manifest['augmentation']['horizontal_flip']} "
        f"brightness={manifest['augmentation']['brightness']} "
        f"rotated={manifest['augmentation']['rotated']}"
    )
    print(f"   dataset_version: {manifest['dataset_version']}")
    print(f"   content_sha256:  {manifest['content_sha256']}")
    if validation["warnings"]:
        print(f"   ⚠️  {len(validation['warnings'])} validation warning(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
