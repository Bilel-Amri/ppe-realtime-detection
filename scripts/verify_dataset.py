"""Validate a materialised PPE dataset and (optionally) rebuild its manifest.

Usage::

    python scripts/verify_dataset.py data/processed/css-ppe-v2 --params params.yaml

Exit codes:
    0  the dataset is valid;
    1  validation failed (the errors are printed).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.manifest import MANIFEST_FILENAME, build_manifest, write_manifest  # noqa: E402
from src.data.validation import assert_dataset_valid, validate_dataset  # noqa: E402
from src.params import get_param, load_params  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a PPE dataset")
    parser.add_argument("dataset", help="Path to the materialised dataset directory")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="Rebuild and write dataset_manifest.json",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full validation report as JSON",
    )
    args = parser.parse_args()

    dataset = Path(args.dataset).expanduser()
    report = validate_dataset(dataset)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    try:
        assert_dataset_valid(report)
    except Exception as exc:
        print(f"❌ {exc}")
        return 1

    print(
        f"✅ Dataset valid: {report['total_images']} images, "
        f"{report['total_labels']} labels, {report['total_instances']} instances"
    )
    for split, info in report["splits"].items():
        print(f"   {split:>6}: {info['images']:>5} images, {info['instances']:>7} instances")
    if report["warnings"]:
        print(f"   ⚠️  {len(report['warnings'])} warning(s):")
        for warning in report["warnings"][:5]:
            print(f"      - {warning}")

    manifest_path = dataset / MANIFEST_FILENAME
    if args.write_manifest or manifest_path.exists():
        params = load_params(args.params)
        version = str(
            get_param(params, "data.dataset_version", dataset.name)
        )
        manifest = build_manifest(
            dataset,
            dataset_version=version,
            params=params,
            source_pointer=REPO_ROOT / "data" / "raw" / "css-data.dvc",
        )
        if args.write_manifest:
            write_manifest(dataset, manifest)
            print(f"✅ Manifest written to {manifest_path}")
        print(f"   dataset_version: {manifest['dataset_version']}")
        print(f"   content_sha256:  {manifest['content_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
