
from __future__ import annotations

import mimetypes
import sys
import time
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "data" / "processed" / "css-ppe-v2" / "test" / "images"
OUTPUT_PATH = ROOT / "monitoring" / "data" / "reference_predictions.jsonl"

API_URL = "http://127.0.0.1:8001"
EXPECTED_IMAGES = 140
TIMEOUT_SECONDS = 120

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def wait_for_api(session: requests.Session) -> dict:
    """Wait until the isolated V1 ONNX API is ready."""
    for attempt in range(30):
        try:
            response = session.get(
                f"{API_URL}/health",
                timeout=5,
            )
            response.raise_for_status()
            health = response.json()

            if (
                health.get("model_loaded") is True
                and health.get("backend") == "onnx"
            ):
                print(
                    "Reference API ready:",
                    health.get("model_version"),
                    health.get("backend"),
                )
                return health

        except requests.RequestException:
            pass

        time.sleep(2)

    raise RuntimeError("Reference API did not become ready.")


def main() -> int:
    if not IMAGE_DIR.is_dir():
        print(f"ERROR: Image directory not found: {IMAGE_DIR}")
        return 1

    if OUTPUT_PATH.exists():
        print(f"ERROR: Reference log already exists: {OUTPUT_PATH}")
        print("Do not overwrite or append duplicate reference predictions.")
        return 1

    images = sorted(
        path
        for path in IMAGE_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    print(f"Found {len(images)} test images.")

    if len(images) != EXPECTED_IMAGES:
        print(
            f"ERROR: Expected {EXPECTED_IMAGES} images, "
            f"found {len(images)}."
        )
        return 1

    session = requests.Session()
    session.headers.update({"Accept": "application/json"})

    try:
        health = wait_for_api(session)

        if health.get("model_version") != "1.0.0":
            raise RuntimeError(
                "Unexpected model version: "
                f"{health.get('model_version')}"
            )

        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

        total_detections = 0

        for index, image_path in enumerate(images, start=1):
            content_type = (
                mimetypes.guess_type(image_path.name)[0]
                or "application/octet-stream"
            )

            with image_path.open("rb") as image_file:
                response = session.post(
                    f"{API_URL}/predict",
                    files={
                        "file": (
                            image_path.name,
                            image_file,
                            content_type,
                        )
                    },
                    timeout=TIMEOUT_SECONDS,
                )

            response.raise_for_status()
            result = response.json()

            if "count" not in result or "inference_time_ms" not in result:
                raise RuntimeError(
                    f"Unexpected prediction response for {image_path.name}"
                )

            total_detections += int(result["count"])

            if index % 10 == 0 or index == len(images):
                print(
                    f"[{index}/{len(images)}] "
                    f"Detections so far: {total_detections}"
                )

        if not OUTPUT_PATH.is_file():
            raise RuntimeError(
                "The API returned predictions, but the reference "
                "JSONL file was not created. Check the Docker volume."
            )

        with OUTPUT_PATH.open("r", encoding="utf-8") as file:
            records = [line for line in file if line.strip()]

        if len(records) != EXPECTED_IMAGES:
            raise RuntimeError(
                f"Expected {EXPECTED_IMAGES} logged records, "
                f"found {len(records)}."
            )

        print("\nReference generation successful.")
        print(f"Images processed: {len(images)}")
        print(f"Reference records: {len(records)}")
        print(f"Total detections: {total_detections}")
        print(f"Output: {OUTPUT_PATH}")

        return 0

    except (requests.RequestException, RuntimeError, OSError, ValueError) as exc:
        print(f"\nERROR: {exc}")
        return 1

    finally:
        session.close()


if __name__ == "__main__":
    sys.exit(main())
