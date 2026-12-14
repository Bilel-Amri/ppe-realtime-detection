
from __future__ import annotations

import mimetypes
import sys
import time
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = (
    ROOT
    / "data"
    / "processed"
    / "css-ppe-v2"
    / "valid"
    / "images"
)

API_URL = "http://127.0.0.1:8000"
REQUEST_COUNT = 30


def main() -> int:
    images = sorted(
        path
        for path in IMAGE_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".bmp", ".webp"
        }
    )

    if len(images) < REQUEST_COUNT:
        print(f"ERROR: Only {len(images)} images available.")
        return 1

    selected = images[:REQUEST_COUNT]

    session = requests.Session()

    try:
        health = session.get(
            f"{API_URL}/health",
            timeout=10,
        )
        health.raise_for_status()

        metadata = health.json()

        if (
            metadata.get("model_loaded") is not True
            or metadata.get("backend") != "onnx"
            or metadata.get("model_version") != "1.0.0"
        ):
            raise RuntimeError(
                f"Unexpected production model: {metadata}"
            )

        print("Production API verified: V1 ONNX")
        print("Traffic type: controlled validation-image replay")
        print(f"Unique images to submit: {REQUEST_COUNT}\n")

        successful = 0

        for index, image_path in enumerate(selected, start=1):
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
                    timeout=120,
                )

            response.raise_for_status()
            result = response.json()

            successful += 1

            print(
                f"[{index}/{REQUEST_COUNT}] "
                f"{image_path.name}: "
                f"{result['count']} detections, "
                f"{result['inference_time_ms']:.2f} ms"
            )

            time.sleep(0.2)

        print("\nControlled replay completed.")
        print(f"Successful predictions: {successful}")
        print("No model training or promotion was performed.")

        return 0

    except (requests.RequestException, RuntimeError, KeyError) as exc:
        print(f"\nERROR: {exc}")
        return 1

    finally:
        session.close()


if __name__ == "__main__":
    sys.exit(main())
