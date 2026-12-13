
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from mlflow.models.signature import ModelSignature
from mlflow.tracking import MlflowClient
from mlflow.types import ColSpec, DataType, Schema


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts" / "experiments" / "ppe-yolo11-v2"
TRAIN_DIR = ARTIFACTS / "ultralytics_runs" / "detect" / "train"
WEIGHTS = ARTIFACTS / "runs" / "detect" / "train" / "weights"

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "ppe-detection"
REGISTERED_MODEL_NAME = "PPE-YOLO11"
CANDIDATE_TAG = "ppe-yolo11-v2"


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def flatten_params(value, prefix=""):
    result = {}

    if isinstance(value, dict):
        for key, item in value.items():
            child = f"{prefix}.{key}" if prefix else key
            result.update(flatten_params(item, child))

    elif isinstance(value, (list, tuple)):
        result[prefix] = json.dumps(value)

    else:
        result[prefix] = str(value)

    return result


def log_numeric_metrics(metrics: dict, prefix=""):
    for key, value in metrics.items():
        if isinstance(value, dict):
            child = f"{prefix}{key}_"
            log_numeric_metrics(value, child)

        elif isinstance(value, (int, float)) and math.isfinite(float(value)):
            mlflow.log_metric(f"{prefix}{key}", float(value))


def log_training_run(params: dict, csv_path: Path):
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8-sig")))

    if len(rows) != 30:
        raise ValueError(f"Expected 30 training epochs, found {len(rows)}")

    with mlflow.start_run(run_name="ppe-yolo11-v2-training"):
        mlflow.set_tags({
            "candidate": CANDIDATE_TAG,
            "run_type": "training",
            "dataset_version": "css-ppe-v2",
            "training_environment": "Google Colab Tesla T4",
            "training_epochs": "30",
        })

        mlflow.log_params(flatten_params(params))

        metric_columns = {
            "train/box_loss": "train_box_loss",
            "train/cls_loss": "train_cls_loss",
            "train/dfl_loss": "train_dfl_loss",
            "metrics/precision(B)": "val_precision",
            "metrics/recall(B)": "val_recall",
            "metrics/mAP50(B)": "val_mAP50",
            "metrics/mAP50-95(B)": "val_mAP50_95",
        }

        for row in rows:
            step = int(float(row["epoch"]))

            for source, destination in metric_columns.items():
                value = float(row[source])
                mlflow.log_metric(destination, value, step=step)

        mlflow.log_artifacts(str(TRAIN_DIR), artifact_path="training_outputs")
        mlflow.log_artifact(str(csv_path), artifact_path="training_history")

        print("Training run logged:", mlflow.active_run().info.run_id)


class PPEYOLOPythonModel(mlflow.pyfunc.PythonModel):
    """MLflow interface for the PPE YOLO detector.

    Input: pandas DataFrame containing an image_path column.
    Output: image_path and detections_json columns.
    """

    def load_context(self, context):
        from ultralytics import YOLO

        self.model = YOLO(context.artifacts["checkpoint"])

    def predict(self, context, model_input, params=None):
        import json
        import pandas as pd

        if not isinstance(model_input, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if "image_path" not in model_input.columns:
            raise ValueError("Input must contain an image_path column.")

        outputs = []

        for image_path in model_input["image_path"].astype(str):
            results = self.model.predict(
                source=image_path,
                imgsz=640,
                verbose=False,
            )

            detections = []

            if results:
                result = results[0]
                boxes = result.boxes

                if boxes is not None:
                    coordinates = boxes.xyxy.cpu().tolist()
                    confidences = boxes.conf.cpu().tolist()
                    classes = boxes.cls.cpu().tolist()

                    for box, confidence, class_id in zip(
                        coordinates, confidences, classes
                    ):
                        class_id = int(class_id)

                        detections.append({
                            "class_id": class_id,
                            "class_name": result.names[class_id],
                            "confidence": float(confidence),
                            "bbox_xyxy": [float(x) for x in box],
                        })

            outputs.append({
                "image_path": image_path,
                "detections_json": json.dumps(detections),
            })

        return pd.DataFrame(outputs)


def log_validation_run(params, metrics, benchmark):
    checkpoint = WEIGHTS / "best.pt"
    fp32 = WEIGHTS / "best_fp32.onnx"
    fp16 = WEIGHTS / "best_fp16.onnx"

    for path in [checkpoint, fp32, fp16]:
        if not path.is_file():
            raise FileNotFoundError(path)

    with mlflow.start_run(run_name="ppe-yolo11-v2-validation"):
        mlflow.set_tags({
            "candidate": CANDIDATE_TAG,
            "run_type": "validation",
            "dataset_version": "css-ppe-v2",
            "evaluation_split": "val",
            "actual_onnx_opset": "18",
            "onnx_provider": benchmark.get("onnx_provider", "unknown"),
        })

        mlflow.log_params(flatten_params(params))

        log_numeric_metrics({
            key: value
            for key, value in metrics.items()
            if key not in ["per_class_ap50_95", "benchmark"]
        })

        for class_name, value in metrics["per_class_ap50_95"].items():
            if value is not None:
                mlflow.log_metric(
                    f"ap50_95_{class_name.replace(' ', '_')}",
                    float(value),
                )

        log_numeric_metrics(benchmark)

        mlflow.log_artifact(
            str(ARTIFACTS / "metrics.json"),
            artifact_path="evaluation",
        )
        mlflow.log_artifact(
            str(ARTIFACTS / "benchmark.json"),
            artifact_path="evaluation",
        )

        for path in [checkpoint, WEIGHTS / "best.onnx", fp32, fp16]:
            mlflow.log_artifact(str(path), artifact_path="model_exports")

        signature = ModelSignature(
            inputs=Schema([
                ColSpec(DataType.string, "image_path")
            ]),
            outputs=Schema([
                ColSpec(DataType.string, "image_path"),
                ColSpec(DataType.string, "detections_json"),
            ]),
        )

        model_info = mlflow.pyfunc.log_model(
            artifact_path="ppe_yolo11_pyfunc",
            python_model=PPEYOLOPythonModel(),
            artifacts={"checkpoint": str(checkpoint)},
            pip_requirements=[
                "ultralytics==8.3.30",
                "pandas>=2.0",
            ],
            signature=signature,
        )

        model_uri = model_info.model_uri

        print("PyFunc model logged:", model_uri)

        registered = mlflow.register_model(
            model_uri=model_uri,
            name=REGISTERED_MODEL_NAME,
            await_registration_for=300,
        )

        client = MlflowClient()

        client.update_model_version(
            name=REGISTERED_MODEL_NAME,
            version=registered.version,
            description=(
                "PPE YOLO11n v2 candidate. "
                "Trained for 30 epochs on css-ppe-v2. "
                "Final test metrics are recorded in a separate MLflow run."
            ),
        )

        client.set_model_version_tag(
            name=REGISTERED_MODEL_NAME,
            version=registered.version,
            key="candidate",
            value="v2",
        )

        client.set_model_version_tag(
            name=REGISTERED_MODEL_NAME,
            version=registered.version,
            key="dataset_version",
            value="css-ppe-v2",
        )

        # Deliberately do not promote V2 to Staging.
        # V1 version 1 currently occupies that stage.

        print("Registered model version:", registered.version)
        print("Registration status:", registered.status)
        print("V1 stage was not changed.")


def log_test_run(test_metrics):
    with mlflow.start_run(run_name="ppe-yolo11-v2-test"):
        mlflow.set_tags({
            "candidate": CANDIDATE_TAG,
            "run_type": "test",
            "dataset_version": "css-ppe-v2",
            "evaluation_split": "test",
            "model_selection_completed": "true",
        })

        log_numeric_metrics({
            key: value
            for key, value in test_metrics.items()
            if key != "per_class_ap50_95"
        })

        for class_name, value in test_metrics["per_class_ap50_95"].items():
            if value is not None:
                mlflow.log_metric(
                    f"ap50_95_{class_name.replace(' ', '_')}",
                    float(value),
                )

        mlflow.log_artifact(
            str(ARTIFACTS / "metrics-test.json"),
            artifact_path="test_evaluation",
        )

        print("Test run logged:", mlflow.active_run().info.run_id)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Perform MLflow logging and model registration.",
    )
    args = parser.parse_args()

    required = [
        ROOT / "params.yaml",
        TRAIN_DIR / "results.csv",
        WEIGHTS / "best.pt",
        WEIGHTS / "best.onnx",
        WEIGHTS / "best_fp32.onnx",
        WEIGHTS / "best_fp16.onnx",
        ARTIFACTS / "metrics.json",
        ARTIFACTS / "metrics-test.json",
        ARTIFACTS / "benchmark.json",
    ]

    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing files:\n" + "\n".join(missing))

    with (ROOT / "params.yaml").open(encoding="utf-8") as file:
        params = yaml.safe_load(file)

    validation_metrics = read_json(ARTIFACTS / "metrics.json")
    test_metrics = read_json(ARTIFACTS / "metrics-test.json")
    benchmark = read_json(ARTIFACTS / "benchmark.json")

    if validation_metrics["evaluated_split"] != "val":
        raise ValueError("metrics.json must contain validation metrics.")

    if test_metrics["evaluated_split"] != "test":
        raise ValueError("metrics-test.json must contain test metrics.")

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

    existing_versions = client.search_model_versions(
        f"name='{REGISTERED_MODEL_NAME}'"
    )

    existing_runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.candidate = '{CANDIDATE_TAG}'",
    )

    print("MLflow tracking URI:", TRACKING_URI)
    print("Experiment:", experiment.name, experiment.experiment_id)
    print("Existing registered versions:")
    for version in existing_versions:
        print(
            "  Version", version.version,
            "stage:", version.current_stage,
            "run:", version.run_id,
        )

    print("\nExisting V2 candidate runs:", len(existing_runs))
    print("Training epochs:", 30)
    print("Validation mAP50:", validation_metrics["mAP50"])
    print("Test mAP50:", test_metrics["mAP50"])
    print("Artifacts:", len(required), "required files verified")

    if not args.execute:
        print("\nDRY RUN ONLY. No MLflow runs or models were created.")
        print("Run with --execute when ready.")
        return

    if existing_runs:
        raise RuntimeError(
            "V2 candidate runs already exist. "
            "Inspect MLflow before creating duplicates."
        )

    log_training_run(
        params,
        TRAIN_DIR / "results.csv",
    )

    log_validation_run(
        params,
        validation_metrics,
        benchmark,
    )

    log_test_run(test_metrics)

    print("\nAll three V2 MLflow runs completed.")


if __name__ == "__main__":
    main()
