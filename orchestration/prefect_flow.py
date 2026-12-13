"""Prefect orchestration for the already-trained PPE v2 model.

Training is not run here: v2 training is performed on a Colab GPU.
The default flow prepares the DVC dataset and gates the existing Colab
validation/test artifacts. Evaluation can optionally be recomputed here.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from prefect import flow, task

ROOT = Path(__file__).resolve().parents[1]
V2_ROOT = Path("artifacts/experiments/ppe-yolo11-v2")
WEIGHTS = V2_ROOT / "runs/detect/train/weights"

REQUIRED_ARTIFACTS = [
    Path("data/processed/css-ppe-v2/dataset_manifest.json"),
    WEIGHTS / "best.pt",
    V2_ROOT / "metrics.json",
    V2_ROOT / "benchmark.json",
    V2_ROOT / "metrics-test.json",
    WEIGHTS / "best_fp32.onnx",
    WEIGHTS / "best_fp16.onnx",
]


def _project_scripts_dir() -> Path:
    """Return the scripts folder of the project's existing .venv."""
    folder = "Scripts" if os.name == "nt" else "bin"
    return ROOT / ".venv" / folder


def _dvc_executable() -> Path | str:
    """Find DVC in the project .venv, active environment, or PATH."""
    executable = "dvc.exe" if os.name == "nt" else "dvc"
    candidates = [
        _project_scripts_dir() / executable,
        Path(sys.executable).resolve().parent / executable,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    found = shutil.which("dvc")
    if found:
        return found
    message = (
        "DVC CLI not found. Activate .venv and install requirements-dev.txt."
    )
    raise FileNotFoundError(message)


@task(name="run-dvc-stage", log_prints=True, retries=1, retry_delay_seconds=5)
def run_dvc_stage(stage: str) -> None:
    """Run exactly one DVC stage; never recursively run the train stage."""
    allowed = {"prepare", "evaluate", "test"}
    if stage not in allowed:
        raise ValueError(
            f"Stage {stage!r} is not allowed. Allowed: {sorted(allowed)}"
        )

    env = os.environ.copy()
    # Run DVC stages with the project's existing environment, not Prefect's.
    path_dirs = [str(_project_scripts_dir())]
    path_dirs.append(str(Path(sys.executable).resolve().parent))
    env["PATH"] = os.pathsep.join(path_dirs) + os.pathsep + env.get("PATH", "")
    command = [str(_dvc_executable()), "repro", "--single-item", stage]
    print(f"Running: {' '.join(command)}")

    result = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if result.stdout:
        print(result.stdout[-12000:])
    if result.returncode != 0:
        message = (
            f"DVC stage {stage!r} failed with exit code "
            f"{result.returncode}"
        )
        raise RuntimeError(message)


@task(name="verify-v2-artifacts", log_prints=True)
def verify_v2_artifacts() -> None:
    missing = [
        str(path) for path in REQUIRED_ARTIFACTS
        if not (ROOT / path).is_file()
    ]
    if missing:
        message = "Missing required v2 artifacts:\n- " + "\n- ".join(missing)
        raise FileNotFoundError(message)
    print(f"Verified {len(REQUIRED_ARTIFACTS)} required v2 artifacts.")
    print(
        "The checkpoint and evaluation outputs come from the Colab GPU run."
    )


@task(name="v2-test-quality-gate", log_prints=True)
def run_quality_gate() -> None:
    metrics = ROOT / V2_ROOT / "metrics-test.json"
    checker = ROOT / "scripts/check_model_quality.py"
    result = subprocess.run(
        [sys.executable, str(checker), "--metrics", str(metrics)],
        cwd=ROOT,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Model quality gate failed with exit code {result.returncode}"
        )


@flow(name="PPE v2 MLOps pipeline", log_prints=True)
def ppe_v2_mlops_pipeline(
    run_prepare: bool = True,
    recompute_evaluation: bool = False,
) -> None:
    """Prepare data, verify Colab artifacts, and enforce test metrics.

    Set recompute_evaluation=True to run DVC evaluate and test stages on this
    machine. This does not train a model. The default is the fast verification
    path and reuses the existing Colab evaluation outputs.
    """
    if run_prepare:
        run_dvc_stage("prepare")

    if recompute_evaluation:
        # Evaluation only; the GPU training stage is never called.
        run_dvc_stage("evaluate")
        run_dvc_stage("test")

    verify_v2_artifacts()
    run_quality_gate()
    print(
        "PPE v2 pipeline completed. Training was not launched locally."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-prepare",
        action="store_true",
        help="Skip DVC preparation and verify existing artifacts only.",
    )
    parser.add_argument(
        "--recompute-evaluation",
        action="store_true",
        help="Run validation and test evaluation here (no training).",
    )
    args = parser.parse_args()
    ppe_v2_mlops_pipeline(
        run_prepare=not args.skip_prepare,
        recompute_evaluation=args.recompute_evaluation,
    )


if __name__ == "__main__":
    main()
