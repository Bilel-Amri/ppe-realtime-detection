
"""Prefect orchestration for the PPE MLOps pipeline.

Training is performed on a Colab GPU and is deliberately excluded
from local orchestration.

The flow supports:
- DVC dataset preparation.
- Optional validation and test evaluation.
- Model artifact verification.
- Test-set model quality gates.
- Evidently production data-drift monitoring.
- Automatic retries and timeout handling.
- UTF-8 subprocess execution.

The Evidently task uses its own isolated Python environment.
Production monitoring observes the deployed V1 model.
V2 remains a separate candidate and is not promoted automatically.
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

ALLOWED_DVC_STAGES = {"prepare", "evaluate", "test"}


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

    raise FileNotFoundError(
        "DVC CLI not found. Install requirements-dev.txt "
        "in the project environment."
    )


def _evidently_python_executable() -> Path:
    """Find the dedicated Evidently Python interpreter.

    EVIDENTLY_PYTHON can override the default path.
    """
    configured = os.environ.get("EVIDENTLY_PYTHON", "").strip()

    if configured:
        configured = configured.strip('"')
        candidates = [Path(configured).expanduser()]
    elif os.name == "nt":
        candidates = [
            Path.home()
            / ".venvs"
            / "ppe-evidently"
            / "Scripts"
            / "python.exe"
        ]
    else:
        candidates = [
            Path.home()
            / ".venvs"
            / "ppe-evidently"
            / "bin"
            / "python"
        ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "Dedicated Evidently Python interpreter not found. "
        "Expected: "
        + ", ".join(str(path) for path in candidates)
        + ". Install Evidently in the ppe-evidently environment."
    )


def _subprocess_environment() -> dict[str, str]:
    """Prepare a UTF-8 environment using the project's dependencies."""
    env = os.environ.copy()

    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    path_dirs = [
        str(_project_scripts_dir()),
        str(Path(sys.executable).resolve().parent),
    ]

    env["PATH"] = (
        os.pathsep.join(path_dirs)
        + os.pathsep
        + env.get("PATH", "")
    )

    return env


def _decode_output(output: str | bytes | None) -> str:
    """Safely decode subprocess output."""
    if output is None:
        return ""

    if isinstance(output, bytes):
        return output.decode("utf-8", errors="replace")

    return output


def _print_subprocess_output(output: str | bytes | None) -> None:
    """Print the last 12,000 characters of subprocess output."""
    decoded = _decode_output(output)

    if decoded:
        print(decoded[-12000:])


@task(
    name="run-dvc-stage",
    log_prints=True,
    retries=2,
    retry_delay_seconds=[10, 30],
    timeout_seconds=3700,
)
def run_dvc_stage(stage: str) -> None:
    """Run exactly one allowed DVC stage.

    Training is deliberately excluded.
    """
    if stage not in ALLOWED_DVC_STAGES:
        raise ValueError(
            f"Stage {stage!r} is not allowed. "
            f"Allowed stages: {sorted(ALLOWED_DVC_STAGES)}"
        )

    env = _subprocess_environment()

    command = [
        str(_dvc_executable()),
        "repro",
        "--single-item",
        stage,
    ]

    print(f"Running: {' '.join(command)}")

    try:
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            timeout=3600,
            check=False,
        )

    except subprocess.TimeoutExpired as exc:
        _print_subprocess_output(exc.stdout or exc.output)

        raise TimeoutError(
            f"DVC stage {stage!r} exceeded its 3600-second limit."
        ) from exc

    _print_subprocess_output(result.stdout)

    if result.returncode != 0:
        raise RuntimeError(
            f"DVC stage {stage!r} failed with exit code "
            f"{result.returncode}."
        )

    print(f"DVC stage {stage!r} completed successfully.")


@task(
    name="verify-v2-artifacts",
    log_prints=True,
    timeout_seconds=60,
)
def verify_v2_artifacts() -> None:
    """Verify that all expected v2 model artifacts exist."""
    missing = [
        str(path)
        for path in REQUIRED_ARTIFACTS
        if not (ROOT / path).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing required v2 artifacts:\n- "
            + "\n- ".join(missing)
        )

    print(
        f"Verified {len(REQUIRED_ARTIFACTS)} required v2 artifacts."
    )

    print(
        "Checkpoint and evaluation artifacts originate "
        "from the Colab GPU training run."
    )


@task(
    name="v2-test-quality-gate",
    log_prints=True,
    timeout_seconds=150,
)
def run_quality_gate() -> None:
    """Execute the model test-set quality gate."""
    metrics = ROOT / V2_ROOT / "metrics-test.json"
    checker = ROOT / "scripts" / "check_model_quality.py"

    if not metrics.is_file():
        raise FileNotFoundError(
            f"Test metrics file not found: {metrics}"
        )

    if not checker.is_file():
        raise FileNotFoundError(
            f"Quality gate script not found: {checker}"
        )

    command = [
        sys.executable,
        str(checker),
        "--metrics",
        str(metrics),
    ]

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    print("Running model quality gate...")

    try:
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
        )

    except subprocess.TimeoutExpired as exc:
        _print_subprocess_output(exc.stdout or exc.output)

        raise TimeoutError(
            "Model quality gate exceeded its 120-second limit."
        ) from exc

    _print_subprocess_output(result.stdout)

    if result.returncode != 0:
        raise RuntimeError(
            "Model quality gate failed with exit code "
            f"{result.returncode}."
        )

    print("Model quality gate passed.")


@task(
    name="evidently-production-data-drift",
    log_prints=True,
    retries=1,
    retry_delay_seconds=30,
    timeout_seconds=600,
)
def run_data_drift_report() -> None:
    """Generate the Evidently report from reference and live predictions.

    The report script handles the minimum production sample threshold.
    Waiting for enough observations is a successful monitoring state,
    not a pipeline failure.
    """
    script = ROOT / "scripts" / "generate_data_drift_report.py"

    reference = (
        ROOT
        / "monitoring"
        / "data"
        / "reference_predictions.jsonl"
    )

    html_report = (
        ROOT
        / "monitoring"
        / "reports"
        / "data_drift.html"
    )

    json_report = (
        ROOT
        / "monitoring"
        / "reports"
        / "data_drift.json"
    )

    if not script.is_file():
        raise FileNotFoundError(
            f"Evidently report script not found: {script}"
        )

    if not reference.is_file():
        raise FileNotFoundError(
            f"Reference prediction dataset not found: {reference}"
        )

    python = _evidently_python_executable()

    command = [
        str(python),
        str(script),
    ]

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    print("Generating production data-drift report.")
    print(f"Evidently interpreter: {python}")
    print("Reference model: deployed V1 ONNX.")
    print("Production observations: read from the host prediction log.")

    try:
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            timeout=540,
            check=False,
        )

    except subprocess.TimeoutExpired as exc:
        _print_subprocess_output(exc.stdout or exc.output)

        raise TimeoutError(
            "Evidently report generation exceeded 540 seconds."
        ) from exc

    output = _decode_output(result.stdout)
    _print_subprocess_output(output)

    if result.returncode != 0:
        raise RuntimeError(
            "Evidently report generation failed with exit code "
            f"{result.returncode}."
        )

    if not html_report.is_file() or not json_report.is_file():
        raise FileNotFoundError(
            "Evidently exited successfully, but its expected "
            "HTML or JSON report was not created."
        )

    if "STATUS: WAITING_FOR_PRODUCTION_DATA" in output:
        print(
            "Evidently status: WAITING_FOR_PRODUCTION_DATA. "
            "Not enough real production predictions yet. "
            "The monitoring task completed successfully."
        )
    elif "STATUS: DRIFT_REPORT_GENERATED" in output:
        print(
            "Evidently status: DRIFT_REPORT_GENERATED. "
            "The statistical data-drift report is available."
        )
    else:
        print(
            "Evidently report files exist. "
            "Review the report JSON for its detailed status."
        )

    print(f"HTML report: {html_report}")
    print(f"JSON report: {json_report}")


@flow(
    name="PPE v2 MLOps pipeline",
    log_prints=True,
)
def ppe_v2_mlops_pipeline(
    run_prepare: bool = True,
    recompute_evaluation: bool = False,
    generate_drift_report: bool = True,
) -> None:
    """Execute the PPE MLOps verification and monitoring pipeline.

    Training is never executed locally.

    Parameters
    ----------
    run_prepare:
        Run the DVC prepare stage.

    recompute_evaluation:
        Recompute validation and test metrics using the existing
        trained checkpoint. Does not trigger training.

    generate_drift_report:
        Generate the Evidently production data-drift report.
        This monitors the deployed V1 model separately from V2.
    """
    print("Starting PPE MLOps pipeline.")

    if run_prepare:
        run_dvc_stage("prepare")

    if recompute_evaluation:
        print("Recomputing validation metrics...")
        run_dvc_stage("evaluate")

        print("Recomputing test metrics...")
        run_dvc_stage("test")

    verify_v2_artifacts()

    run_quality_gate()

    if generate_drift_report:
        run_data_drift_report()
    else:
        print("Evidently drift report generation was skipped.")

    print(
        "PPE MLOps pipeline completed successfully. "
        "Training was not launched locally. "
        "No model was automatically promoted."
    )


def main() -> None:
    """Parse CLI arguments and execute the Prefect flow."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(
                encoding="utf-8",
                errors="replace",
            )

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--skip-prepare",
        action="store_true",
        help="Skip DVC preparation and verify existing artifacts only.",
    )

    parser.add_argument(
        "--recompute-evaluation",
        action="store_true",
        help=(
            "Run validation and test evaluation using the existing "
            "checkpoint. Training is not performed."
        ),
    )

    parser.add_argument(
        "--skip-drift-report",
        action="store_true",
        help="Skip Evidently production data-drift monitoring.",
    )

    args = parser.parse_args()

    ppe_v2_mlops_pipeline(
        run_prepare=not args.skip_prepare,
        recompute_evaluation=args.recompute_evaluation,
        generate_drift_report=not args.skip_drift_report,
    )


if __name__ == "__main__":
    main()
