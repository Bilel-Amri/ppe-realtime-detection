
"""FastAPI application exposing the PPE detector and monitoring services."""

from __future__ import annotations

import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

# --------------------------------------------------------------------------- #
# Repository imports
# --------------------------------------------------------------------------- #

_REPO_ROOT = Path(__file__).resolve().parents[2]

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fastapi import (  # noqa: E402
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)

from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from fastapi.responses import (  # noqa: E402
    FileResponse,
    JSONResponse,
    RedirectResponse,
)

from prometheus_client import (  # noqa: E402
    CONTENT_TYPE_LATEST,
    Counter,
    Histogram,
    generate_latest,
)

from .inference import (  # noqa: E402
    APP_VERSION,
    InvalidImageError,
    SERVICE,
    decode_image,
)

from .prediction_store import (  # noqa: E402
    append_prediction_event,
)

from .schemas import (  # noqa: E402
    BoundingBox,
    ClassInfo,
    Detection,
    ErrorResponse,
    HealthResponse,
    ImageSize,
    ModelMetadataResponse,
    PredictionResponse,
    SampleImage,
    SampleListResponse,
)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

logger = logging.getLogger(__name__)

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"

MAX_UPLOAD_BYTES = 15 * 1024 * 1024

SAMPLE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}

START_TIME = time.time()


# --------------------------------------------------------------------------- #
# Prometheus metrics
# --------------------------------------------------------------------------- #

HTTP_REQUESTS = Counter(
    "ppe_http_requests",
    "Total HTTP requests received by the PPE API.",
    ["method", "endpoint", "status_code"],
)

HTTP_REQUEST_DURATION = Histogram(
    "ppe_http_request_duration_seconds",
    "HTTP request duration in seconds.",
    ["method", "endpoint"],
    buckets=(
        0.005,
        0.01,
        0.025,
        0.05,
        0.1,
        0.25,
        0.5,
        1,
        2.5,
        5,
    ),
)

PREDICTION_REQUESTS = Counter(
    "ppe_prediction_requests",
    "PPE prediction request outcomes.",
    ["endpoint", "outcome"],
)

PREDICTION_INFERENCE_DURATION = Histogram(
    "ppe_prediction_inference_duration_seconds",
    "Model inference duration in seconds.",
    ["endpoint"],
    buckets=(
        0.005,
        0.01,
        0.025,
        0.05,
        0.1,
        0.25,
        0.5,
        1,
        2,
        5,
    ),
)

PREDICTION_DETECTION_COUNT = Histogram(
    "ppe_prediction_detections_per_request",
    "Number of detected objects per prediction request.",
    ["endpoint"],
    buckets=(0, 1, 2, 3, 5, 10, 15, 20, 30, 50),
)


# --------------------------------------------------------------------------- #
# Application lifecycle
# --------------------------------------------------------------------------- #

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model when the application starts."""
    SERVICE.load()
    yield


app = FastAPI(
    title="PPE Detection API",
    version=APP_VERSION,
    description=(
        "Real-time detection of Personal Protective Equipment (PPE) "
        "on construction sites with YOLO11. Uses ONNX Runtime for "
        "inference and MLflow for experiment tracking."
    ),
    lifespan=lifespan,
    openapi_tags=[
        {"name": "health", "description": "Server and model state."},
        {"name": "model", "description": "Model metadata and classes."},
        {"name": "inference", "description": "Prediction endpoints."},
        {"name": "samples", "description": "Demonstration images."},
    ],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------- #
# Prediction monitoring helpers
# --------------------------------------------------------------------------- #

def _record_prediction_metrics(
    endpoint: str,
    elapsed_ms: float,
    detections: List[Dict[str, Any]],
) -> None:
    """Record inference latency and the number of detected objects."""

    PREDICTION_INFERENCE_DURATION.labels(
        endpoint=endpoint,
    ).observe(
        max(float(elapsed_ms), 0.0) / 1000.0
    )

    PREDICTION_DETECTION_COUNT.labels(
        endpoint=endpoint,
    ).observe(len(detections))


def _log_prediction(
    image,
    detections: List[Dict[str, Any]],
    elapsed_ms: float,
    endpoint: str,
) -> None:
    """Persist prediction metadata without storing the uploaded image.

    Monitoring must never interrupt a successful inference response.
    """

    try:
        metadata = SERVICE.metadata()

        metadata["model_version"] = APP_VERSION

        log_path = append_prediction_event(
            image=image,
            detections=detections,
            inference_time_ms=elapsed_ms,
            endpoint=endpoint,
            model_metadata=metadata,
        )

        logger.info(
            "Prediction monitoring event saved: %s",
            log_path,
        )

    except Exception:
        logger.exception(
            "Could not save prediction monitoring event. "
            "The prediction response will still be returned."
        )


# --------------------------------------------------------------------------- #
# Prometheus HTTP middleware
# --------------------------------------------------------------------------- #

@app.middleware("http")
async def prometheus_metrics_middleware(
    request: Request,
    call_next,
):
    """Record HTTP request counts, durations and prediction outcomes."""

    # Exclude Prometheus scrapes from ordinary HTTP request counters.
    if request.url.path == "/metrics":
        return await call_next(request)

    start_time = time.perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response

    finally:
        duration = time.perf_counter() - start_time

        route = request.scope.get("route")
        endpoint = getattr(route, "path", None) or "unmatched"

        HTTP_REQUESTS.labels(
            method=request.method,
            endpoint=endpoint,
            status_code=str(status_code),
        ).inc()

        HTTP_REQUEST_DURATION.labels(
            method=request.method,
            endpoint=endpoint,
        ).observe(duration)

        if endpoint in {"/predict", "/predict/visualize"}:
            outcome = "success" if status_code < 400 else "error"

            PREDICTION_REQUESTS.labels(
                endpoint=endpoint,
                outcome=outcome,
            ).inc()


# --------------------------------------------------------------------------- #
# Error handlers
# --------------------------------------------------------------------------- #

def _code_for_status(status_code: int) -> str:
    return {
        400: "invalid_request",
        404: "not_found",
        413: "payload_too_large",
        503: "model_unavailable",
    }.get(status_code, "error")


def _error_response(
    status_code: int,
    code: str,
    detail: str,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "detail": detail,
            "status_code": status_code,
            "error": code,
        },
    )


@app.exception_handler(InvalidImageError)
async def invalid_image_handler(
    _request: Request,
    exc: InvalidImageError,
):
    return _error_response(
        400,
        "invalid_image",
        str(exc),
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(
    _request: Request,
    exc: HTTPException,
):
    return _error_response(
        exc.status_code,
        _code_for_status(exc.status_code),
        str(exc.detail),
    )


# --------------------------------------------------------------------------- #
# General helpers
# --------------------------------------------------------------------------- #

def _gpu_info() -> Dict[str, Any]:
    """Detect GPU availability without interrupting the API."""

    try:
        import torch

        if torch.cuda.is_available():
            return {
                "gpu_available": True,
                "gpu_name": torch.cuda.get_device_name(0),
            }

    except Exception:
        pass

    return {
        "gpu_available": False,
        "gpu_name": None,
    }


async def _read_upload(file: UploadFile) -> bytes:
    """Read an uploaded file and enforce the size limit."""

    payload = await file.read()

    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=(
                f"The uploaded file exceeds "
                f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
            ),
        )

    return payload


def _build_response(
    detections: List[Dict[str, Any]],
    elapsed_ms: float,
    image,
) -> PredictionResponse:
    """Convert raw detections into the validated response model."""

    payload: List[Detection] = []

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]

        payload.append(
            Detection(
                class_id=int(det.get("class_id", 0)),
                label=str(det.get("label", "unknown")),
                confidence=float(det.get("confidence", 0.0)),
                bbox=BoundingBox(
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    width=float(x2 - x1),
                    height=float(y2 - y1),
                ),
            )
        )

    metadata = SERVICE.metadata()

    return PredictionResponse(
        detections=payload,
        count=len(payload),
        inference_time_ms=round(elapsed_ms, 2),
        image_size=ImageSize(
            width=image.width,
            height=image.height,
        ),
        model_kind=str(metadata.get("model_kind", "unknown")),
        conf_threshold=float(metadata.get("conf_threshold", 0.25)),
        iou_threshold=float(metadata.get("iou_threshold", 0.45)),
    )


# --------------------------------------------------------------------------- #
# Prometheus metrics endpoint
# --------------------------------------------------------------------------- #

@app.get(
    "/metrics",
    include_in_schema=False,
)
async def prometheus_metrics():
    """Expose application metrics for Prometheus scraping."""

    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


# --------------------------------------------------------------------------- #
# General routes
# --------------------------------------------------------------------------- #

@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    """Redirect to Swagger documentation."""
    return RedirectResponse(url="/docs")


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["health"],
    summary="Server, GPU and model state",
    responses={
        503: {
            "model": ErrorResponse,
            "description": "Model not loaded",
        }
    },
)
async def health() -> HealthResponse:
    """Report server readiness, model and GPU state."""

    gpu = _gpu_info()
    ready = SERVICE.is_ready()
    metadata = SERVICE.metadata() if ready else {}

    return HealthResponse(
        status="ok" if ready else "degraded",
        model_loaded=ready,
        model_kind=str(metadata.get("model_kind", "unknown")),
        model_version=APP_VERSION,
        gpu_available=bool(gpu["gpu_available"]),
        gpu_name=gpu["gpu_name"],
        backend=str(metadata.get("backend", "none")),
        version=APP_VERSION,
        uptime_s=round(time.time() - START_TIME, 2),
    )


@app.get(
    "/model/metadata",
    response_model=ModelMetadataResponse,
    tags=["model"],
    summary="Model metadata, classes and metrics",
)
async def model_metadata() -> ModelMetadataResponse:
    """Describe the model architecture, classes and evaluation metrics."""

    try:
        metadata = SERVICE.metadata()

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"The model is not available: {exc}",
        ) from exc

    classes = [
        ClassInfo(
            id=int(item["id"]),
            name=str(item["name"]),
        )
        for item in metadata.get("classes", [])
    ]

    return ModelMetadataResponse(
        model_kind=str(metadata.get("model_kind", "unknown")),
        backend=str(metadata.get("backend", "none")),
        model_path=metadata.get("model_path"),
        architecture=str(metadata.get("architecture", "YOLO11")),
        base_model=str(metadata.get("base_model", "yolo11n.pt")),
        num_classes=int(metadata.get("num_classes", len(classes))),
        classes=classes,
        imgsz=int(metadata.get("imgsz", 640)),
        conf_threshold=float(metadata.get("conf_threshold", 0.25)),
        iou_threshold=float(metadata.get("iou_threshold", 0.45)),
        metrics=metadata.get("metrics", {}) or {},
    )


# --------------------------------------------------------------------------- #
# Prediction endpoints
# --------------------------------------------------------------------------- #

@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["inference"],
    summary="Structured prediction for an uploaded image",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid image"},
        413: {"model": ErrorResponse, "description": "Upload too large"},
        503: {"model": ErrorResponse, "description": "Model not loaded"},
    },
)
async def predict(
    file: UploadFile = File(
        ...,
        description="Image to analyse (JPEG, PNG, WEBP)",
    ),
    conf: Optional[float] = Query(
        None,
        ge=0.0,
        le=1.0,
        description="Override the confidence threshold",
    ),
    iou: Optional[float] = Query(
        None,
        ge=0.0,
        le=1.0,
        description="Override the NMS IoU threshold",
    ),
) -> PredictionResponse:
    """Detect PPE objects and return structured JSON."""

    payload = await _read_upload(file)
    image = decode_image(payload)

    try:
        detections, elapsed_ms = SERVICE.predict(
            image,
            conf_threshold=conf,
            iou_threshold=iou,
        )

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc

    _record_prediction_metrics(
        endpoint="/predict",
        elapsed_ms=elapsed_ms,
        detections=detections,
    )

    _log_prediction(
        image=image,
        detections=detections,
        elapsed_ms=elapsed_ms,
        endpoint="/predict",
    )

    return _build_response(
        detections,
        elapsed_ms,
        image,
    )


@app.post(
    "/predict/visualize",
    tags=["inference"],
    summary="Annotated image with boxes and labels",
    response_class=Response,
    responses={
        200: {
            "content": {"image/png": {}},
            "description": "Annotated PNG",
        },
        400: {"model": ErrorResponse, "description": "Invalid image"},
        413: {"model": ErrorResponse, "description": "Upload too large"},
        503: {"model": ErrorResponse, "description": "Model not loaded"},
    },
)
async def predict_visualize(
    file: UploadFile = File(
        ...,
        description="Image to analyse (JPEG, PNG, WEBP)",
    ),
    conf: Optional[float] = Query(None, ge=0.0, le=1.0),
    iou: Optional[float] = Query(None, ge=0.0, le=1.0),
) -> Response:
    """Return the image with detected objects drawn on top."""

    payload = await _read_upload(file)
    image = decode_image(payload)

    try:
        detections, elapsed_ms = SERVICE.predict(
            image,
            conf_threshold=conf,
            iou_threshold=iou,
        )

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc

    _record_prediction_metrics(
        endpoint="/predict/visualize",
        elapsed_ms=elapsed_ms,
        detections=detections,
    )

    _log_prediction(
        image=image,
        detections=detections,
        elapsed_ms=elapsed_ms,
        endpoint="/predict/visualize",
    )

    from src.utils.viz import draw_detections, to_png_bytes

    annotated = draw_detections(
        image,
        detections,
    )

    return Response(
        content=to_png_bytes(annotated),
        media_type="image/png",
        headers={
            "X-Inference-Time-Ms": f"{elapsed_ms:.2f}",
        },
    )


# --------------------------------------------------------------------------- #
# Sample endpoints
# --------------------------------------------------------------------------- #

@app.get(
    "/samples",
    response_model=SampleListResponse,
    tags=["samples"],
    summary="List pre-loaded sample images",
)
async def list_samples() -> SampleListResponse:
    """Return images used by the frontend gallery."""

    samples: List[SampleImage] = []

    if SAMPLES_DIR.exists():
        from PIL import Image

        for path in sorted(SAMPLES_DIR.iterdir()):

            if path.suffix.lower() not in SAMPLE_SUFFIXES:
                continue

            try:
                with Image.open(path) as handle:
                    width, height = handle.size

            except Exception:
                width, height = 0, 0

            samples.append(
                SampleImage(
                    name=path.name,
                    url=f"/samples/{path.name}",
                    width=width,
                    height=height,
                )
            )

    return SampleListResponse(
        count=len(samples),
        samples=samples,
    )


@app.get(
    "/samples/{name}",
    tags=["samples"],
    summary="Serve one sample image",
)
async def get_sample(name: str) -> Response:
    """Return the raw bytes of a sample image."""

    safe_name = Path(name).name
    path = SAMPLES_DIR / safe_name

    if (
        not path.exists()
        or path.suffix.lower() not in SAMPLE_SUFFIXES
    ):
        raise HTTPException(
            status_code=404,
            detail=f"Sample '{safe_name}' not found.",
        )

    return FileResponse(str(path))


__all__ = [
    "app",
    "SAMPLES_DIR",
    "MAX_UPLOAD_BYTES",
]
