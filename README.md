<div align="center">

# PPE Real-Time Detection

### From computer-vision inference to a reproducible, deployable and observable MLOps system.

A construction-site safety solution that detects Personal Protective Equipment (PPE) with a fine-tuned **YOLO11n** model, serves predictions through **FastAPI + ONNX Runtime**, and operationalizes the model lifecycle with **DVC, MLflow, Docker, GitHub Actions, Evidently, Prometheus and Grafana**.

<p>
  <a href="https://github.com/Bilel-Amri/ppe-realtime-detection/actions/workflows/ci-tests.yml?query=branch%3Afeat%2Fmlops-foundation">
    <img src="https://github.com/Bilel-Amri/ppe-realtime-detection/actions/workflows/ci-tests.yml/badge.svg?branch=feat%2Fmlops-foundation" alt="CI status" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11" />
  <img src="https://img.shields.io/badge/Computer%20Vision-YOLO11-111827" alt="YOLO11" />
  <img src="https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED" alt="ONNX Runtime" />
  <img src="https://img.shields.io/badge/MLOps-DVC%20%7C%20MLflow-7B61FF" alt="DVC and MLflow" />
  <img src="https://img.shields.io/badge/Monitoring-Evidently%20%7C%20Prometheus%20%7C%20Grafana-E6522C" alt="Monitoring stack" />
</p>

[Repository](https://github.com/Bilel-Amri/ppe-realtime-detection) ·
[GitHub Actions](https://github.com/Bilel-Amri/ppe-realtime-detection/actions) ·
[Latest verified CI run](https://github.com/Bilel-Amri/ppe-realtime-detection/actions/runs/49219497530)

</div>

---

## The project in 30 seconds

Construction sites are dynamic environments where missing or incorrectly worn protective equipment can create serious risks. This project turns PPE detection into an **end-to-end ML product**, rather than stopping at a notebook or a trained checkpoint.

A user uploads an image through a React interface. The FastAPI service validates the request, runs the fine-tuned model through ONNX Runtime, and returns detections with class labels, confidence scores, bounding boxes and inference timing. The surrounding MLOps platform tracks datasets and experiments, evaluates candidate models, packages the application, deploys a staging build, and monitors application behaviour and input-data drift.

> **Project focus:** reproducibility, controlled model promotion, optimized inference, automated delivery and operational observability.

## At a glance

| Area | Implementation |
|---|---|
| Use case | PPE object detection for construction-site imagery |
| Dataset | Construction Site Safety dataset, 10 detection classes |
| Detection model | Fine-tuned Ultralytics YOLO11n, 640 × 640 input |
| API | FastAPI, Pydantic and OpenAPI/Swagger |
| Inference | ONNX Runtime; production inference path uses the V1 ONNX model |
| User interface | React, Vite and Tailwind CSS |
| Dataset and pipeline versioning | DVC with an Amazon S3 remote |
| Experiment tracking | MLflow Tracking and Model Registry, backed by PostgreSQL |
| Model evaluation | Validation and held-out test evaluation, benchmark artifacts and quality gates |
| Orchestration | Prefect for controlled preparation, verification, evaluation and monitoring tasks |
| Packaging and delivery | Docker Compose, GitHub Actions and GitHub Container Registry |
| Monitoring | Prediction metadata, Evidently, Prometheus, Pushgateway and Grafana |

**Detection classes:** Hardhat, Mask, No Hardhat, No Mask, No Safety Vest, Person, Safety Cone, Safety Vest, Machinery and Vehicle.

## Product and system architecture

```mermaid
flowchart LR
    U[User / image] --> UI[React frontend]
    UI -->|multipart image request| API[FastAPI service]
    API --> PRE[Image validation and preprocessing]
    PRE --> ONNX[YOLO11n ONNX model]
    ONNX --> RT[ONNX Runtime]
    RT --> RES[Detections: classes, scores, boxes, latency]
    RES --> UI

    API --> LOG[Structured prediction metadata]
    LOG --> EVI[Evidently drift analysis]
    EVI -->|drift metrics| PG[Prometheus Pushgateway]
    PG --> PROM[Prometheus]
    API -->|/metrics| PROM
    PROM --> GRAF[Grafana dashboards and alerts]
```

### Prediction path

1. The React application accepts an uploaded image, a sample-gallery image or a webcam capture.
2. FastAPI validates the incoming request and applies the configured confidence and IoU thresholds.
3. The inference layer loads the fine-tuned ONNX model and executes it with ONNX Runtime.
4. The API returns structured detections, including class, confidence, bounding-box coordinates, image dimensions and inference time.
5. The frontend renders the boxes and presents the prediction information to the user.
6. The backend records derived prediction metadata for monitoring; the monitoring log is not intended to store uploaded image bytes.

## Application capabilities

### Computer-vision experience

- Image upload with drag-and-drop support.
- Sample-image gallery for repeatable demonstrations.
- Webcam capture and browser-side presentation of inference results.
- Per-detection labels, confidence scores and bounding boxes.
- Configurable confidence and IoU thresholds.
- Server-side inference timing and client round-trip timing.
- FastAPI health and model-metadata endpoints.

### API surface

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service health and loaded-model status |
| `GET` | `/model/metadata` | Model identity, configuration and available metadata |
| `POST` | `/predict` | Run inference and return structured detections |
| `POST` | `/predict/visualize` | Return an annotated image |
| `GET` | `/samples` | List available demonstration images |
| `GET` | `/samples/{name}` | Retrieve a sample image |
| `GET` | `/metrics` | Expose backend metrics for Prometheus |

Interactive API documentation is available at `/docs` when the backend is running.

Example request from Windows PowerShell or CMD:

```cmd
curl.exe -X POST -F "file=@backend/app/samples/sample_01.jpg" http://localhost:8000/predict
```

A prediction response contains a `detections` collection, a detection count, `inference_time_ms`, image dimensions, model information and the thresholds used for inference.

## Model lifecycle and evaluation

This project deliberately separates the model used by the application from a newly trained candidate. It avoids replacing a working inference artifact merely because a newer experiment exists.

| Model | Registry version | Current role |
|---|---:|---|
| PPE V1 | `1` | Existing application model; MLflow registry stage `Staging` |
| PPE V2 | `2` | Evaluated candidate; not promoted automatically |

**V1 remains the deployed inference model. V2 is a candidate.** The MLflow stage named `Staging` is a Model Registry state; it is distinct from the separate Docker Compose staging environment.

### PPE V2 — held-out test results

The committed V2 test-metric snapshot records evaluation on **140 test images containing 885 annotated instances**.

| Metric | V2 test result |
|---|---:|
| Precision | **0.8558** |
| Recall | **0.5974** |
| mAP@0.5 | **0.7202** |
| mAP@0.5:0.95 | **0.5046** |

Source: [`reports/v2-test-metrics.json`](reports/v2-test-metrics.json), generated from the DVC-tracked V2 test evaluation artifact.

These values describe V2's held-out test evaluation. The historical V1 metrics were produced using a different split, so they are **not a controlled, same-split comparison** and should not be used to claim that V2 is better or worse than V1.

### Model-quality gate

The CI workflow validates the committed V2 test-metric snapshot before the staging-image job can run. The current configured minimums are:

| Metric | Minimum required |
|---|---:|
| mAP@0.5 | `0.70` |
| mAP@0.5:0.95 | `0.48` |
| Precision | `0.80` |
| Recall | `0.55` |

The quality gate checks the recorded evaluation result; it does not train a model and it does not promote V2 into the production inference path.

## MLOps lifecycle

```mermaid
flowchart TD
    DS[Source dataset] --> PREP[DVC: prepare]
    PREP --> DATA[Versioned processed dataset]
    DATA --> GPU[YOLO11n V2 training on Colab GPU]
    GPU --> CKPT[Checkpoint and training artifacts]
    CKPT --> DVC[DVC: track artifacts in S3]
    CKPT --> MLF[MLflow: runs, metrics and registry]
    CKPT --> EVAL[DVC: evaluate and export ONNX]
    EVAL --> TEST[DVC: held-out test evaluation]
    TEST --> GATE[Model-quality gate]
    GATE --> CI[GitHub Actions]
    CI --> IMG[Build and publish staging images]
    IMG --> STAGE[Docker Compose staging]
```

### DVC — dataset and pipeline versioning

DVC tracks the data and model artifacts that should not be stored as ordinary Git blobs. The project pipeline is defined in [`dvc.yaml`](dvc.yaml) and currently contains four stages:

| Stage | Responsibility |
|---|---|
| `prepare` | Validate, split and prepare the V2 dataset |
| `train` | Train the V2 YOLO11n model and track its outputs |
| `evaluate` | Evaluate the trained checkpoint and export ONNX artifacts |
| `test` | Evaluate the candidate on the held-out test split |

The processed V2 dataset contains **2,831 images**. The DVC remote is backed by Amazon S3. The S3 bucket and AWS credentials are environment-specific and must be configured by each user; credentials are not stored in this repository.

Useful commands:

```cmd
.venv\Scripts\dvc.exe status
.venv\Scripts\dvc.exe dag
.venv\Scripts\dvc.exe remote list
.venv\Scripts\dvc.exe status -c
```

If the DVC remote is not configured in a fresh local clone, configure your own remote and AWS authentication before pulling artifacts:

```cmd
.venv\Scripts\dvc.exe remote add -d s3remote s3://YOUR_DVC_BUCKET
.venv\Scripts\dvc.exe pull
```

If `s3remote` already exists, do not add it again. Use `dvc remote list` to inspect the configured remote first.

### MLflow — experiment tracking and model registry

MLflow is used to:

- Record experiment runs, parameters and metrics.
- Keep evaluation and benchmark artifacts associated with their runs.
- Register model versions and make model lineage inspectable.
- Keep the V1 deployed model separate from the V2 candidate.

The tracking server uses PostgreSQL as its backend store and a Docker volume for MLflow artifacts.

### Remote training and controlled orchestration

V2 training is performed on a remote GPU runtime (Google Colab), not on the local Windows machine. The local Prefect flow intentionally does **not** permit the DVC `train` stage. It can run preparation, verify previously generated artifacts, apply the test-metric quality gate, optionally recompute evaluation using the existing checkpoint, and generate the Evidently report.

This separation prevents an accidental local CPU retraining run and prevents automatic model promotion.

For an existing Windows development setup with the Prefect and Evidently environments installed, the flow can be launched with:

```cmd
set EVIDENTLY_PYTHON=%CD%\.venv-monitoring\Scripts\python.exe
"%USERPROFILE%\.venvs\ppe-prefect\Scripts\python.exe" orchestration\prefect_flow.py --skip-prepare
```

Remove `--skip-prepare` when you explicitly want the flow to run the DVC `prepare` stage. The flow never launches training.

## CI/CD and staging delivery

The main GitHub Actions workflow is [`ci-tests.yml`](.github/workflows/ci-tests.yml). On pushes and pull requests to the configured development branches, it runs:

1. **Backend — lint and tests:** Python linting, API tests, offline core tests and backend-wiring checks.
2. **Frontend — lint and build:** ESLint, production build and static source checks.
3. **MLOps — V2 model quality gate:** validates `reports/v2-test-metrics.json` against the configured thresholds.
4. **Docker images — build and publish staging:** builds backend and frontend images; on a push to `feat/mlops-foundation`, publishes the staging images to GitHub Container Registry after the required checks pass.

The separate [`docker-build.yml`](.github/workflows/docker-build.yml) workflow provides a manual Docker image build validation without publishing images.

### Verified delivery checkpoint

Commit [`5c3bbfe`](https://github.com/Bilel-Amri/ppe-realtime-detection/commit/5c3bbfe) — `feat: finalize PPE monitoring and drift alerting` — has a **successful GitHub Actions run**, including backend checks, frontend checks, the V2 quality gate, and the Docker staging-image job.

[Open the successful run](https://github.com/Bilel-Amri/ppe-realtime-detection/actions/runs/49219497530).

### Staging images

The staging Compose file uses:

```text
ghcr.io/bilel-amri/ppe-backend:staging
ghcr.io/bilel-amri/ppe-frontend:staging
```

The local staging environment is separate from the main Compose environment and exposes its services on ports `18000` and `18080`.

## Monitoring and observability

The monitoring design combines application telemetry with statistical monitoring of prediction-derived input features.

### Prediction metadata

The backend writes structured JSON Lines records to:

```text
monitoring/data/predictions.jsonl
```

The log records derived operational and prediction attributes such as model identity, inference backend, image dimensions, image brightness/contrast statistics, inference duration, detection counts, class counts and confidence summaries. It is used for monitoring and is not a raw-image archive.

### Evidently — data drift

The drift workflow compares a reference set with eligible current prediction records. It monitors features such as:

- Image width, height, aspect ratio and luminance statistics.
- Number of detections and unique detected classes.
- Confidence summaries.
- Per-class detection counts.

The generated reports are written to:

```text
monitoring/reports/data_drift.html
monitoring/reports/data_drift.json
```

The current recorded demonstration snapshot is:

| Item | Snapshot |
|---|---:|
| Reference observations | `140` |
| Eligible current observations | `38` |
| Drifted monitored features | `15 / 17` |
| Drift share | **88.24%** |
| Per-feature PSI threshold | `0.1` |
| Minimum reference/current samples | `100 / 30` |

**Interpretation matters:** the reference observations were generated by scoring held-out test images with the V1 ONNX model. The current sample includes controlled validation-image replay; it is not verified real customer traffic. The 88.24% figure means that 15 of 17 monitored features were classified as drifted under the configured statistical test. It does **not** mean that 88.24% of predictions are wrong, nor does it prove a drop in model accuracy or concept drift.

### Prometheus and Pushgateway

Prometheus scrapes:

- The FastAPI backend at `/metrics`.
- The Pushgateway, which receives drift metrics published by the host-side monitoring script.

The configured scrape and evaluation intervals are 15 seconds. The drift publisher exposes metrics including drift share, drifted-feature count, monitoring readiness, successful computation state, sample counts and report timestamp.

### Alert rules

The Prometheus rule file is [`monitoring/prometheus/alerts.yml`](monitoring/prometheus/alerts.yml).

| Alert | Condition | Severity |
|---|---|---|
| `PPEDataDriftDetected` | Drift share is at least 50% and a valid computation is available | Warning |
| `PPEMonitoringInsufficientData` | Minimum current sample requirement is not met | Warning |
| `PPEDataDriftReportStale` | No report timestamp exists or the report is older than 24 hours | Warning |
| `PPEPushgatewayUnavailable` | Prometheus cannot scrape Pushgateway | Critical |

### Grafana dashboard

The provisioned **PPE Detection - MLOps Monitoring** dashboard brings together service availability, HTTP request/error rates, latency, prediction activity, inference metrics, backend resource usage and feature-level drift indicators.

## Run the project locally (Windows)

### Prerequisites

- Windows 10/11.
- Git.
- Docker Desktop with Docker Compose v2.
- Python 3.11 for local scripts and tests.
- Node.js 20 for frontend development (not required when using the prebuilt Docker frontend).
- AWS credentials and access to the configured DVC S3 bucket only when pulling DVC-managed data/artifacts.

### 1. Clone the project

```cmd
git clone --branch feat/mlops-foundation --single-branch https://github.com/Bilel-Amri/ppe-realtime-detection.git
cd ppe-realtime-detection
```

### 2. Create your local environment file

```cmd
copy .env.example .env
notepad .env
```

The Compose stack requires a Grafana admin password. Add these local settings to `.env` (and change the sample database password for your own environment):

```dotenv
POSTGRES_PASSWORD=change-this-local-database-password
GRAFANA_ADMIN_USER=admin
GRAFANA_ADMIN_PASSWORD=change-this-local-grafana-password
GRAFANA_PORT=3000
PROMETHEUS_PORT=9090
```

For the fine-tuned ONNX inference path, set:

```dotenv
PPE_BACKEND=onnx
PPE_CONF=0.25
PPE_IOU=0.45
```

Keep `.env`, AWS credentials and access tokens local. Never commit them.

### 3. Restore DVC-managed artifacts when required

If the model and dataset artifacts are not already present in the clone, configure the S3 remote and authenticate with AWS, then run `dvc pull` as described in the DVC section. Verify the expected ONNX model artifact is present before forcing `PPE_BACKEND=onnx`.

### 4. Start the complete stack

```cmd
docker compose up -d --build
docker compose ps
```

Check the backend:

```cmd
curl.exe http://localhost:8000/health
curl.exe http://localhost:8000/model/metadata
```

### 5. Open the services

| Service | Local URL |
|---|---|
| React application | <http://localhost:8080> |
| FastAPI | <http://localhost:8000> |
| Swagger / OpenAPI | <http://localhost:8000/docs> |
| MLflow | <http://localhost:5000> |
| Prometheus | <http://localhost:9090> |
| Prometheus targets | <http://localhost:9090/targets> |
| Prometheus alerts | <http://localhost:9090/alerts> |
| Pushgateway | <http://localhost:9091> |
| Grafana | <http://localhost:3000> |

Grafana credentials are the values configured in `.env`.

### 6. Start the published staging deployment

The staging deployment uses images published by the GitHub Actions pipeline:

```cmd
docker compose -f docker-compose.staging.yml pull
docker compose -f docker-compose.staging.yml up -d
docker compose -f docker-compose.staging.yml ps
```

| Staging service | Local URL |
|---|---|
| Frontend | <http://localhost:18080> |
| Backend health | <http://localhost:18000/health> |
| Backend Swagger | <http://localhost:18000/docs> |

### 7. Generate and publish a drift report

The Evidently environment is isolated from the main application environment. With the project's monitoring environment and Docker stack available, run:

```cmd
.venv-monitoring\Scripts\python.exe scripts\generate_data_drift_report.py
.venv\Scripts\python.exe scripts\publish_drift_metrics.py
start "" "monitoring\reports\data_drift.html"
```

The report generator requires at least 100 reference observations and 30 eligible current observations. When there are not enough current observations, it reports a waiting state instead of presenting an unsupported drift conclusion.

### Stop the environments

```cmd
docker compose -f docker-compose.staging.yml down
docker compose down
```

The commands above stop containers without deleting named volumes. Avoid `docker compose down -v` unless you intentionally want to delete persisted database, MLflow, Prometheus, Grafana and Pushgateway data.

## Tests and validation

The CI workflow runs backend linting and tests, offline core tests, API-wiring checks, frontend lint/build checks, a V2 metric quality gate and Docker image builds.

Useful local checks from the repository root:

```cmd
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m flake8 src backend scripts tests_local --count --statistics
cd frontend
npm install
npm run lint
npm run build
cd ..
```

The offline checks can also be run independently:

```cmd
.venv\Scripts\python.exe tests_local\_minipytest.py
.venv\Scripts\python.exe tests_local\check_backend_wiring.py
node tests_local\check_frontend.js
```

## Repository map

```text
ppe-realtime-detection/
├── .github/workflows/       # CI, model-quality gate and Docker workflows
├── backend/                 # FastAPI application, inference and API tests
├── frontend/                # React + Vite user interface
├── src/                     # Dataset, model, inference and shared logic
├── data/                    # DVC-managed raw and processed datasets
├── artifacts/               # DVC-managed model checkpoints and evaluation outputs
├── models/                  # Application model assets / metadata
├── scripts/                 # Dataset, evaluation, monitoring and quality-gate scripts
├── notebooks/               # GPU training and experimentation notebooks
├── orchestration/            # Prefect MLOps flow
├── monitoring/
│   ├── data/                 # Reference and derived prediction logs
│   ├── reports/              # Evidently HTML and JSON reports
│   ├── prometheus/           # Scrape configuration and alert rules
│   └── grafana/              # Provisioning and dashboard definition
├── reports/                 # Small committed evaluation snapshot for CI
├── tests_local/              # Offline and integration-wiring checks
├── docker-compose.yml        # Main app, MLflow, database and monitoring stack
├── docker-compose.staging.yml# Published-image staging deployment
├── dvc.yaml                  # Reproducible data/model pipeline
├── dvc.lock                  # Resolved DVC dependency state
├── params.yaml               # Dataset and training parameters
└── README.md
```

## Engineering decisions and limitations

- **No automatic model promotion:** V2 remains a candidate until a deliberate evaluation and promotion decision is made.
- **Remote GPU training:** local orchestration intentionally excludes the training stage; this avoids accidental CPU retraining.
- **Data drift is not model-quality drift:** a distribution change is an investigation signal, not proof of reduced accuracy.
- **Controlled monitoring sample:** the documented drift snapshot includes replayed validation images and must not be presented as a measurement of real customer traffic.
- **No safety certification:** this is an engineering and demonstration project. Model detections require human review and are not a substitute for site safety procedures or certified safety controls.
- **Local-first deployment:** the documented Docker Compose and staging environments run on the developer's machine; no public hosted production endpoint is claimed.
- **Secrets stay outside Git:** S3 access credentials, `.env` files and registry tokens must be managed locally or through CI secrets.

## References

- [Construction Site Safety dataset — Roboflow Universe](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety)
- [Construction Site Safety dataset — Kaggle](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow)
- [Ultralytics YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/)
- [ONNX Runtime documentation](https://onnxruntime.ai/docs/)
- [DVC documentation](https://dvc.org/doc)
- [MLflow documentation](https://mlflow.org/docs/latest/index.html)
- [Evidently documentation](https://docs.evidentlyai.com/)
- [Prometheus documentation](https://prometheus.io/docs/)
- [Grafana documentation](https://grafana.com/docs/)

---

<div align="center">

**Built by [Bilel Amri](https://github.com/Bilel-Amri)**  
[GitHub](https://github.com/Bilel-Amri) · [LinkedIn](https://www.linkedin.com/in/amri-bilel-53092b283/)

</div>
