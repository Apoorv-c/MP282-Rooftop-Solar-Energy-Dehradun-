# ☀️ Rooftop Solar Energy Prediction — An End-to-End MLOps Pipeline

<div align="center">

![Project Banner](https://img.shields.io/badge/MP282-Rooftop%20Solar%20AI-f4a300?style=for-the-badge&logo=sunrise&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Gradient%20Boosting-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Tracking%20%26%20Registry-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerised-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-3%20Replicas-326CE5?style=for-the-badge&logo=kubernetes&logoColor=white)
![CI](https://img.shields.io/badge/GitHub%20Actions-CI-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)

**SCSE3040 MLOps Mini Project · Problem ID: MP282 · Group ID: G058**

*A monitored, retrainable, containerised service that predicts daily rooftop solar energy output for the Dehradun Rooftop Solar Cooperative.*

</div>

---

## 🌟 What is this project?

The **Dehradun Rooftop Solar Cooperative** (a simulated client) has put solar panels on hundreds of roofs. Members want to know how much energy their panels will produce each day so they can plan heavy loads such as water pumps and washing machines, and spot panels that are under-performing.

This project builds the **whole MLOps life cycle** around that prediction task, not just a model. You send panel and weather details to an API, and the service:
- Predicts the day's energy output (`energy_kwh`) as a number
- Rejects impossible inputs before they ever reach the model
- Runs from a Docker image on Kubernetes with health probes
- Is covered by automated tests that run on every push
- Is monitored for data drift and retrained under a clear promotion rule

---

## ✨ Features at a Glance

### 🧹 Data Quality Audit
Seven standard data-problem checks implemented as reusable code, with results recorded in `findings.yaml`.

- Leaking column detection (a column not available at prediction time)
- Unit mix-up, sentinel value, duplicate, stuck-sensor, target-typo and spelling-variant checks
- 4 of the 7 problems were found in the training data and fixed by the cleaning pipeline

### 🧪 Tracked Experiments & Model Registry
- Three candidate models compared on MAE, all configured from `params.yaml`
- Every run logs parameters, data SHA-256 hash, metric and model to **MLflow** (SQLite backend)
- Best model registered as `MP282_Solar_Energy_Model` with a `champion` alias

### 🔌 Validated Prediction API
- FastAPI service with `GET /health` and `POST /predict`
- The client's two business rules live in the request schema, so bad input gets **HTTP 422**
- Structured JSON logging to standard output

### 📈 Monitoring & Retraining
- **PSI** (Population Stability Index) drift check on every numeric feature
- Per-area error analysis to find the worst-served group
- Time-ordered retraining with an automatic **promotion rule**: promote v2 only if its MAE is at least 5% lower than v1's

### 🚢 Deployment Ready
Dockerfile, Kubernetes manifests (3 replicas, readiness and liveness probes) and a GitHub Actions CI workflow.

---

## 🧠 How the Model Works

The prediction engine is a **Gradient Boosting Regressor** inside a scikit-learn `Pipeline` that also handles imputation and encoding, so the API can pass the raw eight fields straight to `predict()`.

| Property | Value |
|---|---|
| Task | Regression (target: `energy_kwh`) |
| Algorithm | Gradient Boosting (`n_estimators=100`, `learning_rate=0.05`, `max_depth=3`) |
| Features | 8 (6 numeric + 2 categorical) |
| Numeric handling | Median imputation |
| Categorical handling | Most-frequent imputation + one-hot encoding (`handle_unknown="ignore"`) |
| Metric | MAE (Mean Absolute Error, in kWh) |
| Reproducibility | `random_state=42`, 80/20 split, all settings in `params.yaml` |

### 🧾 Input Features

| Feature | Unit | Meaning |
|---|---|---|
| `panel_area_m2` | m² | Panel area |
| `sunshine_hours` | hours | Hours of bright sunshine |
| `temp_c` | °C | Maximum temperature |
| `dust_days` | days | Days since the panels were cleaned |
| `panel_age_yr` | years | Age of the panels |
| `cloud_cover_pct` | % | Cloud cover at noon |
| `roof_type` | text | `flat`, `sloped` or `tin` |
| `area` | text | `Old City`, `New Colony` or `Industrial` |

### 📊 Model Selection (v1, Validation Set)

| Model | Validation MAE (kWh) |
|---|---|
| Random Forest, 100 trees | 2.2065 |
| Random Forest, 200 trees | 2.1947 |
| **Gradient Boosting** | **2.0827** ✅ |

### 🔬 Data Problems Found and Fixed

| Issue | Present | Fix applied in `cleaning.py` |
|---|---|---|
| Leaking column (`meter_reading_kwh`) | ✅ | Column dropped; it is only known after the day ends |
| Unit mix-up (Industrial `sunshine_hours` in minutes) | ✅ | Divided by 60 |
| Sentinel value (`-1` in `cloud_cover_pct`, 56 rows) | ✅ | Replaced with missing, then imputed in the pipeline |
| Spelling variants (`roof_type`) | ✅ | Trimmed, lower-cased, mapped to 3 true levels |
| Duplicate rows | ❌ | — |
| Stuck sensor | ❌ | — |
| Target typos | ❌ | — |

---

## 📉 Monitoring, Retraining & Promotion

When July–August data (`later.csv`) arrived, the pipeline checked for drift and retrained.

| Step | Result |
|---|---|
| Most drifted feature (PSI, 10 bins) | `panel_area_m2` with **PSI = 5.5155** (other features 0.007–0.032) |
| Worst-served area for v1 on `later.csv` | **New Colony**, MAE 20.97 kWh (Old City 7.13, Industrial 7.50) |
| v1 MAE on last 30% of `later.csv` | 13.7095 kWh |
| v2 MAE on last 30% of `later.csv` | **5.2443 kWh** |
| Reduction | ~61.7% (rule requires at least 5%) |
| Decision | ✅ **v2 promoted**, `@champion` now points to version 2 |

> v2 is trained on cleaned `train.csv` plus the first 70% (by date) of `later.csv` and is tested on the last 30%. The cooperative added much larger panels over the summer, so v1 was being asked about sizes it had never seen.

---

## 🚀 Running Locally

### 1. Clone the repo
```bash
git clone https://github.com/Apoorv-c/MP282-Rooftop-Solar-Energy-Dehradun-.git
cd MP282-Rooftop-Solar-Energy-Dehradun
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Start the API
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then open **http://localhost:8000/docs** for the interactive Swagger UI.

> The exported model (`models/model.joblib`) and the cleaned data in `data/processed/` are included in the repo, so no training step is needed to run the API.

### 4. Try a prediction
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "panel_area_m2": 20.0,
    "sunshine_hours": 6.0,
    "temp_c": 30.0,
    "dust_days": 5.0,
    "panel_age_yr": 2.0,
    "cloud_cover_pct": 10.0,
    "roof_type": "flat",
    "area": "New Colony"
  }'
```
Response: `{"prediction": <energy_kwh as a float>}`

### Optional: Re-run the pipeline
The raw CSVs are tracked with DVC, so pull them first (requires access to the DVC remote):
```bash
dvc pull
python -m src.data_checks.checks            # run the seven data checks
python -m src.preprocessing.run_cleaning    # write cleaned data to data/processed/
python src/model/train.py                   # train 3 models, register v1 as champion
python src/model/evaluate_v1.py             # v1 MAE per area on later.csv
python src/monitoring/psi.py                # PSI drift per numeric feature
python src/model/retrain.py                 # train v2, apply promotion rule
python export_model.py                      # export @champion to models/model.joblib
```

### Run the tests
```bash
PYTHONPATH=. python -m pytest tests/ -v
```

---

## 🗂️ Project Structure

```
MP282-Rooftop-Solar-Energy-Dehradun/
│
├── app/
│   └── main.py                   # FastAPI app: /health, /predict, JSON logging
│
├── src/
│   ├── data_checks/
│   │   └── checks.py             # Seven data-problem detectors
│   ├── preprocessing/
│   │   ├── cleaning.py           # clean_data(): the four fixes
│   │   └── run_cleaning.py       # Cleans train / later / holdout files
│   ├── model/
│   │   ├── train.py              # Trains 3 models, logs to MLflow, registers v1
│   │   ├── evaluate_v1.py        # v1 MAE by area on later.csv
│   │   └── retrain.py            # v2 retraining + 5% promotion rule
│   ├── monitoring/
│   │   └── psi.py                # Population Stability Index
│   └── service/
│       ├── schemas.py            # Pydantic request model with client rules
│       └── predictor.py          # Loads model.joblib and predicts
│
├── tests/
│   ├── test_api.py               # 5 API tests
│   └── test_preprocessing.py     # 3 cleaning tests
│
├── data/
│   ├── raw/                      # DVC pointers (train, later) + holdout features
│   └── processed/                # Cleaned train.csv, later.csv, holdout_features.csv
│
├── models/
│   └── model.joblib              # Exported champion model
├── predictions/
│   └── holdout_predictions.csv   # record_id, prediction (September 2026)
│
├── params.yaml                   # Seed, split, model hyper-parameters
├── findings.yaml                 # Data findings, tracking and monitoring results
├── reports/
│   └── findings.yaml             # Same form at the path the marking tool reads
├── mlflow.db                     # MLflow tracking + registry (SQLite)
├── export_model.py               # Registry champion -> models/model.joblib
├── Dockerfile                    # python:3.12-slim image
├── k8s/
│   ├── deployment.yaml           # Deployment: 3 replicas, readiness + liveness probes
│   └── service.yaml              # ClusterIP Service, port 80 -> 8000
├── requirements.txt              # Python dependencies
├── .github/workflows/ci.yml      # GitHub Actions: install + pytest
├── PROBLEM.md · GROUP.md · STUDENT_HANDBOOK.md
└── README.md
```

---

## 🌐 API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness and readiness check, returns `{"status": "ok"}` |
| `POST` | `/predict` | Predict daily `energy_kwh` from the eight input fields |
| `GET` | `/docs` | Auto-generated interactive API documentation (FastAPI) |

### ✅ Validation Rules

The request body must contain **exactly** the eight fields above. These rules are enforced by the Pydantic schema, so invalid requests never reach the model:

| Rule | Behaviour |
|---|---|
| `panel_area_m2` above 100 | Rejected with **422** (physically impossible for the cooperative) |
| `dust_days` below 0 | Rejected with **422** (always a typing mistake) |
| Any extra or unknown field | Rejected with **422** |
| `roof_type` casing or spaces | Trimmed and lower-cased automatically |

---

## ☁️ Deployment

### 🐳 Docker
```bash
docker build -t mp282-api:1.0 .
docker run -p 8000:8000 mp282-api:1.0
```

### ☸️ Kubernetes
```bash
kubectl apply -f k8s/
```

| Setting | Value |
|---|---|
| Deployment | `mp282-api` |
| Service | `mp282-svc` (ClusterIP) |
| Replicas | 3 |
| Image | `mp282-api:1.0` |
| Container port / Service port | `8000` / `80` |
| Readiness probe | `/health`, initial delay 5 s |
| Liveness probe | `/health`, initial delay 20 s (waits longer than readiness) |

### 🔁 Continuous Integration
The GitHub Actions workflow runs on every push and pull request: it checks out the code, sets up Python 3.12, installs `requirements.txt` and runs the full pytest suite.

---

## 🧪 Testing

Eight automated tests run in CI.

| Group | What is verified |
|---|---|
| API (5) | `/health` returns ok; valid request returns a float; area above 100 gives 422; negative dust days gives 422; extra field gives 422 |
| Preprocessing (3) | Leakage column removed; roof spellings standardised; `-1` cloud cover becomes missing |

---

## 👥 Team

**Faculty:** Avantika Saklani · **Batch:** 88

| Member | Enrolment No. | Role |
|---|---|---|
| Vedikavyas | S24CSEU2341 | Data Lead: data checks, DVC, cleaning, `findings.yaml` |
| Aryan Sachan | S24CSEU2352 | Model Lead: training, MLflow, model selection, retraining |
| Aadarsh Dangi | S24CSEU2332 | Service Lead: FastAPI, validation, Docker, API tests |
| Apoorv Verma | S24CSEU2350 | Ops Lead: CI, Kubernetes, logging, monitoring |
| Mansi Tripathi | S24CSEU0255 | Testing & CI Lead: pytest, GitHub Actions, documentation |

---

## ⚠️ Known Limitations

- Evaluation of v2 uses only 90 rows during an abrupt data shift, so the 61.7% gain should not be expected under normal conditions
- Tree-based models cannot extrapolate beyond the range seen in training, such as panel areas well above those in the data
- PSI monitoring is run manually; no scheduled job or alert triggers retraining
- The cause of the high New Colony error has been recorded but not yet investigated
- DVC pulls and the CI run depend on the remote and GitHub settings, which are not part of this repository snapshot

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| Data & ML | pandas, scikit-learn (Gradient Boosting, Random Forest) |
| Experiment Tracking | MLflow with SQLite backend and model registry |
| API | FastAPI, Pydantic, Uvicorn |
| Model Persistence | joblib |
| Testing | pytest, FastAPI TestClient, httpx |
| Containerisation | Docker |
| Orchestration | Kubernetes |
| CI | GitHub Actions |
| Data Versioning | DVC |
| Version Control | Git + GitHub |

---

## 📄 About

This is a course project for **SCSE3040 MLOps**. The client, data and cooperative are simulated, and the model is for learning purposes only, not for real energy-planning or billing decisions.

---

<div align="center">

Made with ☀️ by **Group G058**: Vedikavyas · Aryan Sachan · Aadarsh Dangi · Apoorv Verma · Mansi Tripathi

*If this project helped you, please consider giving it a ⭐ on GitHub!*

</div>
