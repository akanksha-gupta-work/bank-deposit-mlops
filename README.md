# Bank Term Deposit Prediction: End-to-End MLOps

[![API tests](https://github.com/akanksha-gupta-work/bank-deposit-mlops/actions/workflows/test.yml/badge.svg)](https://github.com/akanksha-gupta-work/bank-deposit-mlops/actions/workflows/test.yml)

**Live demo: [bank-deposit-mlops.vercel.app](https://bank-deposit-mlops.vercel.app)** · [API documentation](https://bank-deposit-mlops.vercel.app/docs)

A bank calls customers to sell term deposits, but only about 11% say yes. This project predicts which customers are most likely to subscribe, so the bank can call them first. It covers the full path from data exploration to a tested, containerised and deployed API.

## Results

| | |
|---|---|
| Model | Random forest, chosen from 3 models with 5-fold cross-validation |
| Test ROC-AUC | 0.773 |
| Test PR-AUC | 0.428 (a random model would score about 0.11) |
| Recall at the chosen threshold | 0.611: finds 55 of the 90 subscribers in the test set |
| Precision at the chosen threshold | 0.369: about 1 in 3 calls succeeds, against 1 in 9 when calling at random |

## How it works

```mermaid
flowchart LR
    A[Notebook: EDA and training] --> B[MLflow: tracking and registry]
    B --> C[scikit-learn pipeline]
    C --> D[FastAPI]
    D --> E[Docker image]
    E --> F[Local Kubernetes with kind]
    D --> G[Vercel live demo]
```

| Step | Tools |
|---|---|
| Data and model | pandas, scikit-learn |
| Experiment tracking and model registry | MLflow |
| API and input validation | FastAPI, Pydantic |
| Container and orchestration | Docker, Kubernetes (kind, on a laptop) |
| Tests and CI | pytest, GitHub Actions |
| Drift monitoring | Evidently |
| Live demo | Vercel |

## Key decisions

- **No data leakage.** `duration` (the call length) is dropped, because it is only known after the call ends.
- **"unknown" is kept as its own category.** It carries signal: customers with an unknown `default` value subscribe at 6.1%, against 12.1% for "no".
- **`pdays` = 999 is not treated as a number.** It means "not contacted before", so it becomes -1 plus a flag column.
- **One pipeline for preprocessing and model.** The API applies exactly the same steps as training.
- **The threshold is based on business cost.** I assumed that missing a subscriber costs 10 times as much as a wasted call. The lowest total cost on out-of-fold training predictions is at 0.45.

![Business cost by decision threshold, lowest at 0.45](images/threshold_cost.png)

### Model comparison (5-fold cross-validation)

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **Random forest** | **0.781** | **0.453** | **0.398** | 0.596 | **0.476** |
| Logistic regression | 0.766 | 0.430 | 0.321 | **0.615** | 0.421 |
| Hist gradient boosting | 0.759 | 0.425 | 0.345 | 0.554 | 0.425 |

## Run it yourself

### Python

```
pip install -r requirements.txt
uvicorn app:app --port 8000
```

Open http://127.0.0.1:8000 for the form or http://127.0.0.1:8000/docs for the API. The model was trained on Python 3.11.

### Docker

```
docker build -t bank-api:1.0 .
docker run -d --name bank-api -p 8000:8000 bank-api:1.0
```

The image uses `python:3.11-slim` and runs as a non-root user.

### Kubernetes (kind)

```
kind create cluster --config kind-config.yaml
kind load docker-image bank-api:1.0 --name bank-cluster
kubectl apply -f configmap.yaml -f deployment.yaml -f service.yaml
```

The API is then at http://localhost:30080. The deployment has 2 replicas with readiness and liveness probes, and the threshold comes from a ConfigMap, so it can change without rebuilding the image. When I deleted a pod, Kubernetes replaced it within seconds:

![Terminal: a pod is deleted and Kubernetes starts a replacement](images/kubernetes_self_healing.png)

### Call the API

```
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "@one_customer.json"
```

```json
{"probability_yes": 0.3957, "decision": "no", "threshold": 0.45}
```

On Windows PowerShell, use `curl.exe`. Invalid input, such as an unknown job or a missing field, returns status 422.

## Tests and consistency

- `python -m pytest -v tests/` checks the health endpoint, a known prediction and the rejection of bad input. GitHub Actions runs the tests on every push (they also need `pytest` and `httpx`).
- Five sample customers got identical scores from the notebook, the Docker container and the Kubernetes service. They are in `sample_request.json` and `sample_response.json`.

## Data drift

`drift_report.py` compares the training and test data with Evidently. Only 1 of 19 columns drifted (`cons.conf.idx`), so no dataset drift was detected.

![Evidently summary: 1 of 19 columns drifted, dataset drift not detected](images/drift_summary.png)

The script reads two CSV files that the notebook exports. It needs its own environment with pandas below 3.

## Limitations

- The data has only 4,119 rows from one bank's past campaigns, so the model would need retraining and monitoring before real use.
- The scores rank customers. They are not calibrated probabilities, because the model was trained with balanced class weights.
- The 10 to 1 cost ratio is an assumption. A real bank should use its own costs.

## Files

| File | Purpose |
|---|---|
| `explore.ipynb` | EDA, training, MLflow logging, evaluation, threshold choice |
| `app.py`, `home.html` | API and home page |
| `model.joblib`, `model_metadata.json` | Trained pipeline and its threshold |
| `Dockerfile` | Container image |
| `kind-config.yaml`, `configmap.yaml`, `deployment.yaml`, `service.yaml` | Kubernetes setup |
| `tests/`, `.github/workflows/test.yml` | Tests and CI |
| `drift_report.py` | Drift report |

## Credits

Data: [Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing), UCI Machine Learning Repository (Moro, Cortez and Rita). I used Claude (Anthropic) to help write and debug the code and documentation, and I ran and checked every step myself.
