# Bank Term Deposit Prediction: End-to-End MLOps on a Laptop

AMPBA Batch 26, Term 2, CT1 MLOps Individual Assignment

## 1. Problem summary

A bank calls customers to sell term deposits. Calling everyone is costly, and only about 11% of customers say "yes". The goal is to predict which customers are most likely to subscribe, so the bank can call them first, cut wasted calls and raise its conversion rate.

The model is then put behind a REST API, packed into a Docker image, and deployed on a local Kubernetes cluster (kind). The same 5 test customers get the same predictions from the notebook, the Docker container and the Kubernetes Service.

## 2. Data

- File: `bank-additional.csv`, comma-separated, 4,119 rows and 21 columns. Target `y`: 10.95% "yes".
- **`duration` is dropped.** It is the length of the call, known only after the call ends, so using it would be data leakage.
- **"unknown" is kept as its own category.** It carries information. For example, 19.5% of `default` values are "unknown", and those customers subscribe at 6.1% against 12.1% for "no". Dropping these rows would lose data, and guessing a value would hide this signal.
- **`pdays` = 999** means "not contacted before" (96.1% of rows). It is turned into -1 plus a 0/1 flag column ("was never contacted"), so the model does not treat 999 as a real number of days.
- Train/test split: stratified 80/20 (3,295 / 824 rows), random seed 42.

## 3. Model and metrics

Preprocessing and model are in **one scikit-learn Pipeline**, so the API applies exactly the same steps as training (no training-serving skew):

- Numeric columns: `pdays` handled as above (`SimpleImputer(missing_values=999, fill_value=-1, add_indicator=True)`), then `StandardScaler`.
- Text columns: `OneHotEncoder(handle_unknown="ignore")`.

Three models were compared with 5-fold cross-validation on the training set. Every run is logged in MLflow (tracking URI `sqlite:///mlflow.db`, experiment `bank-term-deposit`).

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **Random forest (chosen)** | **0.781** | **0.453** | 0.398 | 0.596 | **0.476** |
| Logistic regression | 0.766 | 0.430 | 0.321 | 0.615 | 0.421 |
| Hist gradient boosting | 0.759 | 0.425 | 0.345 | 0.554 | 0.425 |

Chosen model: RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=5, class_weight="balanced").

**Held-out test set (824 customers):** ROC-AUC 0.773, PR-AUC 0.428.

| Threshold | Precision | Recall | F1 | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|
| 0.50 | 0.408 | 0.567 | 0.474 | 660 | 74 | 39 | 51 |
| **0.45 (chosen)** | 0.369 | 0.611 | 0.460 | 640 | 94 | 35 | 55 |

**Decision threshold = 0.45.** A wasted call (false positive) costs little: a few minutes of an agent's time. Missing a customer who would have said yes (false negative) loses a deposit, which is worth much more. I set the cost of a missed customer at 10 times the cost of a wasted call and picked the threshold that gives the lowest total cost (1 x FP + 10 x FN) on out-of-fold training predictions. 0.45 gave a cost of 1,773 against 1,787 at 0.5. On the test set the cost also falls, from 464 to 444: the bank makes 20 more calls but finds 4 more subscribers.

The final model is saved as `model.joblib`, with `model_metadata.json` (threshold and model details). **scikit-learn version: 1.9.1.**

## 4. Files

| File | What it is |
|---|---|
| `explore.ipynb` | EDA, preparation, training, MLflow logging, evaluation, threshold, consistency check |
| `model.joblib`, `model_metadata.json` | Saved pipeline and its metadata |
| `app.py` | FastAPI application |
| `requirements.txt` | Pinned libraries for the API |
| `Dockerfile`, `.dockerignore` | Docker image definition |
| `kind-config.yaml` | kind cluster with NodePort 30080 mapped to the laptop |
| `configmap.yaml`, `deployment.yaml`, `service.yaml` | Kubernetes files |
| `sample_request.json`, `sample_response.json` | 5 test customers and the responses |
| `one_customer.json` | One customer, used for the curl tests and the pytest test |
| `model_from_registry.joblib` | Model loaded back from the MLflow Model Registry (bonus) |
| `drift_report.py` | Evidently data drift script (bonus) |
| `drift_report.html` | Evidently drift report, train vs test (bonus) |
| `tests/test_api.py` | 3 pytest tests for the API (bonus) |
| `.github/workflows/test.yml` | GitHub Actions workflow that runs the tests, run locally with act (bonus) |

## 5. The API (`app.py`)

- `GET /health` returns `{"status": "ok"}`.
- `POST /predict` takes one customer (all input columns except `duration`) and returns `probability_yes`, `decision` ("yes" or "no") and the `threshold` used.
- A Pydantic model checks the input. A missing field, an unknown category (for example `job = "pilot"`) or an extra field is rejected with status **422**. Column names with dots, such as `emp.var.rate`, are accepted through field aliases.
- The threshold is read from the environment variable `THRESHOLD`. If it is not set, the value in `model_metadata.json` (0.45) is used.

## 6. How to run the API locally

From the project folder, with the conda environment active (Python 3.11):

```
conda activate mlops
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

Then open http://127.0.0.1:8000/docs to try the endpoints in the browser.

## 7. Docker commands

```
docker build -t bank-api:1.0 .
docker run -d --name bank-api -p 8000:8000 bank-api:1.0
docker ps
```

The Dockerfile follows lean-image practice: `python:3.11-slim` base image, `requirements.txt` copied and installed before the code, only `app.py`, `model.joblib` and `model_metadata.json` copied in, and the app runs as a non-root user (`appuser`). `.dockerignore` keeps out `mlruns`, `mlflow.db`, the CSV and the notebook.

Pinned versions in `requirements.txt`: fastapi 0.166.0, uvicorn 0.56.0, pydantic 2.14.4, scikit-learn 1.9.1 (same as training), pandas 3.1.2, numpy 2.4.6, scipy 1.17.1, joblib 1.6.0.

To stop and remove the container: `docker rm -f bank-api`

## 8. Kubernetes commands (kind)

```
kind create cluster --config kind-config.yaml
kind load docker-image bank-api:1.0 --name bank-cluster
kubectl get nodes

kubectl apply -f configmap.yaml
kubectl apply -f deployment.yaml
kubectl apply -f service.yaml

kubectl get pods
kubectl get svc
```

- `deployment.yaml`: 2 replicas, readinessProbe and livenessProbe on `/health`, `imagePullPolicy: Never` (the image is loaded into kind, not pulled from the internet). `THRESHOLD` comes from the ConfigMap `bank-api-config` (bonus task).
- `service.yaml`: a NodePort Service on port 30080 that forwards to port 8000 in the pods. `kind-config.yaml` maps 30080 to the laptop, so the API is at `localhost:30080`.

Self-healing test: delete one pod and Kubernetes starts a new one by itself.

```
kubectl delete pod <pod-name>
kubectl get pods
```

In my run, pod `bank-api-687b48dd95-bxqcx` was deleted and `bank-api-687b48dd95-zxvbk` replaced it within seconds.

To change the threshold without rebuilding: edit `configmap.yaml`, `kubectl apply -f configmap.yaml`, then `kubectl rollout restart deployment bank-api`.

To delete the cluster: `kind delete cluster --name bank-cluster`

## 9. How to test with curl

On Windows PowerShell, type `curl.exe` (plain `curl` is a different PowerShell command). Use port 8000 for Docker or local uvicorn, and 30080 for Kubernetes.

```
curl.exe localhost:8000/health
curl.exe -X POST localhost:8000/predict -H "Content-Type: application/json" -d "@one_customer.json"

curl.exe localhost:30080/health
curl.exe -X POST localhost:30080/predict -H "Content-Type: application/json" -d "@one_customer.json"
```

Expected answers: `{"status":"ok"}` and `{"probability_yes":0.3957,"decision":"no","threshold":0.45}`.

On macOS or Linux, use `curl` instead of `curl.exe`.

## 10. Inference and consistency check

The 5 customers in `sample_request.json` were scored in the notebook, in the Docker container and through the Kubernetes Service. All three gave identical results (saved in `sample_response.json`):

| Customer | Notebook | Docker | Kubernetes | Decision | Actual |
|---|---|---|---|---|---|
| 1 | 0.9637 | 0.9637 | 0.9637 | yes | yes |
| 2 | 0.9607 | 0.9607 | 0.9607 | yes | yes |
| 3 | 0.4510 | 0.4510 | 0.4510 | yes | no |
| 4 | 0.3090 | 0.3090 | 0.3090 | no | no |
| 5 | 0.1190 | 0.1190 | 0.1190 | no | no |

They match because the same `model.joblib` (one Pipeline with preprocessing inside) and the same scikit-learn version are used everywhere.

**Who should the bank call?** Customers 1 and 2 first: both said yes to a previous campaign, were contacted recently, use a mobile phone, and were contacted when interest rates (euribor) were low. Customer 3 is just above the threshold, so call them after 1 and 2 if agents have time. Customers 4 and 5 should not be called: never contacted before, landline phone, contacted in May with high interest rates, and already called several times in this campaign.

## 11. Bonus work

- **ConfigMap threshold (done):** the decision threshold is passed to the API through the `THRESHOLD` environment variable, set by a Kubernetes ConfigMap.
- **MLflow Model Registry (done):** the final run `final_random_forest` was registered as `bank-term-deposit-model`, Version 1, with the alias `champion` (MLflow 3.18.1). It was loaded back with `models:/bank-term-deposit-model@champion`. Its probabilities match `model.joblib` for all 5 sample customers, and it was exported to `model_from_registry.joblib`.
- **Evidently data drift report (done):** Evidently 0.7.23 compares the training data (3,295 rows, reference) with the test data (824 rows, current) on 19 columns. Result: **dataset drift is NOT detected** (threshold 0.5). Only 1 of 19 columns drifted (5.26%): `cons.conf.idx` (normed Wasserstein distance 0.102). So the test data looks like the data the model learned from.
- **GitHub Actions with act (done):** `.github/workflows/test.yml` ("API tests") runs on push. It uses ubuntu-latest and Python 3.11, installs `requirements.txt` plus pytest and httpx, and runs `python -m pytest -v tests/`. `tests/test_api.py` has 3 tests using FastAPI's TestClient: `/health` returns 200, `/predict` on `one_customer.json` returns 200 with probability 0.3957, and bad input returns 422. I ran the workflow on my laptop with act 0.2.99 (Docker, Medium image): **3 passed, Job succeeded**.

All four bonus items are done.

How to run the drift report: Evidently does not support pandas 3, so it runs in a separate conda environment called `drift` (with pandas below 3). The notebook exports `drift_reference_train.csv` and `drift_current_test.csv`, and the script reads them:

```
conda activate drift
python drift_report.py
```

It writes `drift_report.html`. Open it in a browser.

How to run the tests: run them directly with pytest, or run the whole GitHub Actions workflow locally with act (Docker Desktop must be running):

```
python -m pytest -v tests/
act push
```

## 12. AI tools used

- **Claude (Anthropic)** was used to help write and debug the code (notebook, `app.py`, Dockerfile, YAML files) and to explain error messages.
- I ran every command myself on my laptop and checked every output. I did not enter any personal data or passwords into the AI tool. I am responsible for everything I submit.
