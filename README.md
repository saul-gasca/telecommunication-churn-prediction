# Telecommunications Churn Prediction

This project predicts which telecom customers are likely to leave so a retention team can decide whom to contact. It compares Random Forest, LightGBM, and XGBoost, tracks experiments with MLflow, and serves the selected model through BentoML. GitHub Actions builds, tests, and publishes the Docker image. Apache Airflow runs batch inference in a local Docker environment.

## Data Preparation

- Converted `totalcharges` to a numeric column, encoded binary fields as `0` or `1`, and applied one-hot encoding to categorical features.
- Consolidated repeated indicators for customers without internet service. Verified that `no_phone_service` was the exact complement of `phoneservice` and kept one of the two.
- Used the Variance Inflation Factor (VIF) to inspect linear redundancy between input features.
- Used a stratified 80/20 split with `random_state=42` to compare model configurations while preserving the approximate churn rate in each split.

## Model Selection

**Random Forest with 300 trees** achieved the highest recall for the positive class (`churn = 1`) among the configurations tested at a decision threshold of `0.30`.

Recall was the primary metric because the project assumes that missing a retention opportunity costs more than contacting a customer who would have stayed. Precision and F1 helped quantify that trade-off.

| Model | Trees | Churn Recall | Churn Precision | Churn F1 |
| --- | ---: | ---: | ---: | ---: |
| **Random Forest** | **300** | **0.861** | 0.481 | 0.617 |
| LightGBM | 350 | 0.842 | 0.487 | 0.617 |
| LightGBM | 450 | 0.832 | 0.498 | **0.623** |
| XGBoost | 300 | 0.738 | **0.538** | 0.622 |

Random Forest detected **322 of 374 customers who churned** and missed **52**. It detected 11 more churn cases than LightGBM with 450 trees, which had the highest F1. About 48% of the customers flagged by Random Forest actually churned.

These metrics were used for model selection. An independent test set would be needed to estimate final performance.

## Model Serving with BentoML

The [BentoML service](src/service.py) loads a versioned Random Forest model and reads the `0.30` threshold from its metadata. It predicts class `1` when the estimated churn probability is at least `0.30`.

| Endpoint | Input | Output |
| --- | --- | --- |
| `POST /predict` | One customer under `features` | Churn probability and predicted class |
| `POST /predict_batch` | A list of customers under `customers` | One prediction per customer, in input order |

Both endpoints expect the **23 numeric features used during training**. The batch endpoint processes multiple customer rows in one call to `predict_proba()`. See the [example request](examples/churn_request.json) for the expected feature names.

### Run with Docker

Copy the image reference from **Packages** on GitHub. Replace `OWNER` with the lowercase package owner and `COMMIT_SHA` with the published image tag.

```bash
docker pull ghcr.io/OWNER/telecommunication-churn-prediction:COMMIT_SHA
docker run --rm -p 127.0.0.1:3001:3000 ghcr.io/OWNER/telecommunication-churn-prediction:COMMIT_SHA
```

Open [Swagger UI](http://localhost:3001) and send the example JSON to `POST /predict`.

To build locally, download `churn_random_forest-n45uilpkekcrmacq.bentomodel` from the GitHub release tagged `model-n45uilpkekcrmacq`. Import it using its absolute path, then run these commands from the repository root:

```bash
bentoml models import "/absolute/path/to/churn_random_forest-n45uilpkekcrmacq.bentomodel"
bentoml build
bentoml containerize churn_service:latest
```

The [Bento configuration](bentofile.yaml) specifies the service, model version, and runtime dependencies.

## CI/CD with GitHub Actions

On a push to `main`, the [GitHub Actions workflow](.github/workflows/build-bento.yml):

1. Downloads the trained model from the GitHub release and imports it into the runner's BentoML model store.
2. Builds the Bento package and its Docker image.
3. Starts the container and verifies that `POST /predict` returns the expected class for a sample customer.
4. Publishes the image that passed the check to GitHub Container Registry (GHCR), tagged with the commit SHA.

The workflow automates image delivery. Deployment to a running environment is a separate step. The batch endpoint was verified separately through the local Airflow DAG.

## Batch Inference with Apache Airflow

The `churn_batch_inference` DAG was verified with Airflow 3.2.0 and BentoML running on the same Docker network. The Airflow worker sends requests to `http://churn-bento:3000/predict_batch`.

1. Place `churn_batch_input.csv` in the Airflow installation's mounted `dags/data/` folder. Each row needs a `customer_id` and the 23 model features.
2. Trigger `churn_batch_inference` from the Airflow UI.
3. Open `dags/data/churn_batch_predictions.csv` after the task reports `Success`.

The DAG sends the model features to BentoML and uses `customer_id` to associate each result with its input row. It uses `schedule=None` for manual runs and replaces the output CSV on each successful run.

The two-customer demo reproduced the predictions from the direct batch API call:

| Customer ID | Churn Probability | Predicted Class |
| --- | ---: | ---: |
| `demo-001` | 0.00 | 0 |
| `demo-002` | 0.88 | 1 |

## Tech Stack

Python, pandas, scikit-learn, LightGBM, XGBoost, MLflow, BentoML, Docker, GitHub Actions, GitHub Container Registry, and Apache Airflow.
