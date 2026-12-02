import csv
import json
from pathlib import Path
from urllib.request import Request, urlopen

from airflow.sdk import dag, task

DATA_DIR = Path("/opt/airflow/dags/data")
PREDICT_URL = "http://churn-bento:3000/predict_batch"


@dag(schedule=None, catchup=False)
def churn_batch_inference():
    @task
    def predict_customers():
        with (DATA_DIR / "churn_batch_input.csv").open(
            encoding="utf-8-sig", newline=""
        ) as file:
            rows = list(csv.DictReader(file))

        customers = [
            {key: float(value) for key, value in row.items() if key != "customer_id"}
            for row in rows
        ]

        request = Request(
            PREDICT_URL,
            data=json.dumps({"customers": customers}, allow_nan=False).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=30) as response:
            predictions = json.load(response)

        if len(predictions) != len(rows):
            raise ValueError("Prediction count does not match customer count.")

        with (DATA_DIR / "churn_batch_predictions.csv").open(
            "w", encoding="utf-8", newline=""
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["customer_id", "churn_probability", "churn_prediction"],
            )
            writer.writeheader()
            for row, prediction in zip(rows, predictions):
                writer.writerow({"customer_id": row["customer_id"], **prediction})

    predict_customers()


churn_batch_inference()