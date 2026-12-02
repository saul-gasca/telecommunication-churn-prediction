import bentoml
import bentoml.sklearn
import pandas as pd

MODEL_TAG = "churn_random_forest:n45uilpkekcrmacq"

@bentoml.service
class ChurnService:
    def __init__(self):
        saved_model = bentoml.sklearn.get(MODEL_TAG)
        self.model = bentoml.sklearn.load_model(saved_model)
        self.threshold = saved_model.info.metadata["threshold"]

    @bentoml.api
    def predict(self,features: dict[str,float]) -> dict:
        customer = pd.DataFrame([features])
        customer = customer.loc[:, self.model.feature_names_in_]

        probability = float(self.model.predict_proba(customer)[0,1])

        return {
            "churn_probability": probability,
            "churn_prediction": int(probability >= self.threshold),
        }