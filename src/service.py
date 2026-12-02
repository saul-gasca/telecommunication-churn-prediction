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


    @bentoml.api
    def predict_batch(self, customers: list[dict[str, float]]) -> list[dict]:
        if not customers:
            raise InvalidArgument("Provide at least one customer.")

        expected_features = self.model.feature_names_in_
        expected_names = set(expected_features)

        for position, customer in enumerate(customers, start=1):
            if set(customer) != expected_names:
                raise InvalidArgument(f"Customer {position} has invalid feature names.")

        batch = pd.DataFrame(customers, columns=expected_features)
        probabilities = self.model.predict_proba(batch)[:, 1]

        return [
            {
                "churn_probability": float(probability),
                "churn_prediction": int(probability >= self.threshold),
            }
            for probability in probabilities
        ]