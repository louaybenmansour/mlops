import os
from pathlib import Path
from typing import Literal

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel


app = FastAPI(title="API Churn")
mlflow.set_tracking_uri("sqlite:///mlflow.db")

project_root = Path(__file__).resolve().parent
model_uri = os.getenv("MODEL_URI", "models:/churn-model@champion")
if "://" not in model_uri and not Path(model_uri).is_absolute():
    model_uri = str(project_root / model_uri)

try:
    model = mlflow.sklearn.load_model(model_uri)
except Exception as exc:
    raise RuntimeError(
        f"Impossible de charger le modèle depuis '{model_uri}'. "
        "Définissez MODEL_URI vers un modèle exporté ou exécutez "
        "train_mlflow.py puis register_model.py."
    ) from exc


class Client(BaseModel):
    age: int
    salaire: float
    abonnement: Literal["Basique", "Standard", "Premium"]
    anciennete: float
    consommation: float


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ko"}


@app.post("/predict")
def predict(client: Client) -> dict[str, int | str]:
    mapping = {"Basique": 0, "Standard": 1, "Premium": 2}

    data = pd.DataFrame(
        [
            {
                "age": client.age,
                "salaire": client.salaire,
                "abonnement": mapping[client.abonnement],
                "anciennete": client.anciennete,
                "consommation": client.consommation,
            }
        ]
    )
    data = data[list(model.feature_names_in_)]
    prediction = int(model.predict(data)[0])

    return {
        "churn": prediction,
        "message": "Le client va partir" if prediction == 1 else "Le client reste",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
