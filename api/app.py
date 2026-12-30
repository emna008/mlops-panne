from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="API Panne Machine")
model = joblib.load(Path(__file__).parent / "model" / "model.joblib")
CODES = {"L": 0, "M": 1, "H": 2}


class Mesure(BaseModel):
    type: Literal["L", "M", "H"]
    temp_air: float = Field(gt=0)
    temp_process: float = Field(gt=0)
    vitesse: float = Field(gt=0)
    couple: float = Field(ge=0)
    usure: float = Field(ge=0)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(mesure: Mesure):
    ligne = pd.DataFrame([mesure.model_dump()])
    ligne["type"] = ligne["type"].map(CODES)
    ligne = ligne[list(model.feature_names_in_)]
    panne = int(model.predict(ligne)[0])
    message = "Risque de panne" if panne == 1 else "Fonctionnement normal"
    return {"panne": panne, "message": message}