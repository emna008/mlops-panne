import os

import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data.preparation import charger

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
mlflow.set_experiment("panne-machine")

X, y = charger()
# stratify=y : même proportion de pannes dans train et test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

essais = {
    "logistique": make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced")),
    "foret-5": RandomForestClassifier(
        n_estimators=100, max_depth=5, random_state=42),
    "foret-10-equilibree": RandomForestClassifier(
        n_estimators=100, max_depth=10, class_weight="balanced", random_state=42),
}

for nom, model in essais.items():
    with mlflow.start_run(run_name=nom):
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        mlflow.log_param("modele", nom)
        mlflow.log_params({k: str(v)[:200] for k, v in model.get_params(deep=False).items()})
        scores = {
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
        }
        mlflow.log_metrics(scores)
        mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")
        print(nom, {k: round(v, 3) for k, v in scores.items()})