import os

import mlflow
from mlflow import MlflowClient

tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
mlflow.set_tracking_uri(tracking_uri)
client = MlflowClient()

experiment = client.get_experiment_by_name("panne-machine")
if experiment is None:
    raise SystemExit(
        f"Experiment 'panne-machine' introuvable dans {tracking_uri}. "
        "Lancez d'abord `python training/train_mlflow.py` depuis la racine du projet."
    )

runs = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["metrics.f1 DESC"],
)
if runs.empty:
    raise SystemExit(
        f"Aucun run dans l'expérience 'panne-machine' ({tracking_uri}). "
        "Lancez d'abord `python training/train_mlflow.py` depuis la racine du projet."
    )

best = runs.iloc[0]
result = mlflow.register_model(f"runs:/{best['run_id']}/model", "panne-model")
client.set_registered_model_alias("panne-model", "champion", result.version)
print(best["tags.mlflow.runName"], "-> version", result.version)