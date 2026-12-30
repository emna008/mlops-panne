import os
import joblib
import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.sklearn.load_model("models:/panne-model@champion")
os.makedirs("api/model", exist_ok=True)
joblib.dump(model, "api/model/model.joblib")
print("Champion exporte")