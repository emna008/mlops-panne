import os
import joblib
from sklearn.ensemble import RandomForestClassifier

from data.preparation import charger

X, y = charger()
model = RandomForestClassifier(
    n_estimators=100, max_depth=10, class_weight="balanced", random_state=42)
model.fit(X, y)
os.makedirs("api/model", exist_ok=True)
joblib.dump(model, "api/model/model.joblib")
print("Modele entraine")