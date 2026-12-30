from fastapi.testclient import TestClient

from api.app import app

client = TestClient(app)

NORMALE = {"type": "M", "temp_air": 300, "temp_process": 310,
           "vitesse": 1500, "couple": 40, "usure": 50}
A_RISQUE = {"type": "L", "temp_air": 300, "temp_process": 310,
            "vitesse": 1350, "couple": 70, "usure": 220}


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_machine_normale():
    assert client.post("/predict", json=NORMALE).json()["panne"] == 0


def test_machine_a_risque():
    assert client.post("/predict", json=A_RISQUE).json()["panne"] == 1


def test_donnee_invalide():
    reponse = client.post("/predict", json=dict(NORMALE, couple="abc"))
    assert reponse.status_code == 422