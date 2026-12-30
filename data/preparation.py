import pandas as pd

NOMS = {
    "Type": "type",
    "Air temperature [K]": "temp_air",
    "Process temperature [K]": "temp_process",
    "Rotational speed [rpm]": "vitesse",
    "Torque [Nm]": "couple",
    "Tool wear [min]": "usure",
    "Machine failure": "panne",
}


def charger():
    df = pd.read_csv("data/machines.csv").rename(columns=NOMS)
    df["type"] = df["type"].map({"L": 0, "M": 1, "H": 2})
    X = df[["type", "temp_air", "temp_process", "vitesse", "couple", "usure"]]
    y = df["panne"]
    return X, y