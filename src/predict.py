import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "virtual_sensor.joblib"
RANGES_PATH = BASE_DIR / "models" / "sensor_ranges.csv"

# Load trained model and training ranges
model = joblib.load(MODEL_PATH)

sensor_ranges = pd.read_csv(RANGES_PATH, index_col=0)

FEATURES = [
    "Temperature",
    "Vibration",
    "Flow",
    "Power"
]


# Single prediction
def predict_pressure(temperature, vibration, flow, power):

    input_data = pd.DataFrame({
        "Temperature": [temperature],
        "Vibration": [vibration],
        "Flow": [flow],
        "Power": [power]
    }, dtype=float)

    if not np.isfinite(input_data.to_numpy()).all():
        raise ValueError("Please enter valid numeric readings.")

    warnings = []

    for sensor in FEATURES:

        value = input_data[sensor].iloc[0]

        minimum = sensor_ranges.loc[sensor, "Minimum"]
        maximum = sensor_ranges.loc[sensor, "Maximum"]

        if not minimum <= value <= maximum:

            warnings.append(
                f"{sensor}: outside training range "
                f"({minimum:.4f} to {maximum:.4f})"
            )

    prediction = model.predict(input_data)

    return float(prediction[0]), warnings


# Batch prediction
def predict_batch(data):

    for column in FEATURES:

        if column not in data.columns:
            raise ValueError(f"Missing column: {column}")

    features = data[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    if features.empty:
        raise ValueError("The CSV file is empty.")

    if not np.isfinite(features.to_numpy()).all():
        raise ValueError(
            "CSV contains missing or invalid numeric values."
        )

    results = data.copy()

    results["Predicted_Pressure"] = model.predict(features)

    outside_range = (
        (features < sensor_ranges["Minimum"]) |
        (features > sensor_ranges["Maximum"])
    ).any(axis=1)

    results["Range_Status"] = np.where(
        outside_range,
        "Outside training range",
        "Within training ranges"
    )

    return results