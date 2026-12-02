from pathlib import Path
import json
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "processed" / "train.csv"
SCHEMA = ROOT / "reports" / "feature_schema.json"

TARGET = "Satisfaction"
DROP_COLUMNS = ["ID", TARGET]
CATEGORICAL = ["Gender", "Customer Type", "Type of Travel", "Class"]
NUMERICAL = [
    "Age", "Flight Distance", "Departure Delay", "Arrival Delay",
    "Departure and Arrival Time Convenience", "Ease of Online Booking",
    "Check-in Service", "Online Boarding", "Gate Location", "On-board Service",
    "Seat Comfort", "Leg Room Service", "Cleanliness", "Food and Drink",
    "In-flight Service", "In-flight Wifi Service", "In-flight Entertainment",
    "Baggage Handling"
]

def build_preprocessor():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERICAL),
        ("categorical", categorical_pipeline, CATEGORICAL)
    ])

def get_xy(df):
    X = df.drop(columns=DROP_COLUMNS, errors="ignore")
    y = df[TARGET].map({"Neutral or Dissatisfied": 0, "Satisfied": 1})
    if y.isna().any():
        raise ValueError("Unexpected target labels found in Satisfaction.")
    return X, y.astype(int)

def save_schema():
    SCHEMA.parent.mkdir(parents=True, exist_ok=True)
    SCHEMA.write_text(json.dumps({
        "target": TARGET, "dropped": DROP_COLUMNS,
        "categorical": CATEGORICAL, "numerical": NUMERICAL,
        "class_mapping": {"Neutral or Dissatisfied": 0, "Satisfied": 1}
    }, indent=2))

if __name__ == "__main__":
    save_schema()
    print(f"Feature schema saved to {SCHEMA}")
