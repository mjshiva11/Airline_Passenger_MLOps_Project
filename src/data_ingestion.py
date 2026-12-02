from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "airline_passenger_satisfaction.csv"
INGESTED_PATH = ROOT / "data" / "ingested" / "airline_passenger_satisfaction.csv"

REQUIRED_COLUMNS = [
    "ID", "Gender", "Age", "Customer Type", "Type of Travel", "Class",
    "Flight Distance", "Departure Delay", "Arrival Delay",
    "Departure and Arrival Time Convenience", "Ease of Online Booking",
    "Check-in Service", "Online Boarding", "Gate Location", "On-board Service",
    "Seat Comfort", "Leg Room Service", "Cleanliness", "Food and Drink",
    "In-flight Service", "In-flight Wifi Service", "In-flight Entertainment",
    "Baggage Handling", "Satisfaction"
]

def ingest_data():
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {RAW_PATH}. Place the supplied CSV in data/raw "
            "and rename it airline_passenger_satisfaction.csv."
        )
    df = pd.read_csv(RAW_PATH)
    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    INGESTED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(INGESTED_PATH, index=False)
    print(f"Ingested {df.shape[0]:,} rows and {df.shape[1]} columns -> {INGESTED_PATH}")
    print("Target distribution:\n", df["Satisfaction"].value_counts())
    return df

if __name__ == "__main__":
    ingest_data()
