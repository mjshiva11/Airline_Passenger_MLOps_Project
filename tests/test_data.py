import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def test_raw_dataset_exists():
    assert (ROOT / "data" / "raw" / "airline_passenger_satisfaction.csv").exists()

def test_dataset_schema():
    df = pd.read_csv(ROOT / "data" / "raw" / "airline_passenger_satisfaction.csv", nrows=5)
    assert "Satisfaction" in df.columns
    assert "ID" in df.columns
    assert len(df.columns) == 24
