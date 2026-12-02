from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "ingested" / "airline_passenger_satisfaction.csv"
TRAIN = ROOT / "data" / "processed" / "train.csv"
TEST = ROOT / "data" / "processed" / "test.csv"

def preprocess_data():
    if not INPUT.exists():
        raise FileNotFoundError("Run: python src/data_ingestion.py")
    df = pd.read_csv(INPUT)
    df = df.drop_duplicates().copy()
    df = df.dropna(subset=["Satisfaction"])
    # ID is retained in source data for traceability but excluded later from model features.
    train, test = train_test_split(
        df, test_size=0.20, random_state=42, stratify=df["Satisfaction"]
    )
    TRAIN.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN, index=False)
    test.to_csv(TEST, index=False)
    print(f"Train: {train.shape}; Test: {test.shape}")
    print("Stratified target proportions preserved.")
    return train, test

if __name__ == "__main__":
    preprocess_data()
