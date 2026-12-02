from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from src.feature_engineering import get_xy

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "data" / "processed" / "test.csv"
MODEL = ROOT / "models" / "model.pkl"
REPORTS = ROOT / "reports"

def evaluate():
    if not MODEL.exists():
        raise FileNotFoundError("Train a model first: python src/model_building.py")
    test = pd.read_csv(TEST)
    X_test, y_test = get_xy(test)
    model = joblib.load(MODEL)
    pred = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "classification_report": classification_report(
            y_test, pred, target_names=["Neutral or Dissatisfied", "Satisfied"], output_dict=True, zero_division=0
        )
    }
    if probabilities is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_test, probabilities))
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame([{
        k: v for k, v in metrics.items() if isinstance(v, (int, float))
    }]).to_csv(REPORTS / "test_metrics.csv", index=False)
    print(json.dumps({k: v for k, v in metrics.items() if k != "classification_report"}, indent=2))
    print("\nClassification report:\n", classification_report(y_test, pred, target_names=["Neutral or Dissatisfied", "Satisfied"]))
    return metrics

if __name__ == "__main__":
    evaluate()
