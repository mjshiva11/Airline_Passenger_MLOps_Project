from pathlib import Path
import json, time
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import cross_val_score
from src.feature_engineering import build_preprocessor, get_xy

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "processed" / "train.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

def train_models():
    train = pd.read_csv(TRAIN)
    X_train, y_train = get_xy(train)
    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1200, class_weight="balanced"),
        "DecisionTree": DecisionTreeClassifier(max_depth=18, min_samples_leaf=5, class_weight="balanced", random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=250, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=-1, random_state=42),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, max_leaf_nodes=31, random_state=42)
    }
    rows, fitted = [], {}
    for name, estimator in candidates.items():
        pipeline = Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])
        start = time.time()
        pipeline.fit(X_train, y_train)
        elapsed = time.time() - start
        pred = pipeline.predict(X_train)
        cv = cross_val_score(pipeline, X_train, y_train, cv=3, scoring="f1", n_jobs=1)
        rows.append({
            "model": name, "train_accuracy": accuracy_score(y_train, pred),
            "train_f1": f1_score(y_train, pred),
            "cv_f1_mean": cv.mean(), "cv_f1_std": cv.std(),
            "training_seconds": round(elapsed, 2)
        })
        fitted[name] = pipeline
        print(f"{name}: CV F1={cv.mean():.4f}, training={elapsed:.1f}s")
    results = pd.DataFrame(rows).sort_values("cv_f1_mean", ascending=False)
    winner = results.iloc[0]["model"]
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    joblib.dump(fitted[winner], MODEL_DIR / "model.pkl")
    results.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    (REPORT_DIR / "model_selection.json").write_text(json.dumps({
        "selected_model": winner,
        "selection_metric": "3-fold cross-validation F1",
        "selection_score": float(results.iloc[0]["cv_f1_mean"])
    }, indent=2))
    print("\nModel comparison:\n", results.to_string(index=False))
    print(f"\nSelected model: {winner}")
    return winner

if __name__ == "__main__":
    train_models()
