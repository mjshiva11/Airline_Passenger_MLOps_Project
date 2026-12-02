from pathlib import Path
import json
import joblib
import pandas as pd
from scipy.stats import randint
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from src.feature_engineering import build_preprocessor, get_xy

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "processed" / "train.csv"
MODEL_PATH = ROOT / "models" / "model.pkl"
REPORTS = ROOT / "reports"

def optimize_model():
    train = pd.read_csv(TRAIN)
    X, y = get_xy(train)
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", RandomForestClassifier(
            class_weight="balanced_subsample", random_state=42, n_jobs=-1
        ))
    ])
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions={
            "model__n_estimators": randint(150, 351),
            "model__max_depth": [None, 12, 18, 24, 30],
            "model__min_samples_split": randint(2, 12),
            "model__min_samples_leaf": randint(1, 6),
            "model__max_features": ["sqrt", "log2"]
        },
        n_iter=6, scoring="f1", cv=3, random_state=42,
        n_jobs=1, verbose=1, refit=True
    )
    search.fit(X, y)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    joblib.dump(search.best_estimator_, MODEL_PATH)
    result = {
        "best_cv_f1": float(search.best_score_),
        "best_parameters": search.best_params_
    }
    (REPORTS / "optimization_results.json").write_text(json.dumps(result, indent=2))
    # Random Forest impurity-based importance for a first feature-selection review.
    best_pipeline = search.best_estimator_
    feature_names = best_pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = best_pipeline.named_steps["model"].feature_importances_
    importance_df = pd.DataFrame({
        "feature": feature_names, "importance": importances
    }).sort_values("importance", ascending=False)
    importance_df.to_csv(REPORTS / "feature_importance.csv", index=False)
    print(json.dumps(result, indent=2))
    print("Optimized model saved to", MODEL_PATH)

if __name__ == "__main__":
    optimize_model()
