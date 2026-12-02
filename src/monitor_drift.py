from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "data" / "processed" / "train.csv"
LOG = ROOT / "data" / "monitoring" / "inference_logs.csv"
REPORT = ROOT / "reports" / "drift_report.json"
NUMERIC = ["Age", "Flight Distance", "Departure Delay", "Arrival Delay", "Online Boarding", "Seat Comfort"]

def log_prediction(payload, prediction, probability=None):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    row = {k: payload.get(k) for k in NUMERIC}
    row.update({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "prediction": prediction, "satisfied_probability": probability
    })
    pd.DataFrame([row]).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)

def detect_drift():
    if not LOG.exists():
        raise FileNotFoundError("No inference logs yet. Make predictions in the app first.")
    baseline = pd.read_csv(BASELINE)
    current = pd.read_csv(LOG)
    results = {}
    drifted = []
    for col in NUMERIC:
        base = pd.to_numeric(baseline[col], errors="coerce").dropna()
        live = pd.to_numeric(current[col], errors="coerce").dropna()
        if len(live) < 2 or len(base) < 2:
            continue
        stat, pvalue = ks_2samp(base, live)
        results[col] = {"ks_statistic": float(stat), "p_value": float(pvalue), "drift_detected": bool(pvalue < 0.05)}
        if pvalue < 0.05:
            drifted.append(col)
    report = {"generated_at": datetime.now(timezone.utc).isoformat(),
              "rows_in_monitoring_log": len(current), "drifted_features": drifted, "features": results}
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report

if __name__ == "__main__":
    detect_drift()
