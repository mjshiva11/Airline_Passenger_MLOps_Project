# Airline Passenger Satisfaction Prediction – End-to-End MLOps

## 1. Problem statement
Predict whether an airline passenger is **Satisfied** or **Neutral or Dissatisfied** using passenger details, travel information, delay information and service ratings.

## 2. Dataset
Place the supplied CSV at `data/raw/airline_passenger_satisfaction.csv`.
The source dataset contains 129,880 records and 24 columns. `Satisfaction` is the target. `ID` is excluded from model inputs.

## 3. Project structure
```text
Airline_Passenger_MLOps_Project/
├── .github/workflows/main.yaml
├── data/
│   ├── raw/
│   ├── ingested/
│   ├── processed/
│   └── monitoring/
├── experiments/
├── models/
├── reports/
├── src/
│   ├── data_ingestion.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_building.py
│   ├── model_evaluation.py
│   └── monitor_drift.py
├── tests/
├── app.py
├── Dockerfile
├── dvc.yaml
├── params.yaml
├── requirements.txt
└── README.md
```

## 4. VS Code setup (Windows)
1. Install Python 3.11 and VS Code.
2. Extract this project ZIP.
3. Copy your CSV into `data/raw/` and rename it exactly `airline_passenger_satisfaction.csv`.
4. Open the extracted project folder in VS Code.
5. Open Terminal → New Terminal and run:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate again. Alternatively use Command Prompt: `.venv\Scripts\activate.bat`.

## 5. Run the project in sequence
Run each command from the project root:

```powershell
python -m src.data_ingestion
python -m src.data_preprocessing
python -m src.eda
python -m src.feature_engineering
python -m src.model_building
python -m src.model_evaluation
```

Generated outputs:
- `data/ingested/` – validated copy of source data
- `data/processed/` – stratified train/test data
- `models/model.pkl` – selected fitted preprocessing + model pipeline
- `reports/model_comparison.csv` – cross-validation comparison
- `reports/metrics.json` and `reports/test_metrics.csv` – held-out test metrics

### Sprint 3 – optimization (optional, takes longer)

After comparing Sprint 2 models, run the tuning script to tune a Random Forest with 3-fold CV. It replaces `models/model.pkl` with the tuned pipeline:

```powershell
python -m src.model_optimization
python -m src.model_evaluation
```

## 6. Launch Streamlit
```powershell
streamlit run app.py
```
Open the local URL printed in the terminal (normally `http://localhost:8501`).

## 7. Monitoring
Make several predictions in the Streamlit app, then run:
```powershell
python -m src.monitor_drift
```
This compares selected numeric input distributions in prediction logs against the training baseline using the two-sample Kolmogorov–Smirnov test. A low p-value is a statistical drift signal, not proof of model failure.

## 8. Tests
```powershell
pytest tests/ -v
```

## 9. DVC pipeline (optional after the basic workflow works)
Install dependencies, initialize DVC and reproduce:
```powershell
dvc init
dvc repro
dvc metrics show
```
To use remote data versioning, configure your own remote storage before `dvc push`.

## 10. Docker (optional)
```powershell
docker build -t airline-satisfaction-app .
docker run --rm -p 8501:8501 airline-satisfaction-app
```

## 11. Sprint mapping
- Sprint 1: ingestion, inspection, cleaning, EDA plots/summary in `reports/eda/`, encoding/scaling in a leakage-safe sklearn pipeline, stratified split. Review outliers using the generated distributions/boxplots before deciding treatment.
- Sprint 2: baseline Logistic Regression and comparison with Decision Tree, Random Forest and HistGradientBoosting; classification metrics and confusion matrix.
- Sprint 3: `src/model_optimization.py` performs RandomizedSearchCV tuning for Random Forest, saves the best pipeline and writes optimization results and `reports/feature_importance.csv` for feature-selection review. Compare its held-out test metrics against Sprint 2 before accepting it as final.
- Sprint 4: Streamlit prediction interface, prediction logging, drift report, GitHub Actions tests, Docker and DVC pipeline.

## Notes
- Model metrics are generated when you run the project; do not copy metrics from the reference Iris repository.
- The preprocessing object is fitted inside the sklearn Pipeline on training data only. The test set is not used to fit imputers, encoders or scalers.
- This starter provides a reproducible baseline MLOps scaffold. Add production secrets, a hosted DVC remote, MLflow tracking server and cloud deployment credentials only in your own environment.
