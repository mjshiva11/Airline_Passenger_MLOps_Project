"""Streamlit serving application for the Airline Passenger Satisfaction MLOps project."""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
from src.monitor_drift import LOG, BASELINE, detect_drift, log_prediction

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "model.pkl"
SELECTION_PATH = ROOT / "reports" / "model_selection.json"
METRICS_PATH = ROOT / "reports" / "metrics.json"
COMPARISON_PATH = ROOT / "reports" / "model_comparison.csv"

# Match the feature names and order used by src/feature_engineering.py.
FEATURES = [
    "Gender", "Age", "Customer Type", "Type of Travel", "Class",
    "Flight Distance", "Departure Delay", "Arrival Delay",
    "Departure and Arrival Time Convenience", "Ease of Online Booking",
    "Check-in Service", "Online Boarding", "Gate Location", "On-board Service",
    "Seat Comfort", "Leg Room Service", "Cleanliness", "Food and Drink",
    "In-flight Service", "In-flight Wifi Service", "In-flight Entertainment",
    "Baggage Handling",
]

st.set_page_config(page_title="Airline Passenger Satisfaction MLOps", page_icon="✈️", layout="wide")

@st.cache_resource
def load_champion_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None

@st.cache_data
def load_reports():
    selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8")) if SELECTION_PATH.exists() else None
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else None
    return selection, metrics

def read_logs():
    if not LOG.exists() or LOG.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(LOG)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()

model = load_champion_model()
selection, metrics = load_reports()
logs = read_logs()

with st.sidebar:
    st.title("✈️ Airline MLOps")
    st.caption("Passenger Satisfaction Prediction Portal")
    if selection:
        st.subheader("🏆 Active Champion")
        st.info(selection.get("selected_model", "Selected model"))
        if selection.get("selection_score") is not None:
            st.metric("Cross-validation F1", f"{selection['selection_score']:.4f}")
    elif model is not None:
        st.success("Trained pipeline loaded")
    else:
        st.warning("Model not found. Train the model first.")
    if metrics:
        st.subheader("Test Performance")
        a, b = st.columns(2)
        a.metric("Accuracy", f"{metrics.get('accuracy', 0):.1%}")
        b.metric("F1 score", f"{metrics.get('f1_score', 0):.4f}")
    st.divider()
    st.metric("Logged predictions", len(logs))
    st.caption("scikit-learn · Streamlit · KS drift monitoring")

tab_predict, tab_lineage, tab_drift = st.tabs([
    "✈️ Live Prediction", "📊 Model Lineage & Metrics", "🛡️ Data Drift Monitoring"
])

with tab_predict:
    st.header("Airline Passenger Satisfaction Prediction")
    st.write("Enter passenger, travel and service details to estimate passenger satisfaction.")
    if model is None:
        st.error(f"Model not found at `{MODEL_PATH}`. Run the training commands in README.md.")
        st.stop()

    with st.form("airline_prediction_form"):
        st.subheader("Passenger and Travel Details")
        c1, c2, c3 = st.columns(3)
        with c1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            age = st.slider("Age", 7, 85, 35)
            customer_type = st.selectbox("Customer Type", ["Returning", "First-time"])
            travel_type = st.selectbox("Type of Travel", ["Business", "Personal"])
            travel_class = st.selectbox("Class", ["Business", "Economy", "Economy Plus"])
            distance = st.number_input("Flight Distance", 0, 10000, 800)
        with c2:
            departure_delay = st.number_input("Departure Delay (minutes)", 0, 2000, 0)
            arrival_delay = st.number_input("Arrival Delay (minutes)", 0, 2000, 0)
            time_convenience = st.slider("Departure and Arrival Time Convenience", 0, 5, 3)
            online_booking = st.slider("Ease of Online Booking", 0, 5, 3)
            checkin = st.slider("Check-in Service", 0, 5, 3)
            boarding = st.slider("Online Boarding", 0, 5, 3)
            gate = st.slider("Gate Location", 0, 5, 3)
        with c3:
            onboard = st.slider("On-board Service", 0, 5, 3)
            seat = st.slider("Seat Comfort", 0, 5, 3)
            legroom = st.slider("Leg Room Service", 0, 5, 3)
            cleanliness = st.slider("Cleanliness", 0, 5, 3)
            food = st.slider("Food and Drink", 0, 5, 3)
            inflight = st.slider("In-flight Service", 0, 5, 3)
            wifi = st.slider("In-flight Wifi Service", 0, 5, 3)
            entertainment = st.slider("In-flight Entertainment", 0, 5, 3)
            baggage = st.slider("Baggage Handling", 0, 5, 3)
        submitted = st.form_submit_button("Predict Satisfaction", type="primary")

    if submitted:
        input_df = pd.DataFrame([{
            "Gender": gender, "Age": age, "Customer Type": customer_type,
            "Type of Travel": travel_type, "Class": travel_class,
            "Flight Distance": distance, "Departure Delay": departure_delay,
            "Arrival Delay": arrival_delay,
            "Departure and Arrival Time Convenience": time_convenience,
            "Ease of Online Booking": online_booking, "Check-in Service": checkin,
            "Online Boarding": boarding, "Gate Location": gate,
            "On-board Service": onboard, "Seat Comfort": seat,
            "Leg Room Service": legroom, "Cleanliness": cleanliness,
            "Food and Drink": food, "In-flight Service": inflight,
            "In-flight Wifi Service": wifi, "In-flight Entertainment": entertainment,
            "Baggage Handling": baggage,
        }], columns=FEATURES)

        prediction = int(model.predict(input_df)[0])
        label = "Satisfied" if prediction == 1 else "Neutral or Dissatisfied"
        probabilities = None
        if hasattr(model, "predict_proba"):
            raw_probabilities = model.predict_proba(input_df)[0]
            probabilities = {
                ("Satisfied" if int(cls) == 1 else "Neutral or Dissatisfied"): float(raw_probabilities[i])
                for i, cls in enumerate(model.classes_)
            }

        log_prediction(
            input_df.iloc[0].to_dict(), label,
            probabilities.get("Satisfied") if probabilities else None
        )
        if prediction == 1:
            st.success(f"### Prediction: {label}")
        else:
            st.warning(f"### Prediction: {label}")
        if probabilities:
            st.subheader("Class Probabilities")
            prob_df = pd.DataFrame(
                {"Class": list(probabilities.keys()), "Probability": list(probabilities.values())}
            ).set_index("Class")
            st.bar_chart(prob_df)

with tab_lineage:
    st.header("Model Lineage & Evaluation Metrics")
    if selection:
        st.subheader("Selected Model")
        st.json(selection)
    else:
        st.info("Model selection information is generated after model training.")
    if metrics:
        st.subheader("Held-out Test Metrics")
        metric_cols = st.columns(5)
        for col, (label, key) in zip(metric_cols, [
            ("Accuracy", "accuracy"), ("Precision", "precision"),
            ("Recall", "recall"), ("F1 score", "f1_score"), ("ROC AUC", "roc_auc")
        ]):
            if metrics.get(key) is not None:
                col.metric(label, f"{metrics[key]:.4f}")
        if metrics.get("confusion_matrix"):
            st.subheader("Confusion Matrix")
            st.dataframe(pd.DataFrame(
                metrics["confusion_matrix"],
                index=["Actual: Neutral/Dissatisfied", "Actual: Satisfied"],
                columns=["Predicted: Neutral/Dissatisfied", "Predicted: Satisfied"]
            ), use_container_width=True)
    else:
        st.info("Run model evaluation to generate test metrics.")
    if COMPARISON_PATH.exists():
        st.subheader("Model Comparison")
        st.dataframe(pd.read_csv(COMPARISON_PATH), use_container_width=True)
    else:
        st.info("Run model building to generate the comparison report.")

with tab_drift:
    st.header("Production Data Drift Monitoring")
    st.write("Compares production numeric inputs with the training split using the KS two-sample test.")
    logs = read_logs()
    st.metric("Production records logged", len(logs))
    if not logs.empty:
        with st.expander("Recent production logs"):
            st.dataframe(logs.tail(10), use_container_width=True)
        if st.button("Run Drift Check", type="primary"):
            if not BASELINE.exists():
                st.error(f"Training reference dataset not found: `{BASELINE}`. Run preprocessing first.")
            else:
                report = detect_drift()
                drifted = report["drifted_features"]
                total = report["total_features"]
                if drifted:
                    st.warning(f"Drift detected in {len(drifted)} of {total} monitored features.")
                else:
                    st.success("No statistically significant drift detected in monitored features.")
                st.write(f"**Drifted features:** {len(drifted)} / {total}")
                rows = [{
                    "Feature": feature,
                    "Status": "DRIFT" if result["drift_detected"] else "HEALTHY",
                    "P-value": round(result["p_value"], 5),
                    "KS statistic": round(result["ks_statistic"], 5),
                } for feature, result in report["features"].items()]
                if rows:
                    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        st.info("No prediction logs yet. Make predictions in the Live Prediction tab first.")
