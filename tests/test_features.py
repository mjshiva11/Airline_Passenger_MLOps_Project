import pandas as pd
from src.feature_engineering import get_xy, build_preprocessor

def test_target_mapping_and_id_removal():
    sample = pd.DataFrame({
        "ID": [1, 2], "Gender": ["Male", "Female"], "Customer Type": ["Returning", "First-time"],
        "Type of Travel": ["Business", "Personal"], "Class": ["Business", "Economy"],
        "Age": [30, 40], "Flight Distance": [100, 200], "Departure Delay": [0, 2],
        "Arrival Delay": [0, 3], "Departure and Arrival Time Convenience": [3, 4],
        "Ease of Online Booking": [3, 4], "Check-in Service": [3, 4], "Online Boarding": [3, 4],
        "Gate Location": [3, 4], "On-board Service": [3, 4], "Seat Comfort": [3, 4],
        "Leg Room Service": [3, 4], "Cleanliness": [3, 4], "Food and Drink": [3, 4],
        "In-flight Service": [3, 4], "In-flight Wifi Service": [3, 4],
        "In-flight Entertainment": [3, 4], "Baggage Handling": [3, 4],
        "Satisfaction": ["Satisfied", "Neutral or Dissatisfied"]
    })
    X, y = get_xy(sample)
    assert "ID" not in X.columns
    assert y.tolist() == [1, 0]

def test_preprocessor_builds():
    assert build_preprocessor() is not None
