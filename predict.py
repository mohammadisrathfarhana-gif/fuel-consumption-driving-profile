import joblib
import pandas as pd

fuel_model = joblib.load("models/fuel_consumption_model.joblib")
profile_model = joblib.load("models/driving_profile_model.joblib")

sample = pd.DataFrame([{
    "vehicle_speed_kmh": 65,
    "engine_rpm": 2200,
    "engine_load_percent": 48,
    "throttle_position_percent": 45,
    "coolant_temperature_c": 90
}])

fuel = fuel_model.predict(sample)[0]
profile = profile_model.predict(sample)[0]
print(f"Estimated fuel rate: {fuel:.2f} L/hour")
print(f"Predicted driving profile: {profile}")
