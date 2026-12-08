from pathlib import Path
import numpy as np
import pandas as pd

def generate_dataset(rows=1500, random_state=42):
    rng = np.random.default_rng(random_state)
    speed = rng.uniform(0, 130, rows)
    rpm = rng.uniform(700, 4500, rows)
    engine_load = rng.uniform(10, 100, rows)
    throttle = np.clip(engine_load + rng.normal(0, 8, rows), 0, 100)
    coolant_temp = rng.normal(90, 8, rows)

    # Synthetic target for demonstration only; not measured vehicle data.
    fuel_rate = (
        0.015 * speed + 0.0018 * rpm + 0.025 * engine_load
        + 0.008 * throttle + rng.normal(0, 1.2, rows)
    )
    fuel_rate = np.clip(fuel_rate, 0.2, None)

    score = 0.45 * (speed / 130) + 0.35 * (engine_load / 100) + 0.20 * (rpm / 4500)
    driving_profile = np.where(score < 0.38, "Eco",
                       np.where(score < 0.68, "Normal", "Aggressive"))

    return pd.DataFrame({
        "vehicle_speed_kmh": speed.round(2),
        "engine_rpm": rpm.round(0).astype(int),
        "engine_load_percent": engine_load.round(2),
        "throttle_position_percent": throttle.round(2),
        "coolant_temperature_c": coolant_temp.round(2),
        "fuel_rate_lph": fuel_rate.round(3),
        "driving_profile": driving_profile
    })

if __name__ == "__main__":
    output = Path("data")
    output.mkdir(exist_ok=True)
    df = generate_dataset()
    df.to_csv(output / "synthetic_ecu_data.csv", index=False)
    print(f"Saved {len(df)} synthetic rows to data/synthetic_ecu_data.csv")
