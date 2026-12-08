
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA = BASE_DIR / "data" / "synthetic_ecu_data.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

if not DATA.exists():
    raise FileNotFoundError(
        "Dataset not found. Run src/generate_data.py first."
    )

df = pd.read_csv(DATA)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

features = [
    "vehicle_speed_kmh",
    "engine_rpm",
    "engine_load_percent",
    "throttle_position_percent",
    "coolant_temperature_c"
]

required_columns = features + [
    "fuel_rate_lph",
    "driving_profile"
]

missing_columns = set(required_columns) - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing dataset columns: {missing_columns}"
    )

X = df[features]

# --------------------------------------------------
# 3. DATA PREPROCESSING
# --------------------------------------------------

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, features)
])

# --------------------------------------------------
# 4. FUEL CONSUMPTION REGRESSION
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    df["fuel_rate_lph"],
    test_size=0.2,
    random_state=42
)

regressor = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=150,
        random_state=42
    ))
])

regressor.fit(X_train, y_train)

pred = regressor.predict(X_test)

mae = mean_absolute_error(y_test, pred)
rmse = mean_squared_error(y_test, pred) ** 0.5
r2 = r2_score(y_test, pred)

print("\nFUEL CONSUMPTION REGRESSION")
print(f"MAE: {mae:.3f} L/hour")
print(f"RMSE: {rmse:.3f} L/hour")
print(f"R2: {r2:.3f}")

# Save regression model
joblib.dump(
    regressor,
    MODEL_DIR / "fuel_model.pkl"
)

joblib.dump(
    regressor,
    MODEL_DIR / "fuel_consumption_model.joblib"
)

# Actual vs predicted graph
plt.figure(figsize=(8, 5))

plt.scatter(y_test, pred, alpha=0.7)

plt.xlabel("Actual Fuel Consumption (L/hour)")
plt.ylabel("Predicted Fuel Consumption (L/hour)")
plt.title("Actual vs Predicted Fuel Consumption")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "fuel_prediction_graph.png"
)

plt.close()

# --------------------------------------------------
# 5. DRIVING PROFILE CLASSIFICATION
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    df["driving_profile"],
    test_size=0.2,
    random_state=42,
    stratify=df["driving_profile"]
)

classifier = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        class_weight="balanced"
    ))
])

classifier.fit(X_train, y_train)

class_pred = classifier.predict(X_test)

accuracy = accuracy_score(y_test, class_pred)

report = classification_report(
    y_test,
    class_pred,
    zero_division=0
)

print("\nDRIVING PROFILE CLASSIFICATION")
print(f"Accuracy: {accuracy:.3f}")
print(report)

# Save classification model
joblib.dump(
    classifier,
    MODEL_DIR / "driving_model.pkl"
)

joblib.dump(
    classifier,
    MODEL_DIR / "driving_profile_model.joblib"
)

# --------------------------------------------------
# 6. CONFUSION MATRIX
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 5))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    class_pred,
    ax=ax,
    cmap="Blues"
)

ax.set_title("Driving Profile Confusion Matrix")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "confusion_matrix.png"
)

plt.close()

# --------------------------------------------------
# 7. FUEL FEATURE IMPORTANCE
# --------------------------------------------------

fuel_model = regressor.named_steps["model"]

fuel_importance = pd.DataFrame({
    "Feature": features,
    "Importance": fuel_model.feature_importances_
})

fuel_importance = fuel_importance.sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(8, 5))

plt.barh(
    fuel_importance["Feature"],
    fuel_importance["Importance"]
)

plt.xlabel("Importance")
plt.title("Fuel Consumption Feature Importance")
plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "fuel_feature_importance.png"
)

plt.close()

# --------------------------------------------------
# 8. DRIVING PROFILE FEATURE IMPORTANCE
# --------------------------------------------------

driving_model = classifier.named_steps["model"]

driving_importance = pd.DataFrame({
    "Feature": features,
    "Importance": driving_model.feature_importances_
})

driving_importance = driving_importance.sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(8, 5))

plt.barh(
    driving_importance["Feature"],
    driving_importance["Importance"]
)

plt.xlabel("Importance")
plt.title("Driving Profile Feature Importance")
plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "driving_feature_importance.png"
)

plt.close()

# --------------------------------------------------
# 9. SAVE MODEL METRICS
# --------------------------------------------------

metrics = pd.DataFrame({
    "Metric": [
        "Fuel MAE",
        "Fuel RMSE",
        "Fuel R2 Score",
        "Driving Classification Accuracy"
    ],
    "Value": [
        mae,
        rmse,
        r2,
        accuracy
    ]
})

metrics.to_csv(
    REPORT_DIR / "model_metrics.csv",
    index=False
)

# --------------------------------------------------
# 10. FINAL OUTPUT
# --------------------------------------------------

print("\nALL MODELS SAVED SUCCESSFULLY!")
print("Models folder:", MODEL_DIR)
print("Reports folder:", REPORT_DIR)

print("\nGenerated Report Files:")

for file in sorted(REPORT_DIR.iterdir()):
    print("-", file.name)

print("\nTraining and evaluation completed!")
