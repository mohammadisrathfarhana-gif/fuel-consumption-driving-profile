
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
REPORT_DIR = BASE_DIR / "reports"

FUEL_MODEL = MODEL_DIR / "fuel_model.pkl"
DRIVING_MODEL = MODEL_DIR / "driving_model.pkl"
DATA_FILE = DATA_DIR / "synthetic_ecu_data.csv"

FEATURES = [
    "vehicle_speed_kmh",
    "engine_rpm",
    "engine_load_percent",
    "throttle_position_percent",
    "coolant_temperature_c"
]

# --------------------------------------------------
# 2. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Fuel Prediction System",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Smart Fuel Consumption Prediction")
st.caption(
    "Machine Learning for Real-Time Fuel Consumption "
    "Prediction and Driving Profile Classification"
)

st.divider()

# --------------------------------------------------
# 3. LOAD MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():
    fuel_model = joblib.load(FUEL_MODEL)
    driving_model = joblib.load(DRIVING_MODEL)
    return fuel_model, driving_model


if not FUEL_MODEL.exists() or not DRIVING_MODEL.exists():
    st.error("Model files not found. Please run train.py first.")
    st.stop()

fuel_model, driving_model = load_models()

# --------------------------------------------------
# 4. SIDEBAR
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a section",
    [
        "Dashboard Overview",
        "Vehicle Prediction",
        "Batch Prediction",
        "Model Evaluation"
    ]
)

# --------------------------------------------------
# 5. DASHBOARD OVERVIEW
# --------------------------------------------------

if page == "Dashboard Overview":

    st.header("Dataset Overview")

    if DATA_FILE.exists():

        df = pd.read_csv(DATA_FILE)

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Records", len(df))
        col2.metric("Total Features", len(FEATURES))

        if "driving_profile" in df.columns:
            col3.metric(
                "Driving Categories",
                df["driving_profile"].nunique()
            )

        st.subheader("Driving Profile Distribution")

        if "driving_profile" in df.columns:
            profile_counts = df["driving_profile"].value_counts()
            st.bar_chart(profile_counts)

        with st.expander("View Dataset Preview"):
            st.dataframe(df.head(20), use_container_width=True)

    else:
        st.warning("Dataset not found.")

# --------------------------------------------------
# 6. INDIVIDUAL VEHICLE PREDICTION
# --------------------------------------------------

elif page == "Vehicle Prediction":

    st.header("Vehicle Fuel Prediction")

    st.write(
        "Enter vehicle sensor values to predict fuel consumption "
        "and driving profile."
    )

    col1, col2 = st.columns(2)

    with col1:
        speed = st.slider(
            "Vehicle Speed (km/h)", 0, 200, 60
        )

        rpm = st.slider(
            "Engine RPM", 500, 6000, 2000
        )

        engine_load = st.slider(
            "Engine Load (%)", 0, 100, 50
        )

    with col2:
        throttle = st.slider(
            "Throttle Position (%)", 0, 100, 40
        )

        coolant = st.slider(
            "Coolant Temperature (°C)", 40, 120, 90
        )

    if st.button("Predict Vehicle Performance"):

        input_data = pd.DataFrame([{
            "vehicle_speed_kmh": speed,
            "engine_rpm": rpm,
            "engine_load_percent": engine_load,
            "throttle_position_percent": throttle,
            "coolant_temperature_c": coolant
        }])

        fuel_prediction = fuel_model.predict(input_data)[0]

        driving_prediction = driving_model.predict(input_data)[0]

        st.success("Prediction completed!")

        col1, col2 = st.columns(2)

        col1.metric(
            "Predicted Fuel Consumption",
            f"{fuel_prediction:.2f} L/hour"
        )

        col2.metric(
            "Driving Profile",
            str(driving_prediction)
        )

# --------------------------------------------------
# 7. BATCH PREDICTION
# --------------------------------------------------

elif page == "Batch Prediction":

    st.header("Batch Vehicle Prediction")

    st.write(
        "Upload a CSV file containing vehicle sensor readings."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            uploaded_df = pd.read_csv(uploaded_file)

            missing = set(FEATURES) - set(uploaded_df.columns)

            if missing:
                st.error(
                    f"Missing required columns: {sorted(missing)}"
                )

            elif not all(
                pd.api.types.is_numeric_dtype(uploaded_df[col])
                for col in FEATURES
            ):
                st.error("All sensor feature columns must be numeric.")

            elif uploaded_df[FEATURES].isna().any().any():
                st.error("Sensor columns contain missing values.")

            else:
                results = uploaded_df.copy()

                results["Predicted_Fuel_Consumption_LPH"] = (
                    fuel_model.predict(uploaded_df[FEATURES])
                )

                results["Predicted_Driving_Profile"] = (
                    driving_model.predict(uploaded_df[FEATURES])
                )

                st.success("Batch predictions completed!")

                st.dataframe(
                    results,
                    use_container_width=True
                )

                st.subheader("Driving Profile Distribution")

                st.bar_chart(
                    results["Predicted_Driving_Profile"].value_counts()
                )

                csv_data = results.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Download Prediction Results",
                    data=csv_data,
                    file_name="vehicle_predictions.csv",
                    mime="text/csv"
                )

        except Exception as e:
            st.error(f"Error processing CSV: {e}")

# --------------------------------------------------
# 8. MODEL EVALUATION
# --------------------------------------------------

elif page == "Model Evaluation":

    st.header("Model Evaluation Results")

    metrics_file = REPORT_DIR / "model_metrics.csv"

    if metrics_file.exists():

        metrics = pd.read_csv(metrics_file)

        st.subheader("Performance Metrics")

        col1, col2, col3, col4 = st.columns(4)

        metric_values = dict(
            zip(metrics["Metric"], metrics["Value"])
        )

        col1.metric(
            "Fuel MAE",
            f"{metric_values['Fuel MAE']:.3f}"
        )

        col2.metric(
            "Fuel RMSE",
            f"{metric_values['Fuel RMSE']:.3f}"
        )

        col3.metric(
            "Fuel R² Score",
            f"{metric_values['Fuel R2 Score']:.3f}"
        )

        col4.metric(
            "Classification Accuracy",
            f"{metric_values['Driving Classification Accuracy'] * 100:.1f}%"
        )

        st.subheader("All Model Metrics")
        st.dataframe(metrics, use_container_width=True)

        csv_data = metrics.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Model Metrics",
            data=csv_data,
            file_name="model_metrics.csv",
            mime="text/csv"
        )

    else:
        st.warning("Model metrics file not found.")

    # Display evaluation graphs

    report_images = [
        (
            "Fuel Prediction Graph",
            "fuel_prediction_graph.png"
        ),
        (
            "Driving Profile Confusion Matrix",
            "confusion_matrix.png"
        ),
        (
            "Fuel Feature Importance",
            "fuel_feature_importance.png"
        ),
        (
            "Driving Feature Importance",
            "driving_feature_importance.png"
        )
    ]

    for title, filename in report_images:

        image_path = REPORT_DIR / filename

        st.subheader(title)

        if image_path.exists():
            st.image(
                str(image_path),
                use_container_width=True
            )
        else:
            st.warning(f"{filename} not found.")

# --------------------------------------------------
# 9. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Developed using Python, Pandas, Scikit-learn and Streamlit. "
    "Demonstration uses synthetic ECU-style data."
)
