# Machine Learning for Fuel Consumption Prediction and Driving Profile Classification

## Project Overview

This project uses Machine Learning techniques to predict vehicle fuel consumption and classify driving behavior based on ECU-style sensor data.

The system analyzes vehicle parameters such as speed, engine RPM, engine load, throttle position, and coolant temperature to estimate fuel consumption and identify driving profiles.

A Streamlit web application provides an interactive dashboard for individual predictions, batch predictions, dataset analysis, and model evaluation.

## Objectives

- Predict vehicle fuel consumption using regression.
- Classify driving behavior into Eco, Normal, and Aggressive categories.
- Analyze vehicle sensor data.
- Evaluate machine learning model performance.
- Display predictions and evaluation results through a web dashboard.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## Machine Learning Algorithms

**1. Random Forest Regressor**

Used to predict vehicle fuel consumption in litres per hour.

**2. Random Forest Classifier**

Used to classify driving behavior into three categories:
- Eco
- Normal
- Aggressive

## Dataset Features

The project uses synthetic ECU-style vehicle sensor data.

| Feature | Description |
|---|---|
| Vehicle Speed | Vehicle speed in km/h |
| Engine RPM | Engine revolutions per minute |
| Engine Load | Engine load percentage |
| Throttle Position | Throttle position percentage |
| Coolant Temperature | Engine coolant temperature |
| Fuel Rate | Fuel consumption in litres per hour |
| Driving Profile | Eco, Normal, or Aggressive |

Dataset size: 1,500 records.

## Model Performance

### Fuel Consumption Regression

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 1.032 L/hour |
| Root Mean Squared Error (RMSE) | 1.274 L/hour |
| R² Score | 0.768 |

### Driving Profile Classification

| Metric | Result |
|---|---:|
| Accuracy | 96% |
| Macro F1-score | 0.96 |
| Weighted F1-score | 0.96 |

## Project Features

- Fuel consumption prediction.
- Driving profile classification.
- Interactive Streamlit dashboard.
- Individual vehicle sensor input.
- CSV file upload.
- Batch prediction.
- Prediction result download.
- Confusion matrix visualization.
- Fuel prediction graph.
- Feature importance analysis.
- Model evaluation report.

## Project Structure

```text
01-fuel-consumption-and-driving-profile/
│
├── app.py
├── train.py
├── predict.py
├── requirements.txt
├── README.md
│
├── data/
│   └── synthetic_ecu_data.csv
│
├── models/
│   ├── fuel_model.pkl
│   └── driving_model.pkl
│
├── reports/
│   ├── fuel_prediction_graph.png
│   ├── confusion_matrix.png
│   ├── fuel_feature_importance.png
│   ├── driving_feature_importance.png
│   └── model_metrics.csv
│
└── src/
    └── generate_data.py
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd 01-fuel-consumption-and-driving-profile
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows:

```powershell
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Generate the dataset

```bash
python src/generate_data.py
```

### 7. Train the models

```bash
python train.py
```

### 8. Run the Streamlit application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

## Model Evaluation

The project generates the following evaluation reports:

- Actual vs Predicted Fuel Consumption Graph
- Driving Profile Confusion Matrix
- Fuel Feature Importance
- Driving Profile Feature Importance
- Model Metrics CSV

## Disclaimer

This project uses synthetic ECU-style data for demonstration and educational purposes. The reported performance represents evaluation on the generated dataset and does not establish real-world vehicle performance or live ECU integration.

## Author

Machine Learning Project

**Domain:** Artificial Intelligence and Machine Learning

**Language:** Python