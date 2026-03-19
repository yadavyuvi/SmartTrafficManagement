# 🚦 Smart Traffic Management System

An end-to-end Machine Learning solution that predicts whether **smart traffic management measures** are needed based on real-time traffic conditions — and provides **actionable recommendations** to reduce congestion.

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4-orange?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.54-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-6.0-3F4F75?logo=plotly&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [ML Pipeline](#ml-pipeline)
- [Installation](#installation)
- [Usage](#usage)
- [Screenshots](#screenshots)
- [Model Performance](#model-performance)
- [Technologies Used](#technologies-used)
- [Contributing](#contributing)
- [License](#license)

---

## 🔍 Overview

Traffic congestion is a growing urban challenge. This project uses **machine learning** to classify traffic scenarios and determine if smart traffic management interventions (signal optimization, lane control, diversion strategies) are needed.

The system provides:
- **Three-tier traffic classification** — 🟢 Low / 🟡 Medium / 🔴 High based on a Congestion Index
- **Congestion Index** computed from vehicle count, speed, lane occupancy, and flow rate
- **Context-aware recommendations** tailored to traffic level and parameters
- **Beautiful web dashboard** powered by Streamlit with interactive Plotly charts

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🤖 **ML Prediction** | Random Forest classifier trained with SMOTE balancing |
| 📊 **Interactive Dashboard** | Streamlit UI with real-time predictions and visualizations |
| 💡 **Smart Recommendations** | Actionable traffic management suggestions based on input |
| 📈 **EDA & Visualization** | Comprehensive exploratory data analysis with plots |
| 🔄 **Model Comparison** | Benchmarks 5 models (LR, KNN, SVM, DT, RF) |
| 💾 **Persistent Models** | Saved with joblib for instant loading |
| 🖥️ **CLI Tool** | Command-line prediction interface |

---

## 📁 Project Structure

```
yuvraj/
├── smart_traffic_management.py   # Full ML pipeline (EDA, training, CLI)
├── app.py                        # Streamlit web UI
├── model.joblib                  # Trained Random Forest model
├── scaler.joblib                 # Fitted StandardScaler
├── traffic_dataset.csv           # Training dataset (1000 samples)
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation
```

---

## 📊 Dataset

The dataset (`traffic_dataset.csv`) contains **1000 traffic observations** with the following features:

| Feature | Type | Description |
|---------|------|-------------|
| `vehicle_count` | Integer | Number of vehicles detected (e.g., 10–100) |
| `average_speed` | Float | Mean speed of vehicles in km/h |
| `lane_occupancy` | Float | Percentage of lane occupied (0–100%) |
| `flow_rate` | Integer | Vehicles passing per unit time |
| `time_of_day` | Categorical | `morning`, `afternoon`, `evening`, `night` |
| `waiting_time` | Float | Average wait time at signals (seconds) |

**Target variable**: `Smart_Traffic_Management` — binary label derived from whether `waiting_time` exceeds the median.

---

## 🧠 ML Pipeline

```
Load Data → Create Target → EDA → Preprocessing → Train/Test Split
    → Standard Scaling → SMOTE Oversampling → Model Training
        → Model Comparison → Final RF Model → Save Artifacts
```

### Steps:
1. **Data Loading** — Read CSV and create binary target from `waiting_time` median
2. **EDA** — Distribution plots, box plots, correlation heatmaps
3. **Preprocessing** — Drop leakage columns, one-hot encode `time_of_day`, scale features
4. **SMOTE** — Synthetic Minority Oversampling to balance classes
5. **Model Training** — Train 5 classifiers and compare metrics
6. **Final Model** — Random Forest selected and saved with scaler

---

## 🚀 Installation

### Prerequisites
- **Python 3.10+** (3.12 recommended)
- **pip** package manager

---

### Method 1 — Using requirements.txt (Recommended)

```bash
# 1. Navigate to the project folder
cd path/to/yuvraj

# 2. (Optional) Create a virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# 3. Install all dependencies
pip install -r requirements.txt

# 4. Launch the web app
streamlit run app.py
```

---

### Method 2 — Manual Install

```bash
# 1. Navigate to the project folder
cd path/to/yuvraj

# 2. Install dependencies one by one
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn joblib streamlit plotly tabulate

# 3. Run the app
streamlit run app.py
```

---

### (Optional) Retrain the Model from Scratch

```bash
python smart_traffic_management.py
```

This will re-run the full ML pipeline (EDA, training, evaluation) and overwrite `model.joblib` and `scaler.joblib`.

---

## 🖥️ Usage

### Web UI (Recommended)

```bash
streamlit run app.py
```

The app opens automatically at **http://localhost:8501**. Then:

1. **Enter values** — type traffic data directly into the number input fields on the main page
2. **Select time of day** — choose morning, afternoon, evening, or night
3. **Click "🔍 Predict Now"** — view the result instantly
4. **Review output** — see traffic level banner, congestion gauge, recommendations, feature importance, and dataset explorer

#### Traffic Level Thresholds

| Congestion Index | Traffic Level | Action |
|---|---|---|
| ≥ 70% | 🔴 High | Immediate intervention needed |
| ≥ 60% | 🟡 Medium | Monitor closely |
| < 60% | 🟢 Low | No action required |

### CLI Mode

```bash
python smart_traffic_management.py
```

Follow the interactive prompts to input traffic data and receive predictions.

---

## 📸 Screenshots

### Dashboard
The Streamlit dashboard provides:
- **Main-page input form** — type values directly with keyboard (no sidebar)
- **Live Congestion Index** — updates as you change inputs
- **Color-coded result banner** — 🔴 High / 🟡 Medium / 🟢 Low traffic
- **Congestion gauge** — visual meter with color zones
- **Smart recommendations** — tailored to traffic level and parameters
- **Feature importance chart** — from the Random Forest model
- **Dataset explorer** — browse data, view statistics, and plot distributions

---

## 📈 Model Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | ~0.63 | ~0.62 | ~0.65 | ~0.63 | ~0.68 |
| K-Nearest Neighbors | ~0.62 | ~0.61 | ~0.63 | ~0.62 | ~0.67 |
| Support Vector Machine | ~0.63 | ~0.62 | ~0.64 | ~0.63 | ~0.69 |
| Decision Tree | ~0.60 | ~0.59 | ~0.61 | ~0.60 | ~0.60 |
| **Random Forest** | **~0.65** | **~0.64** | **~0.66** | **~0.65** | **~0.71** |

> *Random Forest was selected as the final model for its best overall performance.*

---

## 🛠️ Technologies Used

- **Python 3.12** — Core language
- **Pandas 2.2** & **NumPy 2.x** — Data manipulation
- **Scikit-Learn 1.4** — ML models, metrics, preprocessing
- **imbalanced-learn 0.12** — SMOTE oversampling
- **Streamlit 1.54** — Web UI framework
- **Plotly 6.0** — Interactive charts & gauges
- **Matplotlib 3.10** & **Seaborn 0.13** — Static plots (in ML pipeline)
- **Joblib 1.4** — Model serialization

---

## 🤝 Contributing

Contributions are welcome! Feel free to improve the code, add features, or fix bugs.

---

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

<p align="center">
  Made with ❤️ by <strong>Yuvraj</strong>
</p>
