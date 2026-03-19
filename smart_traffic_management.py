"""
Smart Traffic Management – End-to-End ML Pipeline

Steps:
1. Load data and create target
2. Exploratory Data Analysis (EDA)
3. Preprocessing + Train/Test split + Scaling
4. Handle imbalance with SMOTE
5. Train and compare multiple models
6. Train final RandomForest model and save scaler + model
7. CLI prediction and recommendation tool
"""

import warnings
warnings.filterwarnings('ignore')

import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve
)

from imblearn.over_sampling import SMOTE


# =========================================================
# 1. Load dataset and create target
# =========================================================
def load_dataset(csv_path: str = "traffic_dataset.csv") -> pd.DataFrame:
    """
    Load the traffic dataset and create Smart_Traffic_Management target.

    Target is 1 if waiting_time is above median, else 0.
    """
    df = pd.read_csv(csv_path)
    print("Dataset loaded successfully.")
    print("\nFirst 5 rows:")
    print(df.head().to_markdown(index=False))

    print("\nDataset Info:")
    print(df.info())

    print("\nSummary Statistics:")
    print(df.describe().to_markdown())

    # Create binary target
    df["Smart_Traffic_Management"] = (
        df["waiting_time"] > df["waiting_time"].median()
    ).astype(int)

    print(
        "\nDistribution of 'Smart_Traffic_Management':\n",
        df["Smart_Traffic_Management"].value_counts()
    )

    return df


# =========================================================
# 2. Exploratory Data Analysis
# =========================================================
def run_eda(df: pd.DataFrame) -> None:
    print("\n--- Step 1.5: Exploratory Data Analysis ---")

    sns.set(style="whitegrid")

    # Target distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(x="Smart_Traffic_Management", data=df)
    plt.title("Distribution of Target Variable (Smart_Traffic_Management)")
    plt.xlabel("Smart Traffic Management (0: No, 1: Yes)")
    plt.ylabel("Count")
    total = len(df)
    ax = plt.gca()
    for p in ax.patches:
        h = p.get_height()
        ax.text(
            p.get_x() + p.get_width() / 2.0,
            h + 5,
            f"{h/total:.2%}",
            ha="center",
        )
    plt.show()

    # Numerical distributions
    numerical_features = [
        "vehicle_count",
        "average_speed",
        "lane_occupancy",
        "flow_rate",
        "waiting_time",
    ]

    print("\nDistributions of Numerical Features:")
    rows = (len(numerical_features) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(14, len(numerical_features) * 2.5))
    axes = axes.flatten()
    for i, feature in enumerate(numerical_features):
        sns.histplot(df[feature], kde=True, ax=axes[i])
        axes[i].set_title(f"Distribution of {feature}")
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    plt.show()

    # Numerical by target
    print("\nDistributions of Numerical Features by Target Class:")
    fig, axes = plt.subplots(rows, 2, figsize=(14, len(numerical_features) * 2.5))
    axes = axes.flatten()
    for i, feature in enumerate(numerical_features):
        sns.histplot(
            data=df,
            x=feature,
            hue="Smart_Traffic_Management",
            kde=True,
            ax=axes[i],
            palette="viridis",
        )
        axes[i].set_title(f"{feature} Distribution by Smart_Traffic_Management")
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    plt.show()

    # Box plots by target
    print("\nBox Plots of Numerical Features by Target Class:")
    fig, axes = plt.subplots(rows, 2, figsize=(14, len(numerical_features) * 2.5))
    axes = axes.flatten()
    for i, feature in enumerate(numerical_features):
        sns.boxplot(
            data=df,
            x="Smart_Traffic_Management",
            y=feature,
            ax=axes[i],
            palette="viridis",
        )
        axes[i].set_title(f"{feature} by Smart_Traffic_Management")
        axes[i].set_xlabel("Smart Traffic Management (0: No, 1: Yes)")
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    plt.show()

    # Categorical feature (time_of_day)
    print("\nDistribution of Time of Day by Target Class:")
    plt.figure(figsize=(8, 5))
    sns.countplot(
        data=df,
        x="time_of_day",
        hue="Smart_Traffic_Management",
        palette="viridis",
    )
    plt.title("Time of Day Distribution by Smart_Traffic_Management")
    plt.show()

    # Correlation matrix
    print("\nCorrelation Matrix of Features:")
    corr_df = df[
        ["vehicle_count", "average_speed", "lane_occupancy", "flow_rate", "waiting_time", "Smart_Traffic_Management"]  # noqa: E501
    ]
    corr = corr_df.corr()
    plt.figure(figsize=(10, 7))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
    plt.title("Correlation Matrix Heatmap")
    plt.show()

    print("\n--- End of EDA ---")


# =========================================================
# 3. Preprocessing, split, scaling, SMOTE
# =========================================================
def preprocess_and_split(df: pd.DataFrame):
    print("\n--- Step 2: Data Preprocessing ---")

    # Drop index-like and leakage columns
    df_processed = df.drop(["Unnamed: 0", "waiting_time"], axis=1)

    # One-hot encode time_of_day
    df_processed = pd.get_dummies(df_processed, columns=["time_of_day"], drop_first=True)
    print("\nDataFrame after One-Hot Encoding 'time_of_day':")
    print(df_processed.head().to_markdown(index=False))

    X = df_processed.drop("Smart_Traffic_Management", axis=1)
    y = df_processed["Smart_Traffic_Management"]
    y.name = "Smart_Traffic_Management"

    print("\nFeatures (X) shape:", X.shape)
    print("Target (y) shape:", y.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    print("\nTraining set shape (X_train, y_train):", X_train.shape, y_train.shape)
    print("Testing set shape (X_test, y_test):", X_test.shape, y_test.shape)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\nFeatures scaled successfully.")
    print(
        "First 5 rows of scaled X_train:\n",
        pd.DataFrame(X_train_scaled, columns=X.columns).head().to_markdown(index=False),
    )

    print("\n--- Data Preprocessing Complete ---")

    return X, X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler


def apply_smote(X_train_scaled, y_train):
    print("\n--- Handling Data Imbalance (SMOTE) ---")
    print("Original training target distribution:")
    print(y_train.value_counts())

    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train_scaled, y_train)

    print("\nShape of training features after SMOTE:", X_res.shape)
    print("Shape of training target after SMOTE:", y_res.shape)
    print("\nTraining target distribution after SMOTE:")
    print(pd.Series(y_res).value_counts())

    num_0 = np.sum(y_res == 0)
    num_1 = np.sum(y_res == 1)
    if num_0 == num_1:
        print(f"\nSMOTE successfully balanced the training data. Both classes now have {num_0} samples.")  # noqa: E501
    else:
        print("\nWarning: SMOTE did not result in equal class sizes.")

    # Visualize
    plt.figure(figsize=(6, 4))
    sns.countplot(x=pd.Series(y_res, name="Smart_Traffic_Management_Resampled"))
    plt.title("Distribution of Target Variable in Training Data AFTER SMOTE")
    plt.xlabel("Smart Traffic Management (0: No, 1: Yes)")
    plt.ylabel("Count")
    total_resampled = len(y_res)
    ax = plt.gca()
    for p in ax.patches:
        h = p.get_height()
        ax.text(
            p.get_x() + p.get_width() / 2.0,
            h + 5,
            f"{h}\n({h/total_resampled:.1%})",
            ha="center",
        )
    plt.ylim(top=ax.get_ylim()[1] * 1.1)
    plt.show()

    print("\n--- End of Post-SMOTE Visualization ---")

    return X_res, y_res


# =========================================================
# 4. Train and compare multiple models
# =========================================================
def train_and_evaluate_models(
    X_train_resampled, y_train_resampled, X_test_scaled, y_test
):
    print("\n--- Training and Evaluating Models ---")

    models = {
        "Logistic Regression": LogisticRegression(
            random_state=42, max_iter=1000
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Support Vector Machine": SVC(probability=True, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
    }

    results = {}

    for name, model in models.items():
        print(f"Training {name}...")
        start_time = time.time()

        model.fit(X_train_resampled, y_train_resampled)

        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

        end_time = time.time()
        train_time = end_time - start_time

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        recall = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_pred_proba)

        results[name] = {
            "Accuracy": accuracy,
            "Precision (Class 1)": precision,
            "Recall (Class 1)": recall,
            "F1-Score (Class 1)": f1,
            "ROC AUC": roc_auc,
            "Training Time (s)": train_time,
        }

        print(f"{name} trained and evaluated in {train_time:.2f} seconds.")
        print("-" * 30)

    results_df = pd.DataFrame(results).T
    print("\n--- Model Comparison ---")
    print(results_df.to_markdown())

    # Filter high-accuracy models (>0.63)
    print("\nFiltering models with accuracy > 0.63...")
    high_accuracy_models_df = results_df[results_df["Accuracy"] > 0.63]

    if not high_accuracy_models_df.empty:
        print("\nModels with Accuracy > 0.63:")
        print(high_accuracy_models_df.to_markdown())
    else:
        print("\nNo models found with accuracy greater than 0.63.")

    return models, results_df


def plot_roc_curves(models, X_test_scaled, y_test, final_model_name="Random Forest"):
    print("\n--- ROC Curve Visualization ---")

    plt.figure(figsize=(10, 8))
    for name, model in models.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                y_proba = model.predict_proba(X_test_scaled)[:, 1]
        except AttributeError:
            print(f"Warning: Model {name} does not support predict_proba; skipping.")
            continue

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_score = roc_auc_score(y_test, y_proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_score:.4f})")

    plt.plot([0, 1], [0, 1], "k--", label="Random Guessing (AUC = 0.5)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (TPR) / Recall")
    plt.title("Receiver Operating Characteristic (ROC) Curve Comparison")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.show()

    # Final model ROC
    print(f"\nROC Curve for the final selected model ({final_model_name}):")
    final_model = models[final_model_name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y_proba_final = final_model.predict_proba(X_test_scaled)[:, 1]

    fpr_final, tpr_final, _ = roc_curve(y_test, y_proba_final)
    auc_final = roc_auc_score(y_test, y_proba_final)

    plt.figure(figsize=(8, 6))
    plt.plot(
        fpr_final,
        tpr_final,
        label=f"{final_model_name} (AUC = {auc_final:.4f})",
        color="blue",
        linewidth=2,
    )
    plt.plot([0, 1], [0, 1], "k--", label="Random Guessing (AUC = 0.5)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (TPR) / Recall")
    plt.title(f"ROC Curve for {final_model_name}")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.show()

    print("\n--- End of ROC Visualization ---")


# =========================================================
# 5. Train final Random Forest, evaluate, save model + scaler
# =========================================================
def train_final_random_forest(X_train_scaled, y_train, X_test_scaled, y_test):
    print("\n--- Final Random Forest Training ---")
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train_scaled, y_train)
    print("Random Forest model trained successfully.")

    print("\n--- Evaluation on Test Set ---")
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    print("\nConfusion Matrix:")
    print(
        pd.DataFrame(
            confusion_matrix(y_test, y_pred),
            index=["Actual 0", "Actual 1"],
            columns=["Predicted 0", "Predicted 1"],
        ).to_markdown()
    )

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    acc = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)

    print(f"Accuracy: {acc:.4f}")
    print(f"ROC AUC Score: {roc_auc:.4f}")

    return model


def save_scaler_and_model(scaler, model, scaler_path="scaler.joblib", model_path="model.joblib"):  # noqa: E501
    joblib.dump(scaler, scaler_path)
    joblib.dump(model, model_path)
    print(f"Scaler saved to {scaler_path}")
    print(f"Model saved to {model_path}")


# =========================================================
# 6. Prediction + recommendation functions
# =========================================================
def predict_smart_traffic_management(
    scaler,
    final_model,
    feature_names,
    vehicle_count,
    average_speed,
    lane_occupancy,
    flow_rate,
    time_of_day_evening,
    time_of_day_morning,
    time_of_day_night,
):
    """
    Predict if smart traffic management is needed.

    Returns:
        prediction (int): 0 or 1
        prob (float): probability of class 1
    """
    input_df = pd.DataFrame(
        {
            "vehicle_count": [vehicle_count],
            "average_speed": [average_speed],
            "lane_occupancy": [lane_occupancy],
            "flow_rate": [flow_rate],
            "time_of_day_evening": [time_of_day_evening],
            "time_of_day_morning": [time_of_day_morning],
            "time_of_day_night": [time_of_day_night],
        },
        columns=feature_names,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X_scaled = scaler.transform(input_df)

    pred = final_model.predict(X_scaled)[0]
    proba = final_model.predict_proba(X_scaled)[0][1]
    return pred, proba


def get_traffic_management_recommendations(
    prediction,
    probability,
    vehicle_count,
    average_speed,
    lane_occupancy,
    flow_rate,
    time_of_day_evening,
    time_of_day_morning,
    time_of_day_night,
):
    recommendations = []

    if prediction == 1:
        recommendations.append(
            f"Smart traffic management measures are recommended (Probability: {probability:.2f})."  # noqa: E501
        )
        recommendations.append("Specific Actions Suggested:")

        if vehicle_count > 90:
            recommendations.append(
                "- Optimize signal timing at intersections to improve flow."
            )
        if average_speed < 20:
            recommendations.append(
                "- Investigate causes of congestion and implement incident management."
            )
        if lane_occupancy > 60:
            recommendations.append(
                "- Consider dynamic lane usage or reversible lanes during peak hours."
            )
        if flow_rate > 1200:
            recommendations.append(
                "- Implement traffic diversion strategies to distribute load."
            )

        if time_of_day_evening == 1:
            recommendations.append(
                "- Adjust control for evening peak commuter flow and events."
            )
        elif time_of_day_morning == 1:
            recommendations.append(
                "- Prioritize inbound traffic and public transport for morning peak."
            )
        elif time_of_day_night == 1:
            recommendations.append(
                "- Monitor late-night disruptions and adapt signals for lower volume."
            )

        if len(recommendations) == 2:
            recommendations.append(
                "- General real-time monitoring and adaptive signal control are advised."
            )

    return recommendations


def cli_prediction_loop(scaler, final_model, feature_names):
    print("\n--- Smart Traffic Management Prediction Tool ---")

    while True:
        print("\nPlease enter the traffic details:")

        try:
            vehicle_count = int(input("Enter Vehicle Count (e.g., 80): "))
            average_speed = float(input("Enter Average Speed (e.g., 45.0): "))
            lane_occupancy = float(input("Enter Lane Occupancy (e.g., 50.0): "))
            flow_rate = int(input("Enter Flow Rate (e.g., 1000): "))

            time_str = input(
                "Enter Time of Day (morning, afternoon, evening, night): "
            ).lower()
            time_of_day_evening = 1 if time_str == "evening" else 0
            time_of_day_morning = 1 if time_str == "morning" else 0
            time_of_day_night = 1 if time_str == "night" else 0

            pred, prob = predict_smart_traffic_management(
                scaler,
                final_model,
                feature_names,
                vehicle_count,
                average_speed,
                lane_occupancy,
                flow_rate,
                time_of_day_evening,
                time_of_day_morning,
                time_of_day_night,
            )

            recs = get_traffic_management_recommendations(
                pred,
                prob,
                vehicle_count,
                average_speed,
                lane_occupancy,
                flow_rate,
                time_of_day_evening,
                time_of_day_morning,
                time_of_day_night,
            )

            print("\n--- Prediction Results ---")
            pred_text = "Smart Management Needed" if pred == 1 else "No Smart Management Needed"  # noqa: E501
            print(f"Prediction: {pred} ({pred_text})")
            print(
                f"Probability of needing Smart Traffic Management: {prob:.4f}"
            )

            if recs:
                print("\nTraffic Management Recommendations:")
                for r in recs:
                    print(r)
            else:
                print(
                    "\nNo specific traffic management recommendations suggested by the model."  # noqa: E501
                )

        except ValueError:
            print(
                "\nError: Invalid input. Use numbers for numeric fields and a valid time of day."  # noqa: E501
            )
        except Exception as e:
            print(f"\nUnexpected error: {e}")

        another = input("\nPredict for another scenario? (yes/no): ").lower()
        if another != "yes":
            break

    print("\nExiting the prediction tool. Goodbye!")


# =========================================================
# 7. Main
# =========================================================
if __name__ == "__main__":
    # 1. Load
    df = load_dataset("traffic_dataset.csv")

    # 2. EDA
    run_eda(df)

    # 3. Preprocess + split + scale
    (
        X,
        X_train,
        X_test,
        y_train,
        y_test,
        X_train_scaled,
        X_test_scaled,
        scaler,
    ) = preprocess_and_split(df)

    # 4. SMOTE
    X_train_resampled, y_train_resampled = apply_smote(X_train_scaled, y_train)

    # 5. Multiple models
    models, results_df = train_and_evaluate_models(
        X_train_resampled, y_train_resampled, X_test_scaled, y_test
    )

    # 6. ROC curves
    plot_roc_curves(models, X_test_scaled, y_test, final_model_name="Random Forest")

    # 7. Final RF on original scaled data (without SMOTE) if desired,
    #    but here we follow your friend and train on SMOTE data:
    final_rf = RandomForestClassifier(random_state=42)
    final_rf.fit(X_train_resampled, y_train_resampled)

    # Evaluate final_rf on test
    print("\n--- Final Random Forest (trained on SMOTE data) ---")
    y_pred = final_rf.predict(X_test_scaled)
    y_proba = final_rf.predict_proba(X_test_scaled)[:, 1]
    print("\nConfusion Matrix:")
    print(
        pd.DataFrame(
            confusion_matrix(y_test, y_pred),
            index=["Actual 0", "Actual 1"],
            columns=["Predicted 0", "Predicted 1"],
        ).to_markdown()
    )
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"ROC AUC: {roc_auc_score(y_test, y_proba):.4f}")

    # 8. Save scaler + model
    save_scaler_and_model(scaler, final_rf)

    # 9. CLI prediction loop (optional)
    feature_names = X.columns.tolist()
    cli_prediction_loop(scaler, final_rf, feature_names)
