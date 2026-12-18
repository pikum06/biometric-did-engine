#main script to run the entire pipeline for Precision-Recall Threshold Optimization

# importing libraries

import os
import json
import joblib

from feature_engineering import feature_engineering
from model import model_training_and_evaluation


def run_pipeline():

    # Existing cleaned dataset.

    data_path = "../data/creditcard_cleaned.csv"

    # Separate output directory.

    experiment_dir = "../output"

    csv_dir = os.path.join(experiment_dir, "csv")
    graph_dir = os.path.join(experiment_dir, "graphs")
    model_dir = os.path.join(experiment_dir, "model")

    os.makedirs(csv_dir, exist_ok=True)
    os.makedirs(graph_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    # Step 1: Feature Engineering

    print("\nStep 1: Feature Engineering")

    (X_train, X_val, X_test, y_train, y_val, y_test, scaler, feature_columns) = feature_engineering(data_path=data_path,random_state=42)

    # Save the fitted scaler.

    joblib.dump(scaler, os.path.join(model_dir, "feature_scaler.joblib"))

    # Save feature order for reproducibility.

    with open(os.path.join(model_dir, "feature_columns.json"),
        "w"
    ) as f:
        json.dump(feature_columns, f, indent=4)

    # Step 2: Model Training and Evaluation

    print("\nStep 2: Model Training and Evaluation")

    (model, history, selected_threshold, validation_results ) = model_training_and_evaluation(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        csv_dir=csv_dir,
        graph_dir=graph_dir,
        model_dir=model_dir
    )

    # Step 3: Experiment Summary
    #     
    print(f"Training observations:   {len(X_train):,}")
    print(f"Validation observations: {len(X_val):,}")
    print(f"Testing observations:    {len(X_test):,}")
    print(f"\nSelected threshold: {selected_threshold:.2f}")
    print("\nOutput directories:")
    print(f"CSV reports: {csv_dir}")
    print(f"Graphs:      {graph_dir}")
    print(f"Model:       {model_dir}")
    print("\nModel build successfully.")


if __name__ == "__main__":
    run_pipeline()
