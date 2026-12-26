# building and evaluating a neural network for fraud detection

# importing libraries
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.metrics import (confusion_matrix, classification_report, precision_score, recall_score, f1_score, precision_recall_curve, average_precision_score)


# Configurable experimental settings

MINIMUM_PRECISION = 0.85

CANDIDATE_THRESHOLDS = np.round(np.arange(0.10, 0.601, 0.05),2)

#  relative cost scenarios.
# False-positive cost is normalized to 1 unit.
COST_RATIOS = [1, 5, 10, 20]
FALSE_POSITIVE_COST = 1.0


def build_model(input_dim):

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),

        tf.keras.layers.Dense(32, activation="relu"),

        tf.keras.layers.Dropout(0.2),

        tf.keras.layers.Dense(16, activation="relu"),

        tf.keras.layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


def evaluate_thresholds(y_true, probabilities, thresholds):

    results = []

    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities).ravel()

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype("int32")

        tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()

        precision = precision_score(y_true, predictions, zero_division=0)

        recall = recall_score(y_true, predictions, zero_division=0)

        f1 = f1_score(y_true, predictions, zero_division=0)

        fpr = fp / (fp + tn) if (fp + tn) else 0
        fnr = fn / (fn + tp) if (fn + tp) else 0

        results.append({
            "Threshold": threshold,
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "Precision": precision,
            "Recall": recall,
            "F1_Score": f1,
            "FPR": fpr,
            "FNR": fnr
        })

    return pd.DataFrame(results)


def select_threshold(validation_results):

    eligible = validation_results[validation_results["Precision"] >= MINIMUM_PRECISION].copy()

    if eligible.empty:
        raise ValueError(
            "No candidate threshold satisfies the minimum "
            f"precision requirement of {MINIMUM_PRECISION:.2%}. "
            "Review the validation results and adjust "
            "MINIMUM_PRECISION before proceeding."
        )

    # Primary criterion: maximize recall.
    # Tie-breakers: higher precision, then higher threshold.

    eligible = eligible.sort_values(by=["Recall", "Precision", "Threshold"], ascending=[False, False, False])

    selected_row = eligible.iloc[0]

    return float(selected_row["Threshold"]), eligible


def save_precision_recall_curve(y_true, probabilities, graph_dir):

    precision, recall, _ = precision_recall_curve(y_true, probabilities)

    average_precision = average_precision_score(y_true, probabilities)

    plt.figure(figsize=(8, 6))

    plt.plot(recall, precision, label=f"Average Precision = {average_precision:.4f}"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Validation Precision-Recall Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(os.path.join(graph_dir, "validation_precision_recall_curve.png"),dpi=300)

    plt.close()

    return average_precision


def save_threshold_plot(results, graph_dir):

    plt.figure(figsize=(9, 6))

    plt.plot(results["Threshold"], results["Precision"], marker="o", label="Precision")

    plt.plot(results["Threshold"], results["Recall"], marker="s", label="Recall")

    plt.axhline(MINIMUM_PRECISION, linestyle="--", label="Minimum precision requirement")

    plt.xlabel("Decision Threshold")
    plt.ylabel("Score")
    plt.title("Validation Precision and Recall by Threshold")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(os.path.join(graph_dir, "validation_threshold_tradeoff.png"),dpi=300)

    plt.close()

def evaluate_cost_sensitivity(validation_results, validation_size, csv_dir, graph_dir):

    cost_records = []

    for ratio in COST_RATIOS:

        for _, row in validation_results.iterrows():

            fp = int(row["FP"])
            fn = int(row["FN"])

            total_cost = (
                FALSE_POSITIVE_COST * fp
                + ratio * fn
            )

            cost_records.append({
                "Cost_Ratio_FN_to_FP": ratio,
                "Threshold": row["Threshold"],
                "FP": fp,
                "FN": fn,
                "Total_Weighted_Cost": total_cost,
                "Cost_per_1000_transactions":
                    total_cost / validation_size * 1000
            })

    cost_df = pd.DataFrame(cost_records)

    cost_df.to_csv(
        os.path.join(csv_dir, "validation_cost_sensitivity.csv"),
        index=False
    )

    # Identify the minimum-cost threshold for each scenario.
    optimal_rows = (
        cost_df.sort_values(
            by=[
                "Cost_Ratio_FN_to_FP",
                "Total_Weighted_Cost",
                "Threshold"
            ], ascending=[True, True, False]
            ).drop_duplicates(subset=["Cost_Ratio_FN_to_FP"], keep="first").reset_index(drop=True))

    optimal_rows.to_csv(
        os.path.join(csv_dir, "validation_cost_optima.csv"),
        index=False
    )

    # Plot validation cost against decision threshold.
    plt.figure(figsize=(9, 6))

    for ratio in COST_RATIOS:

        subset = cost_df[
            cost_df["Cost_Ratio_FN_to_FP"] == ratio
        ]

        plt.plot(
            subset["Threshold"],
            subset["Total_Weighted_Cost"],
            marker="o",
            label=f"FN:FP cost ratio = {ratio}:1"
        )

    plt.xlabel("Decision Threshold")
    plt.ylabel("Total Weighted Classification Cost")
    plt.title("Validation Cost Sensitivity Across Decision Thresholds")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(graph_dir, "validation_cost_sensitivity.png"),
        dpi=300
    )

    plt.close()

    return cost_df, optimal_rows


def save_test_cost_summary(fp, fn, selected_threshold, test_size, csv_dir):
    records = []
    for ratio in COST_RATIOS:
        total_cost = (
            FALSE_POSITIVE_COST * fp
            + ratio * fn
        )

        records.append({
            "Selected_Threshold": selected_threshold,
            "Cost_Ratio_FN_to_FP": ratio,
            "False_Positives": fp,
            "False_Negatives": fn,
            "Total_Weighted_Cost": total_cost,
            "Cost_per_1000_transactions":
                total_cost / test_size * 1000
        })

    cost_summary = pd.DataFrame(records)

    cost_summary.to_csv(
        os.path.join(csv_dir, "test_cost_summary.csv"),
        index=False
    )

    return cost_summary    


def model_training_and_evaluation(X_train, X_val, X_test, y_train, y_val, y_test, csv_dir, graph_dir, model_dir):

    os.makedirs(csv_dir, exist_ok=True)
    os.makedirs(graph_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    # Reproducibility

    tf.keras.utils.set_random_seed(42)

    print("\nBuilding neural network")

    model = build_model(input_dim=X_train.shape[1])

    model.summary()

    print("\nTraining neural network")

    history = model.fit(
        X_train,
        y_train,
        epochs=10,
        batch_size=2048,
        validation_data=(X_val, y_val),
        verbose=1
    )

    # Save training history.

    history_df = pd.DataFrame(history.history)
    history_df.insert(0,"Epoch", range(1, len(history_df) + 1))

    history_df.to_csv(os.path.join(csv_dir, "training_history.csv"), index=False)

    # Save training loss graph.
    plt.figure(figsize=(8, 5))

    plt.plot(history.history["loss"], label="Training Loss")

    plt.plot(history.history["val_loss"], label="Validation Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(os.path.join(graph_dir, "training_loss.png"), dpi=300)

    plt.close()

    # VALIDATION: threshold selection

    print("\nGenerating validation probabilities")

    validation_probabilities = model.predict(X_val,verbose=0).ravel()

    print("\nEvaluating candidate thresholds on validation data")

    validation_results = evaluate_thresholds(y_val, validation_probabilities, CANDIDATE_THRESHOLDS)

    validation_results.to_csv(os.path.join(csv_dir, "validation_threshold_comparison.csv"), index=False)

    print("\nValidation Threshold Comparison:")
    print(validation_results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    selected_threshold, eligible_results = select_threshold(validation_results)

    print("\nThreshold Selection")
    print(f"Minimum precision requirement: {MINIMUM_PRECISION:.2%}")
    print(f"Selected threshold: {selected_threshold:.2f}")
    print("Validation precision:",f"{eligible_results.iloc[0]['Precision']:.4f}")
    print("Validation recall:", f"{eligible_results.iloc[0]['Recall']:.4f}")

    # Cost-sensitive validation analysis.
    cost_results, cost_optima = evaluate_cost_sensitivity(
        validation_results=validation_results,
        validation_size=len(y_val),
        csv_dir=csv_dir,
        graph_dir=graph_dir
    )

    print("\nCost-sensitive validation analysis:")
    print(cost_optima.to_string(index=False))

    # Save validation precision-recall analysis.

    average_precision = save_precision_recall_curve(y_val, validation_probabilities, graph_dir)

    save_threshold_plot(validation_results, graph_dir)

    # Save selected threshold and selection rule.

    threshold_info = {
        "selection_dataset": "validation",
        "selection_criterion": (
            "maximum recall subject to minimum precision"
        ),
        "minimum_precision": MINIMUM_PRECISION,
        "candidate_thresholds": CANDIDATE_THRESHOLDS.tolist(),
        "selected_threshold": selected_threshold,
        "validation_average_precision": float(average_precision)
    }

    with open(os.path.join(model_dir, "selected_threshold.json"),"w") as f:

        json.dump(threshold_info, f, indent=4)


    # TEST: final evaluation

    print("\nEvaluating selected threshold on independent test data")

    test_probabilities = model.predict(X_test,verbose=0).ravel()

    test_predictions = (test_probabilities >= selected_threshold).astype("int32")

    tn, fp, fn, tp = confusion_matrix(y_test, test_predictions, labels=[0, 1]).ravel()

    test_precision = precision_score(y_test, test_predictions, zero_division=0)

    test_recall = recall_score(y_test, test_predictions, zero_division=0)

    test_f1 = f1_score(y_test, test_predictions, zero_division=0)

    test_fpr = fp / (fp + tn)
    test_fnr = fn / (fn + tp)

    # Cost-sensitive evaluation on the independent test set.
    test_cost_summary = save_test_cost_summary(
        fp=fp,
        fn=fn,
        selected_threshold=selected_threshold,
        test_size=len(y_test),
        csv_dir=csv_dir
    )

    print("\nTest cost sensitivity:")
    print(test_cost_summary.to_string(index=False))

    print("\nFinal Test Results")
    print(f"Selected threshold: {selected_threshold:.2f}")
    print(f"True Positives: {tp}")
    print(f"True Negatives: {tn}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"Precision: {test_precision:.4f}")
    print(f"Recall: {test_recall:.4f}")
    print(f"F1-Score: {test_f1:.4f}")
    print(f"False Positive Rate: {test_fpr:.6f}")
    print(f"False Negative Rate: {test_fnr:.6f}")

    # Classification report.
    
    report = classification_report(y_test, test_predictions, output_dict=True,zero_division=0)

    pd.DataFrame(report).transpose().to_csv(os.path.join(csv_dir,"classification_report.csv"))

    # Confusion matrix

    cm = np.array([
        [tn, fp],
        [fn, tp]
    ])

    pd.DataFrame(cm, index=["Actual Legitimate", "Actual Fraud"], columns=["Predicted Legitimate", "Predicted Fraud"]).to_csv(
        os.path.join(csv_dir, "confusion_matrix.csv"))

    plt.figure(figsize=(8, 6))

    plt.imshow(cm, interpolation="nearest", cmap ="Blues")
    plt.title(f"Confusion Matrix (Threshold = {selected_threshold:.2f})",fontsize=14, pad = 15)

    plt.colorbar()

    class_labels = ["Legitimate", "Fraud"]

    plt.xticks([0, 1], class_labels, fontsize=12)
    plt.yticks([0, 1], class_labels, fontsize=12)

    plt.xlabel("Predicted Class", fontsize=12)
    plt.ylabel("Actual Class", fontsize=12)

    for i in range(2):
        for j in range(2):

            text_color = ("white" 
            if cm[i, j] > cm.max() / 2
            else "black"
            )

            plt.text(j, i, format(cm[i, j], ","), ha="center", va="center", fontsize=14, color=text_color, fontweight="bold")

    plt.tight_layout()

    plt.savefig(os.path.join(graph_dir, "confusion_matrix.png"), dpi=300)

    plt.close()

    # Save model in the current Keras format

    h5_model_path = os.path.join(model_dir, "fraud_detection_model.h5")
    model.save(h5_model_path)

    print("\nModel and evaluation artifacts saved successfully.")
    print(f"HDF5 model: {h5_model_path}")

    return (model, history, selected_threshold, validation_results)
