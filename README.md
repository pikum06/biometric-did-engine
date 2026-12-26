# Credit card Fraud Detection Engine

---

A modular machine learning pipeline built to detect fraudulent credit card transactions for the Biometric DID System. It incorporates data deduplication, exploratory data analysis (EDA), leakage-aware feature engineering, neural network training, validation-based decision-threshold optimization, and cost-sensitive evaluation.

---

## Architecture Overview

The pipeline is orchestrated sequentially by `main.py` across four modular Python scripts located in the `research/` directory:

```text
[ ../data/creditcard.csv ] (Raw Data: 284,807 rows)
            │
            ▼
┌───────────────────────┐
│   data_cleaning.py    │ ──► Identifies & removes nulls + duplicate rows
└───────────────────────┘     Saves: ../data/creditcard_cleaned.csv
            │
            ▼
┌───────────────────────┐
│   data_analysis.py    │ ──► Generates 5 EDA plots (Log distribution, KDE, Boxplots)
└───────────────────────┘     Saves: ../output/graphs/*.png
            │
            ▼
┌───────────────────────┐
│ feature_engineering.py│ ──► StandardScales 'Amount' & 'Time', drops raw columns,
└───────────────────────┘     performs stratified 64/16/20 train/val/test split
            │
            ▼
┌───────────────────────┐
│       model.py        │ ──► Trains Keras Sequential Neural Network
└───────────────────────┘     Evaluates using 0.20 probability threshold
            │
            ├──► Saves Tabular Metrics: ../output/csv/classification_report.csv
            ├──► Saves Confusion Matrix: ../output/graphs/confusion_matrix.png
            └──► Saves Model File: ../output/model/fraud_detection_model.h5

```

---

## System Requirements & Dependencies

1. Python Version: Python 3.9 – 3.11

2. Hardware: Webcam access for live facial optical capture

## Core Python Packages (`requirements.txt`) 
1. pandas
2. matplotlib
3. numpy
4. seaborn
5. scikit-learn
6. keras
7. tensorflow

---

## Project Directory Structure

To run biometric_did.py successfully, organize your directory according to the relative file paths referenced in the code:
```text
.
├── output/
│   ├── csv/
│   │   ├── classification_report.csv                  # Tabular classification report (4 decimal precision)
│   │   ├── confusion_matrix.csv                       # Confusion matrix counts
│   │   ├── test_cost_summary.csv                      # Test-set cost evaluation summary
│   │   ├── training_history.csv                       # Per-epoch training & validation metrics
│   │   ├── validation_cost_optima.csv                 # Optimal thresholds under cost objectives
│   │   ├── validation_cost_sensitivity.csv            # Cost-sensitivity sweep across thresholds
│   │   └── validation_threshold_comparison.csv        # Threshold sweep comparison metrics
│   ├── graphs/
│   │   ├── amount_distribution.png                    # Log-scale transaction amount KDE
│   │   ├── class_distribution.png                     # Log-scale class count plot with annotations
│   │   ├── confusion_matrix.png                       # Evaluation heatmap
│   │   ├── discriminative_features_boxplot.png        # Boxplots for top PCA features (V14, V17, V12, V10)
│   │   ├── figure_2_stratified_partitioning.png       # Stratified train/validation/test split summary
│   │   ├── time_distribution.png                      # Transaction density over time
│   │   ├── top_correlation_heatmap.png                # Heatmap of top correlated features
│   │   ├── training_loss.png                          # Training vs. validation loss curve
│   │   ├── validation_cost_sensitivity.png            # Validation cost sensitivity across thresholds
│   │   ├── validation_precision_recall_curve.png      # Precision-recall curve on validation set
│   │   └── validation_threshold_tradeoff.png          # Risk threshold vs. precision/recall/FPR tradeoff
│   └── model/
│       ├── feature_columns.json                       # Ordered input feature schema
│       ├── feature_scaler.joblib                      # Fitted feature scaler artifact
│       ├── fraud_detection_model.h5                   # Serialized trained Keras neural network model
│       └── selected_threshold.json                    # Chosen classification risk threshold
├── research/
│   ├── data_analysis.py                               # Exploratory data analysis & graph generation module
│   ├── data_cleaning.py                               # Data cleaning & deduplication module
│   ├── feature_engineering.py                         # Feature scaling & stratified train/test split module
│   ├── main.py                                        # Pipeline master entry point script
│   └── model.py                                       # Keras Neural Network build, train, & evaluation module
├── .gitignore
├── README.md
└── requirements.txt                                   # Project Python dependencies
```

---

## Dataset & Behavioral Benchmarks

The AI Behavioral Fraud Engine relies on the **Credit Card Fraud Detection** benchmark dataset to train its fraud risk prediction core prior to initiating step-up biometric challenges:

* **Dataset**: [Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
* **Source**: Machine Learning Group - ULB
* **Dataset Characteristics**: Contains 284,807 European cardholder transactions across two days, featuring 492 fraudulent transactions (0.172% imbalance ratio).
* **Features**: Includes 28 PCA-transformed numerical features ($V1$ to $V28$) along with transaction `Time` and `Amount`.
* **Pipeline Integration**: Acts as the behavioral feature baseline for risk scoring; transactions exceeding the risk threshold ($\text{Risk Score} \ge 0.30$) trigger step-up optical camera scanning and FaceNet verification.

---

## Installation & Setup

1. **Clone Repository**
    * `git clone [https://github.com/pikum06/biometric-did-engine.git](https://github.com/pikum06/biometric-did-engine.git)`
    * `cd biometric-did-engine`

2. **Create and Activate a Virtual Environment:**
    * `python3 -m venv .venv`
    * `source .venv/bin/activate`  # On Windows: `.venv\Scripts\activate`

3. **Install Core Dependencies:**
    * `pip install streamlit pandas numpy tensorflow keras-facenet opencv-python pillow scipy`

4. **Dataset Placement**

* Ensure your raw dataset `creditcard.csv` is placed in the data/ directory at the project root level: `data/creditcard.csv`.

6. **Running the Application**
    * `cd research`
    * `python3 main.py`

### Pipeline Steps Executed by main.py:

1. **`data_cleaning.py:`** Reads `../data/creditcard.csv`, scans for null values and duplicate rows, removes detected duplicate entries (~1,081 rows), and outputs `../data/creditcard_cleaned.csv.`

2. **`data_analysis.py:`** Loads the cleaned CSV and exports 5 high-resolution visualization graphs to `../output/graphs/`.

3. **`feature_engineering.py:`**

* Applies Z-score standardization to the Amount and Time features.
  
* Fits the StandardScaler exclusively on the training data to prevent information leakage from the validation and test sets.

* Performs stratified dataset partitioning into training (64%), validation (16%), and testing (20%) subsets, preserving the original class distribution.

* Returns the transformed feature sets, corresponding target labels, and fitted scaler.

4. **`model.py:`**

* Constructs a 4-layer Keras Sequential Neural Network (`Dense(32) -> Dropout(0.2) -> Dense(16) -> Dense(1, sigmoid)`).

* Compiles with `adam` optimizer and `binary_crossentropy` loss.

* Trains over 10 epochs with a batch size of 2048.

* Generates fraud probability estimates on the validation set and evaluates predefined candidate decision thresholds.

* Selects the operating threshold using validation-set performance, without using the held-out test set for threshold selection.

* Conducts cost-sensitive validation analysis under four hypothetical false-negative-to-false-positive cost ratios: 1:1, 5:1, 10:1, and 20:1.

* Applies the selected threshold to the test-set probability predictions and evaluates the model on previously unseen transactions.

* Generates a classification report, confusion matrix, validation precision–recall curve, threshold comparison plot, cost-sensitivity analysis, and training-history visualizations.

* Exports evaluation metrics, threshold comparison results, cost-sensitivity results, and other experimental outputs to the appropriate directories.

* Saves the trained neural network and associated model artifacts for subsequent use.

---

## Output Graphs

1. **class_distribution.png**

![Log-Scaled Class Distribution Analysis](output/graphs/class_distribution.png)

This figure demonstrates the extreme class imbalance in the credit card transaction dataset following deduplication (283,253 legitimate transactions vs. 473 fraudulent instances). Plotting the distribution on a logarithmic Y-axis ($10^0$ to $10^6$) with explicit count annotations preserves sample magnitude while rendering the minority fraud class clearly visible as shown in the above figure.

2. **amount_distribution.png**

![Transaction Amount Density Overlay](output/graphs/amount_distribution.png)

A Kernel Density Estimation (KDE) plot overlaying transaction amounts on a logarithmic scale ($10^{-1}$ to $10^4$ USD). Legitimate transactions (Class 0) exhibit multi-modal spending clusters across standard commercial payment tiers, whereas fraudulent transactions (Class 1) display a bimodal concentration around micro-card testing and high-value liquidity drains, proving transaction magnitude serves as a strong behavioral indicator as shown in the above figure.

3. **time_distribution.png**

![Temporal Density Analysis](output/graphs/time_distribution.png)

Kernel density estimation of transaction timestamps elapsed over two complete diurnal cycles ($0$ to $172,800$ seconds). Normal transaction volume exhibits distinct human circadian rhythm troughs during off-peak night windows (~$75,000$ to $110,000$ seconds), whereas fraudulent activity maintains an elevated relative density during low-volume off-peak hours, establishing temporal execution timing as a key discriminative feature as shown in the above figure.

4. **top_correlation_heatmap.png**

![Feature Correlation Matrix](output/graphs/top_correlation_heatmap.png)

Pearson correlation matrix isolating the top 12 principal component features exhibiting the strongest linear relationship with the target fraud variable. The heatmap identifies key inverse correlations ($V_{17} = -0.31$, $V_{14} = -0.29$, $V_{12} = -0.25$, $V_{10} = -0.21$) and positive correlations ($V_{11} = +0.15$, $V_{4} = +0.13$) that drive the neural network's boundary separation as shown in the above figure.

5. **discriminative_features_boxplot.png**

![Top Discriminative PCA Feature Separation](output/graphs/discriminative_features_boxplot.png)

Comparative boxplots analyzing the distribution of the four most discriminative PCA features ($V_{14}$, $V_{17}$, $V_{12}$, and $V_{10}$) across normal and fraudulent classes. The plots illustrate distinct structural separation in feature space, where fraudulent transactions consistently exhibit significant negative median shifts and heavy lower-tail outlier spreads compared to normal transactions as shown in the above figure.

6. **confusion_matrix.png**

![Neural Network Model Confusion Matrix](output/graphs/confusion_matrix.png)

Confusion matrix heatmap evaluating neural network predictions on the held-out 20% test dataset (56,746 samples) at an optimized decision threshold of $T_{\text{risk}} = 0.20$. The model correctly identifies 56,640 legitimate transactions (True Negatives) and 69 fraudulent transactions (True Positives), while producing 11 False Positives and 26 False Negatives. This corresponds to a fraud-class recall of 72.63% and precision of 86.25%, with a false-positive rate of approximately 0.0194%.

7. **training_loss.png**

![Training Loss of the Model](output/graphs/training_loss.png)

The model demonstrates a substantial reduction in both training and validation loss during the initial epochs, followed by a gradual convergence as training progresses. The training loss decreases from approximately 0.296 to below 0.005, while the validation loss declines from approximately 0.065 to 0.003. The consistently low validation loss and the absence of an upward divergence from the training loss indicate stable learning behavior and no apparent evidence of substantial overfitting during the observed training period.

8. **validation_precision_recall_curve.png**

![Validation of Precision recall curve](output/graphs/validation_precision_recall_curve.png)

The model achieves an Average Precision (AP) of 0.7934, indicating its ability to distinguish fraudulent transactions from legitimate ones across different classification thresholds. Precision remains relatively high across a substantial portion of the recall range before declining as recall approaches its upper limit. This behavior reflects the inherent trade-off between identifying a larger proportion of fraudulent transactions and limiting false-positive classifications. The validation precision–recall curve provides complementary evidence for evaluating the model's discrimination performance and selecting an appropriate operating threshold.

9. **validation_threshold_tradeoff.png**

![Threshold Trade-off of validation](output/graphs/validation_threshold_tradeoff.png)

The results illustrate the trade-off between precision and recall as the decision threshold increases. At lower thresholds (0.10–0.20), the model maintains a recall of approximately 82.9%, with precision of approximately 85.1%. As the threshold increases, precision generally improves while recall gradually declines. At a threshold of 0.60, precision reaches 90.0%, whereas recall decreases to 71.1%.

The dashed reference line indicates the minimum precision requirement of 85%. The threshold comparison provides a basis for selecting an operating point that balances the identification of fraudulent transactions against the generation of false-positive alerts. Threshold selection is performed using validation data, with final model performance assessed independently on the held-out test dataset.

10. **validation_cost_Sensititvity.png**

![Validation Cost Sensitivity Across Decision Thresholds](output/graphs/validation_cost_sensitivity.png)

Evaluates total weighted classification cost $\mathrm{Cost}(T) = C_{\mathrm{FN}} \cdot \mathrm{FN}(T) + C_{\mathrm{FP}} \cdot \mathrm{FP}(T)$ across candidate thresholds $T \in [0.1, 0.6]$ under four assumed false-negative-to-false-positive cost ratios (**1:1**, **5:1**, **10:1**, and **20:1**):

- **Flat operating band (0.1–0.5):** Cost stays nearly flat across all four curves, indicating low threshold sensitivity in this range.
- **Sharp penalty above 0.5:** Raising the threshold to **0.55–0.60** causes costs to jump—most visibly for **20:1** (rising from roughly ~290 at 0.5 to ~445 at 0.6) and **10:1** (from ~150 to ~225)—as missed frauds (FNs) dominate.
- **Takeaway for threshold selection:** Keeping $T \le 0.50$ avoids steep FN cost escalation under high-asymmetry fraud scenarios, supporting a conservative risk gate (e.g., $T_{\text{risk}} = 0.20$ in the cost model or $0.30$ in the step-up pipeline).

---




          
