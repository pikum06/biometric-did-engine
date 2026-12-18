# conducting feature engineering on the cleaned dataset

#importing libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def feature_engineering(data_path="../data/creditcard_cleaned.csv", random_state=42):

    df = pd.read_csv(data_path)

    print(f"Dataset shape: {df.shape}")

    X = df.drop(columns=["Class"])
    y = df["Class"].astype("int32")

    # Data split: 80% training data, 20% test data.

    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=random_state)

    
    #  From 80% of training data, the proportion for validation is: 64% train, 16% validation, 20% test.

    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.20, stratify=y_temp, random_state=random_state)

    # Fitting the scaler on training observations.

    scaler = StandardScaler()

    scale_columns = ["Amount", "Time"]

    X_train = X_train.copy()
    X_val = X_val.copy()
    X_test = X_test.copy()

    X_train_scaled = scaler.fit_transform(X_train[scale_columns])

    X_val_scaled = scaler.transform(X_val[scale_columns])

    X_test_scaled = scaler.transform(X_test[scale_columns])

    # Replacing original Amount and Time with scaled versions.
    
    scaled_columns = ["scaled_amount", "scaled_time"]

    X_train.drop(columns=scale_columns, inplace=True)
    X_val.drop(columns=scale_columns, inplace=True)
    X_test.drop(columns=scale_columns, inplace=True)

    X_train[scaled_columns] = X_train_scaled
    X_val[scaled_columns] = X_val_scaled
    X_test[scaled_columns] = X_test_scaled

    # Preserving identical feature order across all three datasets.
    
    feature_columns = X_train.columns.tolist()

    X_val = X_val[feature_columns]
    X_test = X_test[feature_columns]

    print("\nData split completed.")
    print(f"Training observations:   {len(X_train):,}")
    print(f"Validation observations: {len(X_val):,}")
    print(f"Testing observations:    {len(X_test):,}")

    print("\nFraud distribution:")
    print(f"Training:   {y_train.sum():,}")
    print(f"Validation: {y_val.sum():,}")
    print(f"Testing:    {y_test.sum():,}")

    print("\nFeature count:", len(feature_columns))
    print("Training-only scaling completed.")

    return (X_train, X_val, X_test, y_train, y_val, y_test, scaler, feature_columns)
