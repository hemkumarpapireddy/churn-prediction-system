import sqlite3

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import DB_PATH, MODEL_PATH

pd.set_option("display.width", 120)


def load_data():
    """Read the clean customers table from SQL."""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM customers", conn)
    conn.close()
    print(f"Loaded from SQL: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def split_features_and_target(df):
    """X = what the model sees, y = the answer it must predict."""
    X = df.drop(columns=["customerID", "Churn"])   # ID is just a label
    y = df["Churn"]
    return X, y


def build_preprocessor(X):
    """Scale numeric columns, one-hot encode text columns."""
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    categorical_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ],
        remainder="passthrough",   # SeniorCitizen is already 0/1
    )


def build_models(X):
    """Each model = preprocessing + classifier, wrapped as one Pipeline."""
    return {
        "Logistic Regression": Pipeline([
            ("prep", build_preprocessor(X)),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        "Random Forest": Pipeline([
            ("prep", build_preprocessor(X)),
            ("model", RandomForestClassifier(
                n_estimators=300, min_samples_leaf=5,
                class_weight="balanced", random_state=42)),
        ]),
    }


def score(name, y_true, y_pred, y_prob=None):
    """Collect the metrics for one model into a dictionary."""
    return {
        "Model": name,
        "Accuracy": round((y_true == y_pred).mean(), 3),
        "Precision": round(precision_score(y_true, y_pred), 3),
        "Recall": round(recall_score(y_true, y_pred), 3),
        "F1": round(f1_score(y_true, y_pred), 3),
        "ROC-AUC": round(roc_auc_score(y_true, y_prob), 3) if y_prob is not None else None,
    }


def main():
    df = load_data()
    X, y = split_features_and_target(df)

    # 80% train, 20% test; stratify keeps the churn share equal in both
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")
    print(f"Churn rate  train: {y_train.mean():.3f}  test: {y_test.mean():.3f}")

    results = []

    # Baseline: the hand-written SQL rule from query 7
    rule_pred = ((X_test["Contract"] == "Month-to-month")
                 & (X_test["tenure"] <= 12)).astype(int)
    results.append(score("Simple rule (baseline)", y_test, rule_pred))

    # Train both ML models
    trained = {}
    for name, pipeline in build_models(X).items():
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        prob = pipeline.predict_proba(X_test)[:, 1]
        results.append(score(name, y_test, pred, prob))
        trained[name] = pipeline

    table = pd.DataFrame(results)
    print("\n--- Model comparison (on the unseen 20%) ---")
    print(table.to_string(index=False))

    # Pick the best ML model by F1 (balances recall and precision)
    ml_table = table[table["Model"].isin(trained)]
    best_name = ml_table.sort_values("F1", ascending=False).iloc[0]["Model"]
    best_model = trained[best_name]
    print(f"\nBest model by F1: {best_name}")

    tn, fp, fn, tp = confusion_matrix(y_test, best_model.predict(X_test)).ravel()
    print("\nConfusion matrix of the best model:")
    print(f"  Correctly said STAY   (TN): {tn}")
    print(f"  Wrongly said CHURN    (FP): {fp}   <- wasted offers")
    print(f"  MISSED churners       (FN): {fn}   <- lost customers")
    print(f"  Caught churners       (TP): {tp}")

    joblib.dump(best_model, MODEL_PATH)
    print(f"\nSaved model -> {MODEL_PATH.name}")

    # Prove the saved file works on raw, unencoded data
    loaded = joblib.load(MODEL_PATH)
    sample = X_test.iloc[[0]]
    prob = loaded.predict_proba(sample)[0, 1]
    print(f"Reload test: churn probability for one raw row = {prob:.2f}")


if __name__ == "__main__":
    main()