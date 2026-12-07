import sqlite3

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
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
    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"]
    return X, y


def build_preprocessor(X):
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    categorical_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ],
        remainder="passthrough",
    )


def build_models(X):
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

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")

    # STEP 1: choose the model with cross-validation on the TRAINING set only
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = build_models(X)
    rows = []
    for name, pipeline in models.items():
        cv = cross_validate(pipeline, X_train, y_train, cv=folds,
                            scoring={"roc_auc": "roc_auc", "recall": "recall", "f1": "f1"})
        rows.append({
            "Model": name,
            "ROC-AUC": cv["test_roc_auc"].mean(),
            "ROC-AUC spread": cv["test_roc_auc"].std(),
            "Recall": cv["test_recall"].mean(),
            "F1": cv["test_f1"].mean(),
        })
    cv_table = pd.DataFrame(rows).round(3)
    print("\n--- 5-fold cross-validation (training set only) ---")
    print(cv_table.to_string(index=False))

    best_name = cv_table.sort_values("ROC-AUC", ascending=False).iloc[0]["Model"]
    print(f"\nSelected by cross-validated ROC-AUC: {best_name}")
    print("(Differences between models are smaller than the spread, so this is "
          "close to a tie.)")

    # STEP 2: fit the chosen model and use the TEST set exactly once
    best_model = models[best_name]
    best_model.fit(X_train, y_train)
    pred = best_model.predict(X_test)
    prob = best_model.predict_proba(X_test)[:, 1]

    rule_pred = ((X_test["Contract"] == "Month-to-month")
                 & (X_test["tenure"] <= 12)).astype(int)

    final = pd.DataFrame([
        score("Simple rule (baseline)", y_test, rule_pred),
        score(f"{best_name} (selected)", y_test, pred, prob),
    ])
    print("\n--- Final result on the unseen 20% (used once) ---")
    print(final.to_string(index=False))

    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    print("\nConfusion matrix:")
    print(f"  Correctly said STAY   (TN): {tn}")
    print(f"  Wrongly said CHURN    (FP): {fp}   <- wasted offers")
    print(f"  MISSED churners       (FN): {fn}   <- lost customers")
    print(f"  Caught churners       (TP): {tp}")

    joblib.dump(best_model, MODEL_PATH)
    print(f"\nSaved model -> {MODEL_PATH.name}")

    loaded = joblib.load(MODEL_PATH)
    sample = X_test.iloc[[0]]
    print(f"Reload test: score for one raw row = {loaded.predict_proba(sample)[0, 1]:.2f}")


if __name__ == "__main__":
    main()