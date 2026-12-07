import sqlite3

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from config import DB_PATH
from features import NEW_NUMERIC, add_features

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)

SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision",
           "recall": "recall", "f1": "f1"}

MODELS = {
    "Logistic Regression": lambda: LogisticRegression(
        max_iter=1000, class_weight="balanced"),
    "Random Forest": lambda: RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, class_weight="balanced",
        random_state=42),
    "Hist Gradient Boosting": lambda: HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.05, max_iter=200,
        class_weight="balanced", random_state=42),
}


def load_data():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM customers", conn)
    conn.close()
    return df


def make_pipeline(model, X, use_features):
    numeric = ["tenure", "MonthlyCharges", "TotalCharges"]
    if use_features:
        numeric = numeric + NEW_NUMERIC
    categorical = X.select_dtypes(include=["object", "string"]).columns.tolist()

    prep = ColumnTransformer(
        [("num", StandardScaler(), numeric),
         ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)],
        remainder="passthrough",
        sparse_threshold=0,          # force dense output (boosting needs it)
    )

    steps = []
    if use_features:
        steps.append(("features", FunctionTransformer(add_features)))
    steps += [("prep", prep), ("model", model)]
    return Pipeline(steps)


def main():
    df = load_data()
    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"]

    # Same split as train.py. The test set is NOT used in this script.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []

    for name, build in MODELS.items():
        for use_features in (False, True):
            pipeline = make_pipeline(build(), X_train, use_features)
            cv = cross_validate(pipeline, X_train, y_train, cv=folds, scoring=SCORING)
            row = {"Model": name, "Extra features": "yes" if use_features else "no"}
            for metric in SCORING:
                scores = cv[f"test_{metric}"]
                row[metric] = f"{scores.mean():.3f} +/- {scores.std():.3f}"
            rows.append(row)
            print(f"done: {name} (features: {row['Extra features']})")

    print("\n--- 5-fold cross-validation on the training set ---")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()