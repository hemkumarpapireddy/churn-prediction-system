import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from train import build_models, load_data, split_features_and_target

# ---- PLACEHOLDER BUSINESS ASSUMPTIONS: replace with realistic numbers ----
OFFER_COST = 50          # cost of one retention offer (discount, call time)
CUSTOMER_VALUE = 600     # profit kept if a churner is saved
SAVE_RATE = 0.30         # share of contacted churners the offer actually saves
# --------------------------------------------------------------------------


def main():
    df = load_data()
    X, y = split_features_and_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    model = build_models(X)["Logistic Regression"]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    prob = cross_val_predict(model, X_train, y_train, cv=folds,
                             method="predict_proba")[:, 1]

    actual = y_train.to_numpy()
    n = len(actual)
    rows = []
    for cutoff in np.arange(0.20, 0.96, 0.05):
        flagged = prob >= cutoff
        n_flagged = int(flagged.sum())
        caught = int((flagged & (actual == 1)).sum())
        net = caught * SAVE_RATE * CUSTOMER_VALUE - n_flagged * OFFER_COST
        rows.append({
            "cutoff": round(cutoff, 2),
            "customers_flagged": n_flagged,
            "share_flagged": round(n_flagged / n, 2),
            "precision": round(caught / n_flagged, 3) if n_flagged else 0,
            "recall": round(caught / (actual == 1).sum(), 3),
            "net_value_per_1000": round(net / n * 1000),
        })

    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    best = table.loc[table["net_value_per_1000"].idxmax()]
    print(f"\nBest cutoff under these assumptions: {best['cutoff']} "
          f"(net value per 1,000 customers: {best['net_value_per_1000']})")
    print(f"Break-even precision = offer cost / (save rate x value) = "
          f"{OFFER_COST / (SAVE_RATE * CUSTOMER_VALUE):.2f}")


if __name__ == "__main__":
    main()