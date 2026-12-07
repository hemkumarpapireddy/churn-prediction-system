import pandas as pd

ADDON_COLUMNS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                 "TechSupport", "StreamingTV", "StreamingMovies"]
NEW_NUMERIC = ["num_addons", "avg_monthly_spend", "price_vs_average"]


def add_features(df):
    """Create extra columns from the existing ones."""
    df = df.copy()
    df["num_addons"] = (df[ADDON_COLUMNS] == "Yes").sum(axis=1)
    months = df["tenure"].clip(lower=1)          # avoid dividing by 0
    df["avg_monthly_spend"] = df["TotalCharges"] / months
    df["price_vs_average"] = df["MonthlyCharges"] - df["avg_monthly_spend"]
    return df