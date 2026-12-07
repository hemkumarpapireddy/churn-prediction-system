import sqlite3
import pandas as pd

from config import RAW_CSV, CLEAN_CSV, DB_PATH


def load_data():
    """Read the raw CSV into a DataFrame."""
    df = pd.read_csv(RAW_CSV)
    print(f"Loaded raw data: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def inspect_data(df):
    """Print the problems we expect to find, BEFORE cleaning."""
    print("\n--- Inspecting raw data ---")
    print("Duplicate customer IDs:", df.duplicated(subset="customerID").sum())
    print("Missing values (NaN):", df.isna().sum().sum())
    blanks = (df["TotalCharges"].astype(str).str.strip() == "").sum()
    print("Blank values in TotalCharges:", blanks)
    print("TotalCharges data type:", df["TotalCharges"].dtype)


def clean_data(df):
    """Apply every cleaning step and return a clean DataFrame."""
    df = df.copy()
    print("\n--- Cleaning ---")

    # Step 1: remove accidental spaces in text columns
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        df[col] = df[col].str.strip()

    # Step 2: TotalCharges is text because of blank cells -> convert to number
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing = df["TotalCharges"].isna()
    print(f"TotalCharges missing after conversion: {missing.sum()}")

    # Step 3: check WHY they are missing before filling them
    print("Their tenure values:", df.loc[missing, "tenure"].unique())
    # tenure 0 = brand-new customer who has not been billed yet -> total is 0
    df.loc[missing, "TotalCharges"] = 0

    # Step 4: "No internet service" / "No phone service" just mean "No"
    # (InternetService and PhoneService already tell us that)
    extra_cols = ["MultipleLines", "OnlineSecurity", "OnlineBackup",
                  "DeviceProtection", "TechSupport", "StreamingTV",
                  "StreamingMovies"]
    for col in extra_cols:
        df[col] = df[col].replace(
            {"No internet service": "No", "No phone service": "No"}
        )

    # Step 5: target column Yes/No -> 1/0 (so SQL can AVERAGE it)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    print("Churn values:", df["Churn"].unique())

    # Step 6: sort by customerID so the output is always in the same order
    df = df.sort_values("customerID").reset_index(drop=True)

    print("Cleaning done. Missing values left:", df.isna().sum().sum())
    return df


def save_data(df):
    """Save the clean data as a CSV file and as a SQL table."""
    df.to_csv(CLEAN_CSV, index=False)
    print(f"\nSaved clean CSV -> {CLEAN_CSV.name}")

    conn = sqlite3.connect(DB_PATH)
    df.to_sql("customers", conn, if_exists="replace", index=False)
    conn.close()
    print(f"Saved SQL table 'customers' -> {DB_PATH.name}")


def verify_database():
    """Read the table back with SQL to prove it worked."""
    conn = sqlite3.connect(DB_PATH)
    count = pd.read_sql("SELECT COUNT(*) AS total FROM customers", conn)
    rate = pd.read_sql(
        "SELECT ROUND(AVG(Churn) * 100, 1) AS churn_rate_pct FROM customers",
        conn,
    )
    conn.close()
    print("\n--- Verify with SQL ---")
    print("Rows in table:", count["total"][0])
    print("Churn rate %:", rate["churn_rate_pct"][0])


def main():
    df = load_data()
    inspect_data(df)
    df_clean = clean_data(df)
    save_data(df_clean)
    verify_database()

    print("\n--- Sorting demo: 5 highest monthly bills ---")
    top5 = df_clean.sort_values("MonthlyCharges", ascending=False).head(5)
    print(top5[["customerID", "tenure", "Contract", "MonthlyCharges", "Churn"]])


if __name__ == "__main__":
    main()