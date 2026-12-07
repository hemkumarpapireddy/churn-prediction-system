import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, ValidationError

# Let this file import config.py from the src/ folder
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from config import DB_PATH, MODEL_PATH  # noqa: E402

# ---------- Settings ----------
LOW_LIMIT = 0.35      # score below this  -> Low risk
HIGH_LIMIT = 0.65     # score at/above    -> High risk, in between -> Medium
SORTABLE_COLUMNS = {"customerID", "tenure", "MonthlyCharges", "TotalCharges"}

# ---------- Load the model ONCE when the server starts ----------
model = joblib.load(MODEL_PATH)
FEATURE_ORDER = list(model.feature_names_in_)

app = FastAPI(title="Customer Churn API", version="1.0")


# ---------- Input / output shapes (validation) ----------
YesNo = Literal["Yes", "No"]


class CustomerInput(BaseModel):
    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=100, description="Months as a customer")
    PhoneService: YesNo
    MultipleLines: YesNo
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: YesNo
    OnlineBackup: YesNo
    DeviceProtection: YesNo
    TechSupport: YesNo
    StreamingTV: YesNo
    StreamingMovies: YesNo
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


class PredictionResponse(BaseModel):
    risk_score: float
    risk_level: str


# ---------- Database helpers ----------
def run_query(sql, params=()):
    """Run a SELECT and return a DataFrame."""
    conn = sqlite3.connect(DB_PATH)
    try:
        return pd.read_sql(sql, conn, params=params)
    finally:
        conn.close()


def init_predictions_table():
    """Create the predictions table the first time the server runs."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at      TEXT,
            tenure          INTEGER,
            contract        TEXT,
            internet_service TEXT,
            payment_method  TEXT,
            monthly_charges REAL,
            risk_score      REAL,
            risk_level      TEXT,
            actual_outcome  INTEGER,      -- stays empty until we learn the truth
            input_json      TEXT
        )
    """)
    conn.commit()
    conn.close()


def save_prediction(customer, score, level):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """INSERT INTO predictions
           (created_at, tenure, contract, internet_service, payment_method,
            monthly_charges, risk_score, risk_level, input_json)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (datetime.now().isoformat(timespec="seconds"),
         customer.tenure, customer.Contract, customer.InternetService,
         customer.PaymentMethod, customer.MonthlyCharges,
         score, level, json.dumps(customer.model_dump())),
    )
    conn.commit()
    conn.close()


def risk_band(score):
    if score < LOW_LIMIT:
        return "Low"
    if score < HIGH_LIMIT:
        return "Medium"
    return "High"

# ---------- Batch helpers ----------
MAX_BATCH_ROWS = 10000
NO_SERVICE_COLUMNS = ["MultipleLines", "OnlineSecurity", "OnlineBackup",
                      "DeviceProtection", "TechSupport", "StreamingTV",
                      "StreamingMovies"]


class BatchRequest(BaseModel):
    customers: list[dict]


def clean_raw_row(raw):
    """Apply the same cleaning rules we used when training the model."""
    row = {str(k).strip(): (v.strip() if isinstance(v, str) else v)
           for k, v in raw.items()}

    # "No internet service" / "No phone service" simply mean "No"
    for col in NO_SERVICE_COLUMNS:
        if row.get(col) in ("No internet service", "No phone service"):
            row[col] = "No"

    # Spreadsheets often store whole numbers as 12.0; turn them back into 12
    for col in ("SeniorCitizen", "tenure"):
        value = row.get(col)
        if isinstance(value, float) and value.is_integer():
            row[col] = int(value)

    # Brand-new customers (tenure 0) have no total yet -> 0, as in training
    if row.get("TotalCharges") in (None, "") and row.get("tenure") == 0:
        row["TotalCharges"] = 0.0
    return row


def save_predictions_many(rows):
    """Save many predictions in one go."""
    conn = sqlite3.connect(DB_PATH)
    conn.executemany(
        """INSERT INTO predictions
           (created_at, tenure, contract, internet_service, payment_method,
            monthly_charges, risk_score, risk_level, input_json)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        rows,
    )
    conn.commit()
    conn.close()

init_predictions_table()


# ---------- Endpoints ----------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerInput):
    row = pd.DataFrame([customer.model_dump()])[FEATURE_ORDER]
    score = round(float(model.predict_proba(row)[0, 1]), 3)
    level = risk_band(score)
    save_prediction(customer, score, level)
    return {"risk_score": score, "risk_level": level}

@app.post("/predict-batch")
def predict_batch(request: BatchRequest):
    if len(request.customers) == 0:
        raise HTTPException(400, "The file has no rows.")
    if len(request.customers) > MAX_BATCH_ROWS:
        raise HTTPException(400, f"Too many rows. The maximum is {MAX_BATCH_ROWS}.")

    # 1. Clean and validate each row on its own
    valid, errors = [], []
    for position, raw in enumerate(request.customers):
        try:
            valid.append((position, CustomerInput(**clean_raw_row(raw))))
        except ValidationError as error:
            problems = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
                        for e in error.errors()]
            # +2 because Excel row 1 is the header and our list starts at 0
            errors.append({"row": position + 2, "problems": problems})

    # 2. Predict all valid rows at once
    results = []
    if valid:
        frame = pd.DataFrame([c.model_dump() for _, c in valid])[FEATURE_ORDER]
        scores = model.predict_proba(frame)[:, 1]

        now = datetime.now().isoformat(timespec="seconds")
        db_rows = []
        for (position, customer), score in zip(valid, scores):
            score = round(float(score), 3)
            level = risk_band(score)
            results.append({"index": position, "risk_score": score, "risk_level": level})
            db_rows.append((now, customer.tenure, customer.Contract,
                            customer.InternetService, customer.PaymentMethod,
                            customer.MonthlyCharges, score, level,
                            json.dumps(customer.model_dump())))
        save_predictions_many(db_rows)

    return {"total_rows": len(request.customers), "predicted": len(results),
            "failed": len(errors), "results": results, "errors": errors}


@app.get("/customers")
def customers(
    contract: str | None = None,
    sort_by: str = "MonthlyCharges",
    descending: bool = True,
    limit: int = Query(50, ge=1, le=500),
):
    if sort_by not in SORTABLE_COLUMNS:
        raise HTTPException(400, f"sort_by must be one of {sorted(SORTABLE_COLUMNS)}")

    sql = "SELECT * FROM customers"
    params = []
    if contract:
        sql += " WHERE Contract = ?"
        params.append(contract)
    sql += f" ORDER BY {sort_by} {'DESC' if descending else 'ASC'} LIMIT ?"
    params.append(limit)

    return run_query(sql, tuple(params)).to_dict(orient="records")


@app.get("/predictions")
def recent_predictions(limit: int = Query(10, ge=1, le=100)):
    df = run_query("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,))
    return df.to_dict(orient="records")


@app.get("/kpis")
def kpis():
    total = run_query("""
        SELECT COUNT(*) AS customers,
               SUM(Churn) AS churned,
               ROUND(AVG(Churn) * 100, 1) AS churn_rate_pct,
               ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charge
        FROM customers
    """).iloc[0]

    by_contract = run_query("""
        SELECT Contract AS contract,
               ROUND(AVG(Churn) * 100, 1) AS churn_rate_pct
        FROM customers GROUP BY Contract ORDER BY churn_rate_pct DESC
    """)

    return {
        "customers": int(total["customers"]),
        "churned": int(total["churned"]),
        "churn_rate_pct": float(total["churn_rate_pct"]),
        "avg_monthly_charge": float(total["avg_monthly_charge"]),
        "churn_by_contract": by_contract.to_dict(orient="records"),
    }
# Columns we group by. These are fixed names written by us, never user input,
# so putting them into the SQL text is safe.
INSIGHT_COLUMNS = {
    "contract": "Contract",
    "internet_service": "InternetService",
    "payment_method": "PaymentMethod",
}


@app.get("/insights")
def insights():
    """Churn rate and group size for each chart on the dashboard."""
    result = {}

    for key, column in INSIGHT_COLUMNS.items():
        df = run_query(f"""
            SELECT {column}                       AS category,
                   COUNT(*)                       AS customers,
                   SUM(Churn)                     AS churned,
                   ROUND(AVG(Churn) * 100, 1)     AS churn_rate_pct
            FROM customers
            GROUP BY {column}
            ORDER BY churn_rate_pct DESC
        """)
        result[key] = df.to_dict(orient="records")

    tenure = run_query("""
        SELECT CASE
                   WHEN tenure <= 12 THEN '0-12 months'
                   WHEN tenure <= 24 THEN '13-24 months'
                   WHEN tenure <= 48 THEN '25-48 months'
                   ELSE                   '49+ months'
               END                                AS category,
               COUNT(*)                           AS customers,
               SUM(Churn)                         AS churned,
               ROUND(AVG(Churn) * 100, 1)         AS churn_rate_pct
        FROM customers
        GROUP BY category
        ORDER BY MIN(tenure)
    """)
    result["tenure"] = tenure.to_dict(orient="records")

    return result