# Customer Churn Prediction System

An end-to-end project that predicts which telecom customers are likely to leave,
so a retention team can contact them early.

**Pipeline:** pandas cleaning → SQLite database → scikit-learn model → FastAPI backend → Streamlit UI

## Problem
A telecom company is losing customers. This system identifies customers at risk of
churning, shows the main patterns behind churn, and lets staff check one customer or
upload a whole Excel/CSV sheet to get a risk-ranked call list.

## Dataset
[Telco Customer Churn (IBM sample data)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
7,043 customers, 21 columns, about 26.5% churn. Note: this is a sample dataset,
not data from a real company.

## Architecture
```
telco.csv → clean_and_load.py → SQLite (customers table)
                                      │
                                      ├→ train.py → models/churn_model.joblib
                                      │
Streamlit UI ──HTTP──► FastAPI ──► model + SQLite (customers, predictions)
```
The UI never touches the model or database directly. Only the API does.

## Results (20% held-out test set, 1,409 customers)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Simple rule (month-to-month and tenure ≤ 12) | 0.735 | 0.500 | 0.545 | 0.522 | n/a |
| Logistic Regression | 0.740 | 0.507 | 0.786 | 0.616 | 0.843 |
| **Random Forest (selected)** | 0.767 | 0.544 | 0.759 | 0.634 | 0.844 |

Churn is the minority class, so accuracy is misleading: predicting "everyone stays"
already scores 73.5%. Models were compared on recall, F1 and ROC-AUC instead.
The selected model catches 284 of 374 churners and misses 90.

## Key findings (from SQL analysis)
- Month-to-month contracts churn at 42.7% vs 2.8% for two-year contracts
- Customers in their first 12 months churn at 47.4% vs 9.5% after 49+ months
- Electronic-check payers (45.3%) and fiber optic customers (41.9%) churn most

These are associations in the data, not proof of cause.

## Setup
```bash
git clone https://github.com/hemkumarpapireddy/churn-prediction-system.git
cd churn-prediction-system
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```
1. Download `telco.csv` from the Kaggle link above and place it in `data/raw/`
2. `python src/clean_and_load.py` (cleans data, builds the SQLite database)
3. `python src/train.py` (trains models, saves the best one)

## Run
Open two terminals:
```bash
uvicorn api.main:app --reload       # backend, docs at http://127.0.0.1:8000/docs
streamlit run ui/app.py             # frontend, opens at http://localhost:8501
```

## API endpoints
| Endpoint | Purpose |
|---|---|
| `POST /predict` | Risk score and level for one customer (saved to SQL) |
| `POST /predict-batch` | Score many customers; bad rows are reported, not fatal |
| `GET /customers` | Browse, filter and sort customers |
| `GET /predictions` | Recent saved predictions |
| `GET /kpis`, `GET /insights` | Numbers behind the dashboard |

## Screenshots
### Dashboard
![Dashboard](screenshots/dashboard.png)

### Single customer prediction
![Predict tab](screenshots/predict.png)

### Batch upload: risk-ranked call list
![Batch results](screenshots/batch_results.png)

### API documentation
![API docs](screenshots/api_docs.png)

## Project structure
```
├── src/        config.py, clean_and_load.py, run_queries.py, train.py
├── api/        main.py (FastAPI)
├── ui/         app.py, batch_upload.py (Streamlit)
├── data/       raw/ and processed/ (not committed)
├── database/   churn.db (generated)
└── models/     churn_model.joblib (generated)
```

## Limitations and future work
- The risk score is for ranking customers. Class weighting makes it higher than the true probability, so it should not be read as a literal chance of leaving.
- Results come from a single train/test split. Cross-validation would give a more stable estimate.
- Risk-band thresholds (0.35 and 0.65) were set by hand and could be tuned against retention cost.
- The `predictions` table has an `actual_outcome` column. Once real outcomes are known, they can be added to the training data and the model retrained.
- No login or access control, so this is a demo and not production-ready.