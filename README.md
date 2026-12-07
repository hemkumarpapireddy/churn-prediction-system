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

7,043 customers, 21 columns, about 26.5% churn. This is a sample dataset, not data
from a real company, so the findings illustrate the method.

## Architecture

```
telco.csv → clean_and_load.py → SQLite (customers table)
                                      │
                                      ├→ train.py → models/churn_model.joblib
                                      │
Streamlit UI ──HTTP──► FastAPI ──► model + SQLite (customers, predictions)
```

The UI never touches the model or the database directly. Only the API does.
The saved model is a single scikit-learn Pipeline (scaling + one-hot encoding +
Logistic Regression), so the API can pass raw customer values straight to it.

## Results

Model selection used 5-fold cross-validation on the training set (80%, 5,634
customers). The held-out test set (20%, 1,409 customers) was used once, at the end.

**Cross-validation (training set only)**

| Model | ROC-AUC | Recall | F1 |
|---|---|---|---|
| **Logistic Regression (selected)** | 0.845 ± 0.017 | 0.805 | 0.630 |
| Random Forest | 0.842 ± 0.019 | 0.762 | 0.637 |

The two models differ by less than the fold-to-fold spread, so they are effectively
tied. The simpler model was chosen.

**Final result on the held-out test set**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Simple rule (month-to-month and tenure ≤ 12) | 0.735 | 0.500 | 0.545 | 0.522 | n/a |
| **Logistic Regression (selected)** | 0.740 | 0.507 | 0.786 | 0.616 | 0.843 |

Churn is the minority class, so accuracy is misleading: predicting "everyone stays"
already scores 73.5%. Models were judged on ROC-AUC, recall and F1 instead. The
selected model catches 294 of 374 churners and misses 80, at the cost of 286 false
alarms.

**Other experiments** (`src/experiments.py`): gradient boosting and three engineered
features (number of add-ons, average monthly spend, price versus average) were tested
with the same cross-validation. All six combinations scored ROC-AUC between 0.841 and
0.845, within the fold-to-fold spread, so none was adopted.

## Risk bands

Customers are placed in a band from their risk score. The cut-offs come from
`src/threshold_analysis.py`, which uses cross-validated predictions on the training
set and an illustrative cost model: offer cost 50, customer value 600, and 30% of
contacted churners saved. **These three numbers are assumptions, not company data.**
Under them, the most profitable cutoff is 0.50, and the result is fairly flat between
0.45 and 0.60.

| Band | Score | Share of customers | Approx. churn rate | Suggested action |
|---|---|---|---|---|
| Low | below 0.50 | about 59% | about 9% | No contact |
| Medium | 0.50 to 0.65 | about 12% | about 32% | Contact if capacity allows |
| High | 0.65 and above | about 29% | about 60% | Priority calls |

The score ranks customers by risk. It is not a literal probability.

## Key findings (from SQL analysis)

- Month-to-month contracts churn at 42.7% vs 2.8% for two-year contracts
- Customers in their first 12 months churn at 47.4% vs 9.5% after 49+ months
- Electronic-check payers (45.3%) and fiber optic customers (41.9%) churn most

These are associations in the data, not proof of cause.

## Setup

Tested on Windows with Python 3.12.5.

```bash
git clone https://github.com/hemkumarpapireddy/churn-prediction-system.git
cd churn-prediction-system
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

1. Download `telco.csv` from the Kaggle link above and place it in `data/raw/`
2. `python src/clean_and_load.py` (cleans the data and builds the SQLite database)
3. `python src/train.py` (cross-validates the models, trains the best one, saves it)
4. Optional: `python src/run_queries.py` prints the SQL queries behind the key findings
5. Optional: `python src/experiments.py` and `python src/threshold_analysis.py`
   reproduce the extra experiments and the risk-band analysis

## Run

Open two terminals and start the API first, then the UI:

```bash
uvicorn api.main:app --reload       # backend, docs at http://127.0.0.1:8000/docs
streamlit run ui/app.py             # frontend, opens at http://localhost:8501
```

If you retrain the model, restart the API so it loads the new file.

## API endpoints

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Risk score and band for one customer (saved to SQL) |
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
├── src/        config.py, clean_and_load.py, run_queries.py, train.py,
│               features.py, experiments.py, threshold_analysis.py, check_setup.py
├── api/        main.py (FastAPI)
├── ui/         app.py, batch_upload.py (Streamlit)
├── data/       raw/ and processed/ (not committed)
├── database/   churn.db (generated)
└── models/     churn_model.joblib (generated)
```

## Limitations and future work

- The risk score ranks customers. Class weighting pushes scores above true
  probabilities, so it should not be read as a literal chance of leaving.
- The test result comes from one 80/20 split. Cross-validation shows ROC-AUC varying
  by about ±0.017 between folds, so small differences between models should not be
  over-read.
- The risk bands depend on illustrative cost assumptions. With a real offer cost,
  customer value and save rate, rerun `threshold_analysis.py` to recalculate them.
- In the single-customer form, total charges are estimated as tenure × monthly
  charges unless entered manually.
- The data is an IBM sample, so the findings illustrate the method and do not describe
  a real company.
- The `predictions` table has an `actual_outcome` column. Once real outcomes are known,
  they can be added to the training data and the model retrained.
- No login or access control, so this is a demo and not production-ready.
