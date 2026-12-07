from pathlib import Path

# Project root = the folder that contains src/, data/, database/ ...
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_CSV = BASE_DIR / "data" / "raw" / "telco.csv"
CLEAN_CSV = BASE_DIR / "data" / "processed" / "telco_clean.csv"
DB_PATH = BASE_DIR / "database" / "churn.db"
MODEL_PATH = BASE_DIR / "models" / "churn_model.joblib"