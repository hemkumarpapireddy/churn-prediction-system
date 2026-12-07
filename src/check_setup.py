import sys
import pandas as pd
import sklearn
import fastapi
import streamlit
import sqlite3

print("Python:", sys.version.split()[0])
print("pandas:", pd.__version__)
print("scikit-learn:", sklearn.__version__)
print("fastapi:", fastapi.__version__)
print("streamlit:", streamlit.__version__)
print("sqlite3:", sqlite3.sqlite_version)

df = pd.read_csv("data/raw/telco.csv")
print("Dataset loaded:", df.shape)