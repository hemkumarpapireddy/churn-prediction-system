import sqlite3
import pandas as pd

from config import DB_PATH

# Show wide tables fully instead of cutting columns
pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)


# Each query has a plain-English question and the SQL that answers it.
QUERIES = {

    "1. Overall: how many customers and what is the churn rate?": """
        SELECT COUNT(*)                      AS customers,
               SUM(Churn)                    AS churned,
               ROUND(AVG(Churn) * 100, 1)    AS churn_rate_pct
        FROM customers;
    """,

    "2. Which contract type churns the most?": """
        SELECT Contract,
               COUNT(*)                      AS customers,
               ROUND(AVG(Churn) * 100, 1)    AS churn_rate_pct
        FROM customers
        GROUP BY Contract
        ORDER BY churn_rate_pct DESC;
    """,

    "3. Do some payment methods churn more?": """
        SELECT PaymentMethod,
               COUNT(*)                      AS customers,
               ROUND(AVG(Churn) * 100, 1)    AS churn_rate_pct
        FROM customers
        GROUP BY PaymentMethod
        ORDER BY churn_rate_pct DESC;
    """,

    "4. Churn rate by internet service type": """
        SELECT InternetService,
               COUNT(*)                      AS customers,
               ROUND(AVG(Churn) * 100, 1)    AS churn_rate_pct
        FROM customers
        GROUP BY InternetService
        ORDER BY churn_rate_pct DESC;
    """,

    "5. Do new customers leave more than long-term ones? (tenure groups)": """
        SELECT CASE
                   WHEN tenure <= 12 THEN '1) 0-12 months'
                   WHEN tenure <= 24 THEN '2) 13-24 months'
                   WHEN tenure <= 48 THEN '3) 25-48 months'
                   ELSE                   '4) 49+ months'
               END                           AS tenure_group,
               COUNT(*)                      AS customers,
               ROUND(AVG(Churn) * 100, 1)    AS churn_rate_pct
        FROM customers
        GROUP BY tenure_group
        ORDER BY tenure_group;
    """,

    "6. Do churned customers pay more per month?": """
        SELECT CASE WHEN Churn = 1 THEN 'Churned' ELSE 'Stayed' END AS status,
               COUNT(*)                         AS customers,
               ROUND(AVG(MonthlyCharges), 2)    AS avg_monthly_charge,
               ROUND(AVG(tenure), 1)            AS avg_tenure_months
        FROM customers
        GROUP BY Churn;
    """,

    "7. Rule-based watchlist: top 10 current customers who look risky": """
        SELECT customerID, tenure, Contract, PaymentMethod, MonthlyCharges
        FROM customers
        WHERE Churn = 0
          AND Contract = 'Month-to-month'
          AND tenure <= 12
        ORDER BY MonthlyCharges DESC
        LIMIT 10;
    """,
}


def main():
    conn = sqlite3.connect(DB_PATH)

    for question, sql in QUERIES.items():
        print("\n" + "=" * 70)
        print(question)
        print("=" * 70)
        result = pd.read_sql(sql, conn)
        print(result.to_string(index=False))

    conn.close()


if __name__ == "__main__":
    main()