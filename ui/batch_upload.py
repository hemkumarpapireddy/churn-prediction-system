import io
import json

import pandas as pd
import streamlit as st

EXCEL_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

REQUIRED_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]

# Two example rows for the template (customerID is optional)
SAMPLE_ROWS = [
    {"customerID": "C-001", "gender": "Female", "SeniorCitizen": 0, "Partner": "No",
     "Dependents": "No", "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
     "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
     "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
     "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
     "PaymentMethod": "Electronic check", "MonthlyCharges": 95.0, "TotalCharges": 190.0},
    {"customerID": "C-002", "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes",
     "Dependents": "Yes", "tenure": 60, "PhoneService": "Yes", "MultipleLines": "No",
     "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
     "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "No",
     "StreamingMovies": "No", "Contract": "Two year", "PaperlessBilling": "No",
     "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 55.0,
     "TotalCharges": 3300.0},
]


def to_excel_bytes(df):
    buffer = io.BytesIO()
    df.to_excel(buffer, index=False)
    return buffer.getvalue()


def read_upload(uploaded):
    """Read an uploaded .csv or .xlsx file into a DataFrame."""
    if uploaded.name.lower().endswith(".csv"):
        return pd.read_csv(uploaded)
    return pd.read_excel(uploaded)


def show_results(saved):
    output = saved["output"]
    st.markdown(f"**Results for:** {saved['file_name']}  "
                f"(highest risk first, so this is your call list)")

    counts = output["risk_level"].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers scored", f"{len(output):,}")
    c2.metric("High risk", f"{counts.get('High', 0):,}")
    c3.metric("Medium risk", f"{counts.get('Medium', 0):,}")
    c4.metric("Low risk", f"{counts.get('Low', 0):,}")

    if saved["errors"]:
        st.warning(f"{len(saved['errors'])} row(s) were skipped. "
                   "Fix them in your file and upload again.")
        errors = pd.DataFrame(saved["errors"])
        errors["problems"] = errors["problems"].apply(lambda p: "; ".join(p))
        errors = errors.rename(columns={"row": "Excel row", "problems": "What is wrong"})
        st.dataframe(errors, width="stretch", hide_index=True)

    levels = st.multiselect("Show risk levels", ["High", "Medium", "Low"],
                            default=["High", "Medium", "Low"])
    view = output[output["risk_level"].isin(levels)]

    wanted = ["customerID", "tenure", "Contract", "InternetService",
              "PaymentMethod", "MonthlyCharges"]
    columns = [c for c in wanted if c in view.columns] + ["risk_score", "risk_level"]
    st.dataframe(
        view[columns], width="stretch", hide_index=True,
        column_config={
            "risk_score": st.column_config.ProgressColumn(
                "Risk score", min_value=0.0, max_value=1.0, format="%.2f"),
            "risk_level": st.column_config.TextColumn("Risk level"),
        },
    )

    st.download_button("Download full results (Excel)",
                       data=to_excel_bytes(output),
                       file_name="churn_risk_results.xlsx",
                       mime=EXCEL_MIME, on_click="ignore")


def batch_tab(call_api):
    st.subheader("Score many customers at once")
    st.write("Upload an Excel or CSV file with one customer per row. "
             "Use the template so the column names are exactly right.")

    st.download_button("Download template (Excel)",
                       data=to_excel_bytes(pd.DataFrame(SAMPLE_ROWS)),
                       file_name="customer_template.xlsx", mime=EXCEL_MIME)

    uploaded = st.file_uploader("Upload your customer file", type=["xlsx", "csv"])
    if uploaded is not None:
        try:
            df = read_upload(uploaded)
        except Exception as error:
            st.error(f"Could not read the file: {error}")
            return

        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            st.error("Your file is missing these columns: " + ", ".join(missing))
            return

        st.write(f"Loaded **{len(df):,}** rows. Preview of the first 5:")
        st.dataframe(df.head(), width="stretch", hide_index=True)

        if st.button("Predict all customers", type="primary"):
            # to_json turns blank cells into null, which the API can read
            records = json.loads(df.to_json(orient="records"))
            result = call_api("POST", "/predict-batch", json={"customers": records})
            if result is None:
                return

            scored = pd.DataFrame(result["results"])
            if scored.empty:
                st.session_state.pop("batch_result", None)
                st.error("No rows could be scored.")
                errors = pd.DataFrame(result["errors"])
                errors["problems"] = errors["problems"].apply(lambda p: "; ".join(p))
                st.dataframe(errors, width="stretch", hide_index=True)
                return

            output = df.loc[scored["index"]].copy().reset_index(drop=True)
            output["risk_score"] = scored["risk_score"].values
            output["risk_level"] = scored["risk_level"].values
            output = output.sort_values("risk_score", ascending=False)

            # Keep results in session_state so they survive Streamlit re-runs
            st.session_state["batch_result"] = {
                "output": output, "errors": result["errors"],
                "file_name": uploaded.name,
            }

    saved = st.session_state.get("batch_result")
    if saved:
        st.divider()
        show_results(saved)