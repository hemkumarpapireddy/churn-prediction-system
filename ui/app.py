import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from batch_upload import batch_tab

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")

# Allowed values (must match the API exactly)
YES_NO = ["No", "Yes"]
CONTRACTS = ["Month-to-month", "One year", "Two year"]
INTERNET = ["DSL", "Fiber optic", "No"]
PAYMENTS = ["Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"]


# ---------- Helper: talk to the API ----------
def call_api(method, path, **kwargs):
    """Send a request to FastAPI. Show a friendly error instead of crashing."""
    try:
        response = requests.request(method, f"{API_URL}{path}", timeout=10, **kwargs)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach the API. Start it with: uvicorn api.main:app --reload")
    except requests.exceptions.HTTPError:
        st.error(f"API rejected the request ({response.status_code}): {response.text}")
    return None


# ---------- Tab 1: Dashboard ----------
# ---------- Tab 1: Dashboard ----------
ABOVE = "Above company average"
BELOW = "Below company average"


def churn_bar_chart(rows, title, overall_rate):
    """One clear bar chart: % of customers who left, per group."""
    df = pd.DataFrame(rows)

    # Label under each bar shows the group name AND how many customers it has
    df["label"] = df["category"] + "<br>(" + df["customers"].map("{:,}".format) + " customers)"
    df["status"] = df["churn_rate_pct"].apply(lambda r: ABOVE if r > overall_rate else BELOW)

    fig = px.bar(
        df, x="label", y="churn_rate_pct", color="status", text="churn_rate_pct",
        color_discrete_map={ABOVE: "#D64545", BELOW: "#4A7FB5"},
        hover_data={"customers": ":,", "churned": ":,", "label": False,
                    "status": False, "churn_rate_pct": False},
        title=title,
    )
    fig.update_traces(texttemplate="%{text}%", textposition="outside", cliponaxis=False)

    # Keep the bars in the order we sent them (the color split can shuffle them)
    fig.update_xaxes(categoryorder="array", categoryarray=df["label"].tolist(), title="")

    # Dashed line = company average, so every bar has a reference
    fig.add_hline(y=overall_rate, line_dash="dash", line_color="gray",
                  annotation_text=f"Company average: {overall_rate}%",
                  annotation_position="top left")

    top = max(df["churn_rate_pct"].max(), overall_rate)
    fig.update_yaxes(title="% of customers who left", range=[0, top * 1.3], ticksuffix="%")
    fig.update_layout(height=420, legend_title_text="", legend_orientation="h",
                      legend_y=-0.3, margin=dict(t=60, b=20))
    return fig


def key_finding(rows, name):
    """Write one plain-English sentence from a chart's data."""
    df = pd.DataFrame(rows)
    high = df.loc[df["churn_rate_pct"].idxmax()]
    low = df.loc[df["churn_rate_pct"].idxmin()]
    return (f"**{name}:** customers on **{high['category']}** leave the most "
            f"({high['churn_rate_pct']}%) and **{low['category']}** the least "
            f"({low['churn_rate_pct']}%).")


def dashboard_tab():
    kpis = call_api("GET", "/kpis")
    insights = call_api("GET", "/insights")
    if kpis is None or insights is None:
        return

    overall = kpis["churn_rate_pct"]

    # Row 1: headline numbers
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total customers", f"{kpis['customers']:,}")
    c2.metric("Customers who left", f"{kpis['churned']:,}")
    c3.metric("Overall churn rate", f"{overall}%")
    c4.metric("Average monthly bill", f"${kpis['avg_monthly_charge']}")

    # How to read the charts
    st.info(
        "**How to read the charts:** each bar shows the share of customers in that group "
        "who left. **Red** bars are above the company average (dashed line), **blue** bars "
        "are below it. The number under each bar is how many customers are in the group."
    )

    # Row 2 and 3: four charts, two per row
    left, right = st.columns(2)
    with left:
        st.plotly_chart(churn_bar_chart(
            insights["contract"], "Which contract type do customers leave?", overall),
            width="stretch")
    with right:
        st.plotly_chart(churn_bar_chart(
            insights["tenure"], "Do new customers leave more than long-term ones?", overall),
            width="stretch")

    left, right = st.columns(2)
    with left:
        st.plotly_chart(churn_bar_chart(
            insights["internet_service"], "Which internet service has the most churn?", overall),
            width="stretch")
    with right:
        st.plotly_chart(churn_bar_chart(
            insights["payment_method"], "Which payment method has the most churn?", overall),
            width="stretch")

    # Plain-English summary
    st.subheader("Key findings")
    st.markdown("\n".join([
        "- " + key_finding(insights["contract"], "Contract"),
        "- " + key_finding(insights["tenure"], "Tenure"),
        "- " + key_finding(insights["internet_service"], "Internet service"),
        "- " + key_finding(insights["payment_method"], "Payment method"),
    ]))
    st.caption("These bars show patterns in the data. They do not prove that one thing "
               "causes customers to leave.")


# ---------- Tab 2: Customers ----------
def customers_tab():
    st.subheader("Browse customers")
    col1, col2, col3, col4 = st.columns(4)
    contract = col1.selectbox("Contract", ["All"] + CONTRACTS)
    sort_by = col2.selectbox("Sort by",
                             ["MonthlyCharges", "tenure", "TotalCharges", "customerID"])
    descending = col3.checkbox("Highest first", value=True)
    limit = col4.slider("Rows", 5, 200, 50)

    params = {"sort_by": sort_by, "descending": str(descending).lower(), "limit": limit}
    if contract != "All":
        params["contract"] = contract

    rows = call_api("GET", "/customers", params=params)
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


# ---------- Tab 3: Predict ----------
def show_result(result):
    score, level = result["risk_score"], result["risk_level"]
    message = f"Risk level: {level}   (risk score {score:.2f})"
    if level == "High":
        st.error(message)
    elif level == "Medium":
        st.warning(message)
    else:
        st.success(message)
    st.progress(min(max(score, 0.0), 1.0))
    st.caption("The score is for ranking customers by risk. "
               "It is not the literal chance that the customer will leave.")


def predict_tab():
    st.subheader("Check a customer's churn risk")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Profile**")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", YES_NO)
        partner = st.selectbox("Has partner", YES_NO)
        dependents = st.selectbox("Has dependents", YES_NO)
        tenure = st.number_input("Tenure (months)", 0, 100, 12)

    with col2:
        st.markdown("**Services**")
        phone = st.selectbox("Phone service", ["Yes", "No"])
        multiple = st.selectbox("Multiple lines", YES_NO)
        internet = st.selectbox("Internet service", INTERNET)
        security = st.selectbox("Online security", YES_NO)
        backup = st.selectbox("Online backup", YES_NO)
        protection = st.selectbox("Device protection", YES_NO)
        tech = st.selectbox("Tech support", YES_NO)
        tv = st.selectbox("Streaming TV", YES_NO)
        movies = st.selectbox("Streaming movies", YES_NO)

    with col3:
        st.markdown("**Contract and billing**")
        contract = st.selectbox("Contract", CONTRACTS)
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        payment = st.selectbox("Payment method", PAYMENTS)
        monthly = st.number_input("Monthly charges ($)", 0.0, 200.0, 70.0, step=0.5)
        manual = st.checkbox("Enter total charges manually")
        if manual:
            total = st.number_input("Total charges ($)", 0.0, 20000.0,
                                    float(tenure * monthly))
        else:
            total = round(tenure * monthly, 2)
            st.caption(f"Total charges estimated as tenure x monthly = ${total}")

    if st.button("Predict churn risk", type="primary"):
        payload = {
            "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": partner, "Dependents": dependents, "tenure": int(tenure),
            "PhoneService": phone, "MultipleLines": multiple,
            "InternetService": internet, "OnlineSecurity": security,
            "OnlineBackup": backup, "DeviceProtection": protection,
            "TechSupport": tech, "StreamingTV": tv, "StreamingMovies": movies,
            "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": float(monthly),
            "TotalCharges": float(total),
        }
        result = call_api("POST", "/predict", json=payload)
        if result:
            show_result(result)

    st.divider()
    st.markdown("**Recent predictions**")
    rows = call_api("GET", "/predictions", params={"limit": 10})
    if rows:
        df = pd.DataFrame(rows)[["created_at", "tenure", "contract", "internet_service",
                                 "payment_method", "monthly_charges",
                                 "risk_score", "risk_level"]]
        df=df.rename(columns={
            "created_at": "Created", "tenure": "Tenure", "contract": "Contract",
            "internet_service": "Internet service", "payment_method": "Payment method",
            "monthly_charges": "Monthly charges", "risk_score": "Risk score",
            "risk_level": "Risk level"
        })
        st.dataframe(df, width="stretch", hide_index=True)
    else:
        st.info("No predictions yet. Make one above.")


# ---------- Page layout ----------
def main():
    st.title("📉 Customer Churn Predictor")
    st.caption("Find customers who are likely to leave, so the retention team can act early.")

    tab1, tab2, tab3, tab4 = st.tabs(["Dashboard", "Customers", "Predict", "Batch upload"])
    with tab1:
        dashboard_tab()
    with tab2:
        customers_tab()
    with tab3:
        predict_tab()
    with tab4:
        batch_tab(call_api)
main()