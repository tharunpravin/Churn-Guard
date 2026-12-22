"""
ChurnGuard: customer churn risk dashboard.

Shows which customers are most likely to leave and why (SHAP), lets visitors try
"what-if" predictions, and scores uploaded CSV files.

Files used:  models/churn_model.pkl, models/encoders.pkl, data/Telco_churn.csv, style.css
"""

import html
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
if not (BASE_DIR / "models").exists():
    BASE_DIR = BASE_DIR.parent
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"
ENCODERS_PATH = BASE_DIR / "models" / "encoders.pkl"
DATA_PATH = BASE_DIR / "data" / "Telco_churn.csv"
SAMPLE_PATH = BASE_DIR / "test_sample.csv"
REPO_URL = "https://github.com/tharunpravin/Churn-Guard"

# Risk bands, applied to the model's real churn probability (no random noise).
HIGH_T, MED_T = 0.60, 0.35
# Same split as src/train.py, so accuracy is measured only on customers the model never saw.
SPLIT = {"test_size": 0.2, "random_state": 42}

FEATURE_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges",
]
CATEGORICAL_COLUMNS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]
FRIENDLY_NAMES = {
    "gender": "Gender", "SeniorCitizen": "Senior citizen", "Partner": "Has a partner",
    "Dependents": "Has dependents", "tenure": "Tenure", "PhoneService": "Phone service",
    "MultipleLines": "Multiple lines", "InternetService": "Internet service",
    "OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection", "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies",
    "Contract": "Contract", "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Payment method", "MonthlyCharges": "Monthly charges",
    "TotalCharges": "Total charges",
}

st.set_page_config(page_title="ChurnGuard", layout="wide", initial_sidebar_state="collapsed")

css_path = Path(__file__).resolve().parent / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Model, data, scoring
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model_bundle():
    model = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENCODERS_PATH)
    explainer = shap.TreeExplainer(model)
    return model, encoders, explainer


model, encoders, explainer = load_model_bundle()


@st.cache_data
def totalcharges_median() -> float:
    """src/train.py fills blank TotalCharges with the median; do the same here."""
    return float(pd.to_numeric(pd.read_csv(DATA_PATH)["TotalCharges"], errors="coerce").median())


def encode_features(df: pd.DataFrame, encoders) -> pd.DataFrame:
    df = df.copy()
    for column in FEATURE_COLUMNS:
        if column not in df.columns:
            df[column] = None
    df = df[FEATURE_COLUMNS].copy()
    for column in CATEGORICAL_COLUMNS:
        if column in encoders:
            df[column] = df[column].fillna("Unknown").astype(str)
            df[column] = df[column].apply(
                lambda v: v if v in encoders[column].classes_ else encoders[column].classes_[0]
            )
            df[column] = encoders[column].transform(df[column])
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0).astype(int)
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0).astype(int)
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0.0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(totalcharges_median())
    return df


def risk_band(p: float) -> str:
    if p >= HIGH_T:
        return "High"
    if p >= MED_T:
        return "Medium"
    return "Low"


@st.cache_data
def load_scored_dataset():
    raw_df = pd.read_csv(DATA_PATH)
    feature_df = encode_features(raw_df, encoders)
    raw_df = raw_df.copy()
    raw_df["Prob"] = model.predict_proba(feature_df)[:, 1]
    raw_df["Risk"] = raw_df["Prob"].apply(risk_band)
    return raw_df, feature_df


@st.cache_data
def holdout_metrics() -> dict:
    """Accuracy on the 20% of customers the model never saw during training."""
    df = pd.read_csv(DATA_PATH)
    y = df["Churn"].map({"Yes": 1, "No": 0})
    X = encode_features(df.drop(columns=["Churn"]), encoders)
    _, X_test, _, y_test = train_test_split(X, y, stratify=y, **SPLIT)
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    return {
        "n": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, preds)),
        "recall": float(recall_score(y_test, preds)),
        "auc": float(roc_auc_score(y_test, probs)),
    }


def shap_for(features: pd.DataFrame) -> np.ndarray:
    """Per-feature contribution (in probability points) to this customer's churn score."""
    values = explainer(features).values[0]
    return values[:, 1] if values.ndim == 2 else values


BASE_SCORE = float(np.atleast_1d(explainer.expected_value)[-1])

scored, feature_df = load_scored_dataset()
metrics = holdout_metrics()
total = len(scored)
high = scored[scored["Prob"] >= HIGH_T]
high_count = len(high)
high_revenue = float(high["MonthlyCharges"].sum())
revenue_share = high_revenue / float(scored["MonthlyCharges"].sum())


# ---------------------------------------------------------------------------
# HTML helpers
# ---------------------------------------------------------------------------
def compact(markup: str) -> str:
    """Strip indentation and blank lines so Streamlit's markdown parser never
    mistakes indented HTML for a code block."""
    return "".join(line.strip() for line in markup.splitlines())


def fmt_value(col: str, v) -> str:
    if pd.isna(v):
        return "Unknown"
    if col == "tenure":
        n = int(v)
        return f"{n} month" + ("" if n == 1 else "s")
    if col == "MonthlyCharges":
        return f"${float(v):,.2f} a month"
    if col == "TotalCharges":
        return f"${float(v):,.0f} so far"
    if col == "SeniorCitizen":
        return "Yes" if int(v) == 1 else "No"
    return str(v)


def render_score(p: float) -> str:
    band = risk_band(p)
    return (
        f'<div class="score"><span class="score-num">{p:.0%}</span>'
        f'<span class="score-band band-{band.lower()}">{band} risk</span></div>'
    )


def render_ruler(p: float) -> str:
    """The signature element: a ruler with Low / Medium / High zones and a marker for this score."""
    pct = min(max(p * 100, 0.8), 99.2)
    return compact(
        f"""
        <div class="ruler" role="img" aria-label="Churn probability {p:.0%}, {risk_band(p).lower()} risk">
            <div class="ruler-track">
                <span class="seg seg-low" style="width:{MED_T * 100:.0f}%"></span>
                <span class="seg seg-med" style="width:{(HIGH_T - MED_T) * 100:.0f}%"></span>
                <span class="seg seg-high" style="width:{(1 - HIGH_T) * 100:.0f}%"></span>
                <span class="ruler-marker" style="left:{pct:.1f}%"></span>
            </div>
            <div class="ruler-scale">
                <span style="left:0%">0%</span>
                <span style="left:{MED_T * 100:.0f}%">{MED_T:.0%}</span>
                <span style="left:{HIGH_T * 100:.0f}%">{HIGH_T:.0%}</span>
                <span style="left:100%">100%</span>
            </div>
        </div>
        """
    )


def render_drivers(shap_vals: np.ndarray, raw_row, top_n: int = 5) -> str:
    order = np.argsort(np.abs(shap_vals))[::-1][:top_n]
    max_abs = max(abs(float(shap_vals[i])) for i in order) or 1.0

    top = order[0]
    top_name = FRIENDLY_NAMES[FEATURE_COLUMNS[top]]
    top_val = html.escape(fmt_value(FEATURE_COLUMNS[top], raw_row[FEATURE_COLUMNS[top]]))
    if shap_vals[top] > 0:
        headline = f"The biggest push toward leaving is <b>{top_name}</b> ({top_val})."
    else:
        headline = f"The strongest sign this customer will stay is <b>{top_name}</b> ({top_val})."

    rows = ""
    for i in order:
        col = FEATURE_COLUMNS[i]
        v = float(shap_vals[i])
        direction = "up" if v > 0 else "down"
        half = abs(v) / max_abs * 50
        style = f"left:50%;width:{half:.1f}%" if v > 0 else f"left:{50 - half:.1f}%;width:{half:.1f}%"
        pts = abs(v) * 100
        num = f"{pts:.0f}" if pts >= 10 else f"{pts:.1f}"
        sign = "+" if v > 0 else "\u2212"
        rows += (
            '<div class="drv">'
            f'<div class="drv-label"><span class="drv-name">{FRIENDLY_NAMES[col]}</span>'
            f'<span class="drv-val">{html.escape(fmt_value(col, raw_row[col]))}</span></div>'
            f'<div class="drv-bar" aria-hidden="true"><span class="drv-fill drv-{direction}" style="{style}"></span></div>'
            f'<div class="drv-num drv-num-{direction}">{sign}{num} pts</div>'
            "</div>"
        )
    return (
        f'<p class="drv-headline">{headline}</p>'
        '<div class="drv-legend"><span></span><div><span>Lowers risk</span><span>Raises risk</span></div><span></span></div>'
        f'<div class="drivers">{rows}</div>'
        f'<p class="drv-note">Each bar shows how many percentage points that detail moves the score, '
        f"starting from the model's average of {BASE_SCORE:.0%}.</p>"
    )


# ---------------------------------------------------------------------------
# Header + headline numbers
# ---------------------------------------------------------------------------
st.markdown(
    compact(
        f"""
        <div class="top">
            <div>
                <div class="top-title" role="heading" aria-level="1">ChurnGuard</div>
                <div class="top-sub">Find the customers most likely to leave, and see why.</div>
            </div>
            <div class="top-meta"><span>Random Forest model</span><span>{total:,} customers scored</span></div>
        </div>
        <div class="kpis">
            <div class="kpi">
                <div class="kpi-label">Customers at high risk</div>
                <div class="kpi-num">{high_count:,}</div>
                <div class="kpi-note">{high_count / total:.1%} of all customers scored</div>
            </div>
            <div class="kpi">
                <div class="kpi-label">Monthly revenue they represent</div>
                <div class="kpi-num">${high_revenue:,.0f}</div>
                <div class="kpi-note">{revenue_share:.0%} of all monthly charges</div>
            </div>
            <div class="kpi">
                <div class="kpi-label">Model accuracy</div>
                <div class="kpi-num">{metrics["accuracy"]:.1%}</div>
                <div class="kpi-note">Measured on {metrics["n"]:,} customers it never saw. Catches {metrics["recall"]:.0%} of those who churn (AUC {metrics["auc"]:.2f}).</div>
            </div>
        </div>
        """
    ),
    unsafe_allow_html=True,
)

tab_risk, tab_try = st.tabs(["Customer risk", "Try a prediction"])

# ---------------------------------------------------------------------------
# Tab 1: ranked customers + explanation
# ---------------------------------------------------------------------------
with tab_risk:
    left, right = st.columns([1.55, 1], gap="large")

    with left:
        st.markdown('<div class="sec-title">Customers ranked by churn risk</div>', unsafe_allow_html=True)
        f_search, f_band = st.columns([1, 1.5], vertical_alignment="center")
        with f_search:
            search = st.text_input(
                "Search by customer ID", placeholder="Search customer ID",
                label_visibility="collapsed", key="search",
            )
        with f_band:
            band_filter = st.radio(
                "Risk level", ["All", "High", "Medium", "Low"], horizontal=True,
                label_visibility="collapsed", key="band_filter",
            )

        view = scored.sort_values("Prob", ascending=False, kind="mergesort")  # stable: ties keep file order
        if search.strip():
            view = view[view["customerID"].astype(str).str.contains(search.strip(), case=False, na=False, regex=False)]
        if band_filter != "All":
            view = view[view["Risk"] == band_filter]

        selected_label = None
        if view.empty:
            st.info("No customers match. Clear the search, or choose a different risk level.")
        else:
            display = pd.DataFrame(
                {
                    "Customer": view["customerID"].values,
                    "Churn probability": (view["Prob"].values * 100).round(1),
                    "Risk": view["Risk"].values,
                    "Tenure": view["tenure"].values,
                    "Monthly": view["MonthlyCharges"].values,
                }
            )
            event = st.dataframe(
                display,
                key="customer_table",
                on_select="rerun",
                selection_mode="single-row",
                hide_index=True,
                use_container_width=True,
                height=440,
                column_config={
                    "Customer": st.column_config.TextColumn(width="small"),
                    "Tenure": st.column_config.NumberColumn(format="%d mo", width="small"),
                    "Monthly": st.column_config.NumberColumn(format="$%.2f", width="small"),
                    "Churn probability": st.column_config.ProgressColumn(
                        format="%.0f%%", min_value=0, max_value=100, width="medium"
                    ),
                    "Risk": st.column_config.TextColumn(width="small"),
                },
            )
            rows = event.selection.rows
            pos = rows[0] if rows and rows[0] < len(view) else 0
            selected_label = view.index[pos]
            noun = "customer" if len(view) == 1 else "customers"
            st.caption(
                f"{len(view):,} {noun} shown. Click a row to see why that customer is scored this way, "
                "or click a column heading to sort."
            )

    with right:
        if selected_label is not None:
            row = scored.loc[selected_label]
            shap_vals = shap_for(feature_df.loc[[selected_label]])
            # The card is plain HTML (not st.container): Streamlit sizes the content of a keyed
            # container in pixels and ignores its padding, which made the text spill past the border.
            st.markdown(
                '<div class="panel">'
                + compact(
                    f"""
                    <div class="d-label">Selected customer</div>
                    <div class="d-id">{html.escape(str(row["customerID"]))}</div>
                    <div class="d-facts">
                        <div><span>Tenure</span><b>{html.escape(fmt_value("tenure", row["tenure"]))}</b></div>
                        <div><span>Monthly charges</span><b>${row["MonthlyCharges"]:,.2f}</b></div>
                        <div><span>Contract</span><b>{html.escape(str(row["Contract"]))}</b></div>
                    </div>
                    {render_score(float(row["Prob"]))}
                    {render_ruler(float(row["Prob"]))}
                    <div class="d-sub">Why this score</div>
                    """
                )
                + render_drivers(shap_vals, row)
                + "</div>",
                unsafe_allow_html=True,
            )

# ---------------------------------------------------------------------------
# Tab 2: what-if + batch scoring
# ---------------------------------------------------------------------------
def options(col: str) -> list:
    return list(encoders[col].classes_)


def pick(label: str, col: str, default: str, key: str) -> str:
    opts = options(col)
    return st.selectbox(label, opts, index=opts.index(default) if default in opts else 0, key=key)


with tab_try:
    st.markdown('<div class="sec-title">What-if prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sec-sub">Change an account and watch the score and its explanation move. '
        "Details not shown here are held at typical values.</p>",
        unsafe_allow_html=True,
    )
    c_in, c_out = st.columns([1, 1.1], gap="large")
    with c_in:
        tenure = st.slider("Tenure (months)", 0, 72, 12, key="m_tenure")
        monthly = st.slider("Monthly charges ($)", 18.0, 120.0, 70.0, step=0.5, key="m_monthly")
        contract = pick("Contract", "Contract", "Month-to-month", "m_contract")
        with st.expander("More account details"):
            internet = pick("Internet service", "InternetService", "Fiber optic", "m_internet")
            tech = pick("Tech support", "TechSupport", "No", "m_tech")
            security = pick("Online security", "OnlineSecurity", "No", "m_security")
            payment = pick("Payment method", "PaymentMethod", "Electronic check", "m_payment")
            paperless = pick("Paperless billing", "PaperlessBilling", "Yes", "m_paperless")
            senior = st.selectbox("Senior citizen", ["No", "Yes"], key="m_senior")

    manual_raw = {
        "gender": "Female", "SeniorCitizen": 1 if senior == "Yes" else 0, "Partner": "Yes",
        "Dependents": "No", "tenure": tenure, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": internet, "OnlineSecurity": security, "OnlineBackup": "Yes",
        "DeviceProtection": "No", "TechSupport": tech, "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly,
        "TotalCharges": monthly * max(tenure, 1),
    }
    manual_features = encode_features(pd.DataFrame([manual_raw]), encoders)
    manual_prob = float(model.predict_proba(manual_features)[0][1])
    manual_shap = shap_for(manual_features)

    with c_out:
        st.markdown(
            '<div class="panel">'
            + compact(
                f"""
                <div class="d-label">Predicted churn probability</div>
                {render_score(manual_prob)}
                {render_ruler(manual_prob)}
                <div class="d-sub">Why this score</div>
                """
            )
            + render_drivers(manual_shap, manual_raw)
            + "</div>",
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sec-title sec-gap">Score a file of customers</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sec-sub">Upload a CSV with one row per customer, using the same 19 columns as the Telco dataset.</p>',
        unsafe_allow_html=True,
    )
    if SAMPLE_PATH.exists():
        st.download_button(
            "Download a sample file", SAMPLE_PATH.read_bytes(), file_name="churnguard_sample.csv",
            mime="text/csv", key="dl_sample",
        )
    uploaded = st.file_uploader("Upload customer CSV", type=["csv"], label_visibility="collapsed", key="batch_upload")
    if uploaded is not None:
        batch_df = None
        try:
            batch_df = pd.read_csv(uploaded)
        except Exception:
            st.error("That file couldn't be read as a CSV. Check that it's comma-separated and saved as .csv.")
        if batch_df is not None:
            missing = [c for c in FEATURE_COLUMNS if c not in batch_df.columns]
            if batch_df.empty:
                st.error("That file has no rows to score.")
            elif missing:
                st.error(f"Your file is missing {len(missing)} required column(s): {', '.join(missing)}.")
            else:
                probs = model.predict_proba(encode_features(batch_df, encoders))[:, 1]
                results = batch_df.copy()
                results["Churn probability"] = (probs * 100).round(1)
                results["Risk"] = [risk_band(p) for p in probs]
                st.success(f"Scored {len(results):,} customers. {int((probs >= HIGH_T).sum()):,} are at high risk.")
                st.dataframe(
                    results, use_container_width=True, hide_index=True,
                    column_config={
                        "Churn probability": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100)
                    },
                )
                st.download_button(
                    "Download scored file", results.to_csv(index=False).encode("utf-8"),
                    file_name="churnguard_scored.csv", mime="text/csv", key="dl_scored",
                )

# ---------------------------------------------------------------------------
# Footer: how to read the numbers
# ---------------------------------------------------------------------------
st.markdown(
    compact(
        f"""
        <div class="about">
            <div class="about-title">How to read these numbers</div>
            <p>Risk levels come straight from the model's churn probability: High is {HIGH_T:.0%} or more,
            Medium is {MED_T:.0%} to {HIGH_T:.0%}, Low is below {MED_T:.0%}. The model is a Random Forest trained on 80% of the
            Telco customer sample. Accuracy is measured only on the other 20%. The ranked list scores every customer
            in the sample, including those the model trained on, so treat it as a demo, not a forecast.</p>
            <a href="{REPO_URL}" target="_blank" rel="noopener noreferrer">View the source on GitHub</a>
        </div>
        """
    ),
    unsafe_allow_html=True,
)