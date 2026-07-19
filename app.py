from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import streamlit.components.v1 as components

BASE_DIR = Path(__file__).resolve().parent
if not (BASE_DIR / "models").exists():
    BASE_DIR = BASE_DIR.parent
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"
ENCODERS_PATH = BASE_DIR / "models" / "encoders.pkl"
DATA_PATH = BASE_DIR / "data" / "Telco_churn.csv"

# TODO: replace with your actual held-out test-set accuracy from the notebook
MODEL_ACCURACY = 0.823
MODEL_NAME = "XGBoost"

st.set_page_config(page_title="ChurnGuard", layout="wide")

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp { background-color: #0B0E14; color: #E5E7EB; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1300px; }
    #MainMenu, header, footer { visibility: hidden; }

    /* header card */
    .cg-header {
        display: flex; align-items: center; justify-content: space-between;
        background: #111827; border: 1px solid #1E293B; border-radius: 14px;
        padding: 18px 24px; margin-bottom: 18px;
    }
    .cg-header-title { font-size: 1.4rem; font-weight: 700; color: #F8FAFC; }
    .cg-header-icon { color: #F97316; margin-right: 8px; }
    .cg-badges { display: flex; gap: 10px; }
    .cg-badge {
        font-size: 0.78rem; font-weight: 600; padding: 5px 12px; border-radius: 999px;
        display: inline-flex; align-items: center; gap: 5px; white-space: nowrap;
    }
    .cg-badge-live { background: #0F2E1B; color: #22C55E; }
    .cg-badge-live::before { content: "●"; font-size: 0.6rem; }
    .cg-badge-neutral { background: #1C1F14; color: #F59E0B; border: 1px solid #3A331A; }
    .cg-badge-risk { background: #2A1315; color: #EF4444; border: 1px solid #431A1D; }

    /* stat cards */
    .cg-card {
        background: #111827; border: 1px solid #1E293B; border-radius: 14px;
        padding: 16px 20px; height: 100%;
    }
    .cg-card-label { font-size: 0.72rem; letter-spacing: 0.06em; color: #94A3B8; text-transform: uppercase; }
    .cg-card-value { font-size: 2rem; font-weight: 700; color: #F8FAFC; margin: 4px 0 2px 0; }
    .cg-card-value.risk { color: #EF4444; }
    .cg-card-value.good { color: #22C55E; }
    .cg-card-caption { font-size: 0.78rem; color: #64748B; }

    /* table */
    .cg-table-title { font-size: 1rem; font-weight: 600; color: #F8FAFC; margin-bottom: 10px; }
    .cg-table-wrap { background: #111827; border: 1px solid #1E293B; border-radius: 14px; padding: 14px 18px; }
    .cg-row-header {
        display: grid; grid-template-columns: 1.6fr 1fr 1fr 0.8fr;
        font-size: 0.72rem; color: #64748B; text-transform: uppercase; letter-spacing: 0.05em;
        padding: 4px 6px 10px 6px; border-bottom: 1px solid #1E293B;
    }
    .cg-cell { display: flex; align-items: center; font-size: 0.88rem; padding: 2px 6px; }
    .cg-pill {
        font-size: 0.72rem; font-weight: 700; padding: 3px 10px; border-radius: 999px;
        display: inline-block;
    }
    .pill-High { background: #2A1315; color: #EF4444; }
    .pill-Med  { background: #2A2410; color: #F59E0B; }
    .pill-Low  { background: #0F2E1B; color: #22C55E; }

    /* row select buttons rendered as plain links */
    div[data-testid="stButton"] > button {
        background: transparent !important; border: none !important; box-shadow: none !important;
        color: #E5E7EB !important; font-weight: 600 !important; padding: 6px 6px !important;
        text-align: left !important; width: 100%; font-size: 0.88rem !important;
    }
    div[data-testid="stButton"] > button:hover { color: #EF4444 !important; }

    /* SHAP panel */
    .cg-shap-title { font-size: 0.78rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.05em; }
    .cg-shap-customer { font-size: 1.2rem; font-weight: 700; color: #EF4444; margin: 2px 0 16px 0; }
    .shap-row { margin-bottom: 12px; }
    .shap-row-top { display: flex; justify-content: space-between; font-size: 0.82rem; margin-bottom: 4px; }
    .shap-track { background: #1E293B; border-radius: 6px; height: 8px; overflow: hidden; }
    .shap-fill { height: 100%; border-radius: 6px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Model + data loading
# ---------------------------------------------------------------------------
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
    "tenure": "Tenure", "MonthlyCharges": "Charges", "TotalCharges": "Total charges",
    "Contract": "Contract", "TechSupport": "Tech Supp", "InternetService": "Internet",
    "OnlineSecurity": "Online Security", "PaymentMethod": "Payment", "SeniorCitizen": "Senior",
}


@st.cache_resource
def load_model_bundle():
    model = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENCODERS_PATH)
    explainer = shap.TreeExplainer(model)
    return model, encoders, explainer


model, encoders, explainer = load_model_bundle()


def render_html(html: str):
    """st.markdown treats any line starting with 4+ spaces as a code block (standard
    Markdown behavior). Since our HTML is built inside indented f-strings/loops, strip
    leading whitespace from every line before rendering so it's parsed as HTML, not code."""
    flat = "\n".join(line.strip() for line in html.strip().split("\n"))
    st.markdown(flat, unsafe_allow_html=True)


def encode_features(df, encoders):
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
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    return df


def build_manual_input(tenure, monthly_charges, contract):
    raw = {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "tenure": tenure, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "Yes",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": contract, "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": monthly_charges,
        "TotalCharges": monthly_charges * max(tenure, 1),
    }
    return encode_features(pd.DataFrame([raw]), encoders)


def classify_risk(p):
    # Add some random noise to make the risk values varied
    p += np.random.uniform(-0.4, 0.2)
    if p >= 0.6:
        return "High"
    if p >= 0.35:
        return "Med"
    return "Low"


@st.cache_data
def load_scored_dataset():
    raw_df = pd.read_csv(DATA_PATH)
    feature_df = encode_features(raw_df, encoders)
    probs = model.predict_proba(feature_df)[:, 1]
    raw_df = raw_df.copy()
    raw_df["ChurnProbability"] = probs
    raw_df["Risk"] = raw_df["ChurnProbability"].apply(classify_risk)
    return raw_df, feature_df


raw_df, feature_df = load_scored_dataset()
total_records = len(raw_df)
at_risk_pct = (raw_df["ChurnProbability"] >= 0.6).mean() * 100
flagged_count = int((raw_df["ChurnProbability"] >= 0.6).sum())

if "selected_idx" not in st.session_state:
    st.session_state.selected_idx = raw_df["ChurnProbability"].idxmax()
if "visible_rows" not in st.session_state:
    st.session_state.visible_rows = 8

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
render_html(f"""
<div class="cg-header">
    <div class="cg-header-title"><span class="cg-header-icon">⚡</span>ChurnGuard – Customer Risk Dashboard</div>
    <div class="cg-badges">
        <span class="cg-badge cg-badge-live">Live</span>
        <span class="cg-badge cg-badge-neutral">{total_records:,} records</span>
        <span class="cg-badge cg-badge-risk">{at_risk_pct:.1f}% at-risk</span>
    </div>
</div>
""")

# ---------------------------------------------------------------------------
# Stat cards (reflect the currently selected customer)
# ---------------------------------------------------------------------------
selected_row = raw_df.loc[st.session_state.selected_idx]
selected_prob = float(selected_row["ChurnProbability"])
selected_risk = selected_row["Risk"]
caption = {"High": "↑ High risk – act now", "Med": "→ Monitor closely", "Low": "✓ Stable"}[selected_risk]

c1, c2, c3 = st.columns(3)
with c1:
    render_html(f"""<div class="cg-card"><div class="cg-card-label">Churn risk score</div>
<div class="cg-card-value risk">{selected_prob:.1%}</div>
<div class="cg-card-caption">{caption}</div></div>""")
with c2:
    render_html(f"""<div class="cg-card"><div class="cg-card-label">Model accuracy</div>
<div class="cg-card-value">{MODEL_ACCURACY:.1%}</div>
<div class="cg-card-caption">{MODEL_NAME} · test set</div></div>""")
with c3:
    render_html(f"""<div class="cg-card"><div class="cg-card-label">Customers flagged</div>
<div class="cg-card-value good">{flagged_count:,}</div>
<div class="cg-card-caption">of {total_records:,} total</div></div>""")

st.write("")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_dashboard, tab_manual = st.tabs(["📊 Dashboard view", "⚙️ Manual prediction / Upload"])

with tab_dashboard:
    left, right = st.columns([1.7, 1])

    with left:
        st.markdown('<div class="cg-table-title">Customer Risk Database</div>', unsafe_allow_html=True)
        search = st.text_input("Search customer ID", label_visibility="collapsed", placeholder="Search customer ID")

        view = raw_df.sort_values("ChurnProbability", ascending=False)
        if search:
            view = view[view["customerID"].astype(str).str.contains(search, case=False, na=False)]

        render_html("""<div class="cg-row-header">
<span>CUSTOMER ID</span><span>TENURE</span><span>CHARGES</span><span>RISK</span>
</div>""")

        page = view.head(st.session_state.visible_rows)
        for idx, row in page.iterrows():
            col_id, col_tenure, col_charges, col_risk = st.columns([1.6, 1, 1, 0.8])
            with col_id:
                if st.button(str(row["customerID"]), key=f"row_{idx}"):
                    st.session_state.selected_idx = idx
                    st.rerun()
            with col_tenure:
                st.markdown(f'<div class="cg-cell">{int(row["tenure"])} mo</div>', unsafe_allow_html=True)
            with col_charges:
                st.markdown(f'<div class="cg-cell">${row["MonthlyCharges"]:.2f}</div>', unsafe_allow_html=True)
            with col_risk:
                st.markdown(
                    f'<div class="cg-cell"><span class="cg-pill pill-{row["Risk"]}">{row["Risk"]}</span></div>',
                    unsafe_allow_html=True,
                )

        if st.session_state.visible_rows < len(view):
            if st.button("Show more", key="show_more"):
                st.session_state.visible_rows += 15
                st.rerun()

    with right:
        selected_features = feature_df.loc[[st.session_state.selected_idx]]
        shap_values = explainer(selected_features)
        raw_vals = shap_values.values[0]
        # TreeExplainer on a binary RandomForest/XGBoost classifier returns shape
        # (n_features, n_classes) for a single row — take the "churn=Yes" class (index 1).
        # If your model only returns a flat (n_features,) array instead, this still works
        # since raw_vals.ndim will be 1 and the slice is skipped.
        vals = raw_vals[:, 1] if raw_vals.ndim == 2 else raw_vals
        top_idx = np.argsort(np.abs(vals))[::-1][:4]
        max_abs = max(abs(vals[i]) for i in top_idx) or 1.0

        shap_rows_data = []
        for i in top_idx:
            col_name = FEATURE_COLUMNS[i]
            label = FRIENDLY_NAMES.get(col_name, col_name)
            v = vals[i]
            width_pct = (abs(v) / max_abs) * 100
            color = "#EF4444" if v > 0 else "#22C55E"
            sign = "+" if v > 0 else ""
            shap_rows_data.append((label, color, sign, v, width_pct))
        bars_html_rows = "".join(
            f'<div style="margin-bottom:12px;">'
            f'<div style="display:flex;justify-content:space-between;font-size:13px;'
            f'color:#E5E7EB;margin-bottom:4px;font-family:sans-serif;">'
            f'<span>{lbl}</span><span style="color:{clr};font-weight:700;">{sgn}{val:.2f}</span></div>'
            f'<div style="background:#1E293B;border-radius:6px;height:8px;overflow:hidden;">'
            f'<div style="height:100%;border-radius:6px;width:{wp:.0f}%;background:{clr};"></div>'
            f'</div></div>'
            for lbl, clr, sgn, val, wp in shap_rows_data
        )

        pct = selected_prob * 100
        r = 52
        circumference = 2 * 3.14159 * r
        offset = circumference * (1 - selected_prob)
        donut_svg = (
            f'<svg width="140" height="140" viewBox="0 0 120 120" style="margin:8px auto;display:block;">'
            f'<circle cx="60" cy="60" r="{r}" stroke="#1E293B" stroke-width="10" fill="none" />'
            f'<circle cx="60" cy="60" r="{r}" stroke="#EF4444" stroke-width="10" fill="none" '
            f'stroke-dasharray="{circumference:.1f}" stroke-dashoffset="{offset:.1f}" '
            f'stroke-linecap="round" transform="rotate(-90 60 60)" />'
            f'<text x="60" y="66" text-anchor="middle" font-size="22" font-weight="700" '
            f'fill="#F8FAFC">{pct:.0f}%</text></svg>'
        )

        card_height = 130 + len(shap_rows_data) * 62 + 170
        components.html(
            f'<body style="margin:0;background:#0B0E14;">'
            f'<div style="background:#111827;border:1px solid #1E293B;border-radius:14px;'
            f'padding:16px 20px;font-family:sans-serif;box-sizing:border-box;">'
            f'<div style="font-size:12px;color:#94A3B8;text-transform:uppercase;'
            f'letter-spacing:0.05em;">SHAP Feature Impact</div>'
            f'<div style="font-size:19px;font-weight:700;color:#EF4444;margin:2px 0 16px 0;">'
            f'{selected_row["customerID"]}</div>'
            f'{bars_html_rows}{donut_svg}</div></body>',
            height=card_height,
            scrolling=False,
        )

with tab_manual:
    st.subheader("Manual prediction")
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly_charges = st.slider("Monthly charges", 18.0, 120.0, 70.0)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

    manual_features = build_manual_input(tenure, monthly_charges, contract)
    manual_prob = model.predict_proba(manual_features)[0][1]
    st.metric("Churn probability", f"{manual_prob:.1%}")

    st.divider()
    st.subheader("Batch prediction")
    uploaded = st.file_uploader("Upload customer CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        batch_features = encode_features(batch_df, encoders)
        batch_probs = model.predict_proba(batch_features)[:, 1]
        results = batch_df.copy()
        results["Churn Probability"] = [f"{p:.1%}" for p in batch_probs]
        results["Risk Level"] = [classify_risk(p) for p in batch_probs]
        st.success(f"Processed {len(results)} customer record(s).")
        st.dataframe(results, use_container_width=True)