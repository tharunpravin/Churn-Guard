# ChurnGuard

**Predict customer churn before it happens — with SHAP-powered explanations for every prediction.**

<!-- Replace this with an actual screenshot or GIF of the dashboard once deployed.
     A short screen-recording (3-5 seconds, clicking a row and watching the SHAP panel
     update) converted to GIF makes a much stronger first impression than a static image. -->
![ChurnGuard dashboard](docs/dashboard-preview.gif)

[**Live demo**](http://localhost:8501/) · [**Landing page**](http://localhost:8000/)

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B)
![scikit--learn](https://img.shields.io/badge/scikit--learn-model-F7931E)
![SHAP](https://img.shields.io/badge/SHAP-explainability-8A2BE2)

---

## What it does

ChurnGuard scores every customer in a telecom dataset for churn risk and explains *why* — not just a probability, but the specific account signals (contract type, tenure, tech support, monthly charges) pushing that customer toward or away from churning. It's built to answer the question every churn model gets asked eventually: **"okay, but why does it think that?"**

- Portfolio-level view: total customers, % at-risk, model accuracy at a glance
- Click any customer to see their individual risk score and top SHAP feature contributions
- Manual "what-if" prediction — adjust tenure, contract, and charges to see risk shift in real time
- Batch scoring — upload a CSV of customers and get risk levels for all of them at once

## How it works

1. **Data** — the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (7,043 customers, 19 features: demographics, account info, service usage)
2. **Model** — trained classifier (see `notebooks/` for the full training + evaluation process) saved as `models/churn_model.pkl`, with categorical encoders in `models/encoders.pkl`
3. **Explainability** — [SHAP](https://github.com/slundberg/shap) `TreeExplainer` computes per-customer feature contributions, so every prediction comes with a "why," not just a number
4. **Interface** — a [Streamlit](https://streamlit.io) dashboard that scores the full dataset on load, lets you drill into any customer, and supports manual and batch predictions

## Tech stack

| Layer | Tools |
|---|---|
| Model | scikit-learn / XGBoost |
| Explainability | SHAP |
| Data | pandas, numpy |
| Interface | Streamlit |
| Landing page | HTML, Tailwind CSS |

## Project structure

```
churn-prediction/
├── app.py                  # Streamlit dashboard
├── models/
│   ├── churn_model.pkl     # trained classifier
│   └── encoders.pkl        # categorical encoders
├── data/
│   └── Telco_churn.csv     # source dataset
├── notebooks/
│   └── 01_eda_and_modeling.ipynb # EDA + model training
├── src/                    # training and preprocessing scripts
│   ├── explain.py
│   ├── preprocess.py
│   └── train.py
├── landing/                # marketing/showcase page
├── test_sample.csv         # sample batch for prediction
└── requirements.txt
```

## Running it locally

```bash
git clone https://github.com/tharunpravin/churn-prediction.git
cd churn-prediction
pip install -r requirements.txt
streamlit run app.py
```

## What I'd improve next

<!-- This section is optional but genuinely strengthens the repo — it signals you
     understand the model's limits, which is exactly what gets asked about in interviews. -->
- Model accuracy currently sits at ~77% on the test set; precision on the minority (churn) class is the main area for improvement
- No live/streaming data — the dashboard scores a static snapshot of the dataset on load
- SHAP explanations are computed per-customer on click rather than cached, which is fine at this scale but wouldn't hold up at much higher traffic

---

Built by [Tharun Kumar P](#) 
