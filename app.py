"""
app.py
======
Streamlit web application for the Diabetes-GWO-ML-System.

Run with:
    streamlit run app.py

Pages (sidebar navigation):
    - Predict           : enter patient data, get a prediction + confidence
    - Model Performance  : accuracy / precision / recall / F1 / ROC / confusion matrix
    - About              : project overview and pipeline explanation
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent))

from src.predict import PredictionService  # noqa: E402
from src.utils import SAVED_MODELS_DIR, METRICS_FILENAME, load_json  # noqa: E402

# --------------------------------------------------------------------------- #
# Page config & light styling
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Diabetes Risk Predictor | GWO-Optimised ML",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .metric-card {
            background: linear-gradient(135deg, #1f2937 0%, #111827 100%);
            border-radius: 14px;
            padding: 18px 20px;
            color: white;
            text-align: center;
            box-shadow: 0 2px 10px rgba(0,0,0,0.15);
        }
        .metric-card h2 { margin: 4px 0 0 0; font-size: 1.8rem; }
        .metric-card p { margin: 0; opacity: 0.75; font-size: 0.85rem; }
        .result-positive {
            background: linear-gradient(135deg, #7f1d1d, #991b1b);
            padding: 22px; border-radius: 14px; color: white; text-align: center;
        }
        .result-negative {
            background: linear-gradient(135deg, #14532d, #166534);
            padding: 22px; border-radius: 14px; color: white; text-align: center;
        }
        .app-title { font-size: 2.1rem; font-weight: 700; margin-bottom: 0; }
        .app-subtitle { color: #9ca3af; margin-top: 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

if "history" not in st.session_state:
    st.session_state.history = []


@st.cache_resource
def get_service() -> PredictionService:
    return PredictionService()


@st.cache_data
def get_metrics():
    path = SAVED_MODELS_DIR / METRICS_FILENAME
    if not path.exists():
        return None
    return load_json(path)


service = get_service()
metrics = get_metrics()

# --------------------------------------------------------------------------- #
# Sidebar navigation
# --------------------------------------------------------------------------- #
st.sidebar.markdown("## 🩺 Diabetes-GWO-ML-System")
st.sidebar.caption("Grey Wolf Optimised · Multi-Model · Explainable")
page = st.sidebar.radio("Navigate", ["🔮 Predict", "📊 Model Performance", "ℹ️ About"])
st.sidebar.divider()

if metrics:
    st.sidebar.success(f"Active model: **{metrics['best_model_name']}**")
    st.sidebar.metric("Best Test Accuracy", f"{metrics['models'][metrics['best_model_name']]['gwo']['test_acc']*100:.2f}%")
else:
    st.sidebar.warning("No trained model found. Run `python -m src.train` first.")

st.sidebar.divider()
st.sidebar.caption("Built with Streamlit · scikit-learn · XGBoost · LightGBM · CatBoost")


# --------------------------------------------------------------------------- #
# PAGE 1 — Predict
# --------------------------------------------------------------------------- #
def render_predict_page():
    st.markdown('<p class="app-title">🔮 Diabetes Risk Prediction</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="app-subtitle">Enter patient vitals below and click Predict to '
        'get an instant, model-backed risk assessment.</p>',
        unsafe_allow_html=True,
    )

    if not service.is_ready():
        st.error(
            "⚠️ No trained model found in `saved_models/`. "
            "Run `python -m src.train` first to train and save a model."
        )
        return

    with st.form("patient_form"):
        st.markdown("#### Patient Information")
        c1, c2, c3 = st.columns(3)

        with c1:
            age = st.number_input("Age", min_value=1, max_value=120, value=45)
            gender = st.selectbox("Gender", ["Female", "Male"])
            pulse_rate = st.number_input("Pulse Rate (bpm)", min_value=30, max_value=200, value=72)
            systolic_bp = st.number_input("Systolic BP (mmHg)", min_value=70, max_value=250, value=120)

        with c2:
            diastolic_bp = st.number_input("Diastolic BP (mmHg)", min_value=40, max_value=150, value=80)
            glucose = st.number_input("Glucose (mmol/L)", min_value=2.0, max_value=30.0, value=5.5, step=0.1)
            height = st.number_input("Height (m)", min_value=1.0, max_value=2.5, value=1.65, step=0.01)
            weight = st.number_input("Weight (kg)", min_value=20.0, max_value=250.0, value=68.0, step=0.5)

        with c3:
            bmi = st.number_input("BMI", min_value=10.0, max_value=60.0,
                                   value=round(weight / (height ** 2), 2), step=0.1)
            family_diabetes = st.selectbox("Family History of Diabetes", ["No", "Yes"])
            hypertensive = st.selectbox("Hypertensive", ["No", "Yes"])
            family_hypertension = st.selectbox("Family History of Hypertension", ["No", "Yes"])

        c4, _ = st.columns(2)
        with c4:
            cardiovascular_disease = st.selectbox("Cardiovascular Disease", ["No", "Yes"])
            stroke = st.selectbox("History of Stroke", ["No", "Yes"])

        submitted = st.form_submit_button("🔍 Predict", use_container_width=True, type="primary")

    if submitted:
        record = {
            "age": age,
            "gender": gender,
            "pulse_rate": pulse_rate,
            "systolic_bp": systolic_bp,
            "diastolic_bp": diastolic_bp,
            "glucose": glucose,
            "height": height,
            "weight": weight,
            "bmi": bmi,
            "family_diabetes": 1 if family_diabetes == "Yes" else 0,
            "hypertensive": 1 if hypertensive == "Yes" else 0,
            "family_hypertension": 1 if family_hypertension == "Yes" else 0,
            "cardiovascular_disease": 1 if cardiovascular_disease == "Yes" else 0,
            "stroke": 1 if stroke == "Yes" else 0,
        }

        try:
            result = service.predict_one(record)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Prediction failed: {exc}")
            return

        is_positive = result["predicted_class"].strip().lower() == "yes"
        css_class = "result-positive" if is_positive else "result-negative"
        icon = "⚠️" if is_positive else "✅"
        label = "Diabetes Risk Detected" if is_positive else "No Diabetes Risk Detected"

        st.markdown("#### Result")
        rc1, rc2, rc3 = st.columns(3)
        with rc1:
            st.markdown(
                f'<div class="{css_class}"><h3>{icon} {label}</h3></div>',
                unsafe_allow_html=True,
            )
        with rc2:
            st.markdown(
                f'<div class="metric-card"><p>Prediction Probability (Positive)</p>'
                f'<h2>{result["probability_positive"]*100:.1f}%</h2></div>',
                unsafe_allow_html=True,
            )
        with rc3:
            st.markdown(
                f'<div class="metric-card"><p>Model Confidence</p>'
                f'<h2>{result["confidence"]*100:.1f}%</h2></div>',
                unsafe_allow_html=True,
            )

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=result["probability_positive"] * 100,
            number={"suffix": "%"},
            title={"text": "Diabetes Risk Score"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#991b1b" if is_positive else "#166534"},
                "steps": [
                    {"range": [0, 30], "color": "#dcfce7"},
                    {"range": [30, 70], "color": "#fef9c3"},
                    {"range": [70, 100], "color": "#fee2e2"},
                ],
            },
        ))
        fig.update_layout(height=280, margin=dict(t=40, b=10, l=20, r=20))
        st.plotly_chart(fig, use_container_width=True)

        st.session_state.history.insert(0, {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "age": age, "gender": gender,
            "prediction": result["predicted_class"],
            "probability": f"{result['probability_positive']*100:.1f}%",
            "confidence": f"{result['confidence']*100:.1f}%",
        })

    if st.session_state.history:
        st.markdown("#### 🕘 Prediction History (this session)")
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
        if st.button("Clear history"):
            st.session_state.history = []
            st.rerun()


# --------------------------------------------------------------------------- #
# PAGE 2 — Model Performance
# --------------------------------------------------------------------------- #
def render_performance_page():
    st.markdown('<p class="app-title">📊 Model Performance</p>', unsafe_allow_html=True)

    if not metrics:
        st.warning("No metrics found. Run `python -m src.train` first.")
        return

    models = metrics["models"]
    best_name = metrics["best_model_name"]
    best = models[best_name]["gwo"]

    m1, m2, m3, m4 = st.columns(4)
    for col, label, value in zip(
        (m1, m2, m3, m4),
        ("Test Accuracy", "Precision", "Recall", "F1-Score"),
        (best["test_acc"], best["precision"], best["recall"], best["f1"]),
    ):
        col.markdown(
            f'<div class="metric-card"><p>{label} ({best_name})</p>'
            f'<h2>{value*100:.2f}%</h2></div>', unsafe_allow_html=True,
        )

    st.markdown("### Baseline vs GWO-Optimised Accuracy")
    names = list(models.keys())
    df_acc = pd.DataFrame({
        "Model": names * 2,
        "Test Accuracy": [models[n]["baseline"]["test_acc"] for n in names]
                          + [models[n]["gwo"]["test_acc"] for n in names],
        "Stage": ["Baseline"] * len(names) + ["GWO-Optimised"] * len(names),
    })
    fig_acc = px.bar(df_acc, x="Model", y="Test Accuracy", color="Stage",
                      barmode="group", height=420,
                      color_discrete_map={"Baseline": "#3b82f6", "GWO-Optimised": "#f97316"})
    fig_acc.update_layout(yaxis_range=[0, 1.05])
    st.plotly_chart(fig_acc, use_container_width=True)

    st.markdown("### Precision / Recall / F1 (GWO-Optimised)")
    df_prf = pd.DataFrame({
        "Model": names * 3,
        "Score": [models[n]["gwo"]["precision"] for n in names]
                  + [models[n]["gwo"]["recall"] for n in names]
                  + [models[n]["gwo"]["f1"] for n in names],
        "Metric": ["Precision"] * len(names) + ["Recall"] * len(names) + ["F1-Score"] * len(names),
    })
    fig_prf = px.bar(df_prf, x="Model", y="Score", color="Metric", barmode="group", height=420)
    fig_prf.update_layout(yaxis_range=[0, 1.05])
    st.plotly_chart(fig_prf, use_container_width=True)

    st.markdown("### ROC Curves")
    y_test = np.array(metrics["test_labels"])
    fig_roc = go.Figure()
    for name in names:
        y_prob = np.array(models[name]["gwo_y_prob"])
        from sklearn.metrics import roc_curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        fig_roc.add_trace(go.Scatter(
            x=fpr, y=tpr, mode="lines",
            name=f"{name} (AUC={models[name]['gwo_roc_auc']:.3f})",
            line=dict(width=4 if name == best_name else 1.5,
                      dash="solid" if name == best_name else "dash"),
        ))
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                  line=dict(dash="dot", color="grey"), name="Random"))
    fig_roc.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", height=480)
    st.plotly_chart(fig_roc, use_container_width=True)

    st.markdown("### Confusion Matrix — Best Model")
    from sklearn.metrics import confusion_matrix
    y_pred = np.array(models[best_name]["gwo_y_pred"])
    cm = confusion_matrix(y_test, y_pred)
    fig_cm = px.imshow(
        cm, text_auto=True, color_continuous_scale="Blues",
        labels=dict(x="Predicted", y="Actual"),
        x=["No Diabetes", "Diabetes"], y=["No Diabetes", "Diabetes"],
    )
    fig_cm.update_layout(height=420)
    st.plotly_chart(fig_cm, use_container_width=True)

    st.markdown("### Full Metrics Table")
    table_rows = []
    for n in names:
        b, g = models[n]["baseline"], models[n]["gwo"]
        table_rows.append({
            "Model": n,
            "Baseline Acc": round(b["test_acc"], 4),
            "GWO Acc": round(g["test_acc"], 4),
            "Δ Accuracy": round(g["test_acc"] - b["test_acc"], 4),
            "Precision": round(g["precision"], 4),
            "Recall": round(g["recall"], 4),
            "F1-Score": round(g["f1"], 4),
        })
    st.dataframe(pd.DataFrame(table_rows).sort_values("GWO Acc", ascending=False),
                 use_container_width=True, hide_index=True)


# --------------------------------------------------------------------------- #
# PAGE 3 — About
# --------------------------------------------------------------------------- #
def render_about_page():
    st.markdown('<p class="app-title">ℹ️ About this Project</p>', unsafe_allow_html=True)
    st.markdown(
        """
        **Diabetes-GWO-ML-System** is an end-to-end machine learning pipeline that predicts
        diabetes risk from routine patient vitals, using **Grey Wolf Optimization (GWO)** to
        automatically tune the hyperparameters of eight different classifiers.

        **Pipeline stages:**
        1. **Preprocessing** — label encoding, missing-value imputation, IQR outlier capping, Min-Max scaling
        2. **Class balancing** — a from-scratch SMOTE-Tomek implementation
        3. **Baseline training** — all 8 models trained with default hyperparameters
        4. **GWO optimisation** — each model's hyperparameters tuned by a simulated wolf pack
        5. **Evaluation** — accuracy, precision, recall, F1, ROC-AUC, confusion matrix
        6. **Deployment** — this Streamlit app, backed by the best-performing saved model

        **Models compared:** Fuzzy KNN, Rotation Forest, Fuzzy Random Forest, Extra Trees,
        Gradient Boosting, LightGBM, XGBoost, CatBoost.

        Built for portfolio / academic demonstration purposes. See the project `README.md`
        for full setup instructions, dataset description, and performance tables.
        """
    )


# --------------------------------------------------------------------------- #
# Router
# --------------------------------------------------------------------------- #
if page == "🔮 Predict":
    render_predict_page()
elif page == "📊 Model Performance":
    render_performance_page()
else:
    render_about_page()
