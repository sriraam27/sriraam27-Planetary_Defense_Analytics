import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "Models"
REPORT_DIR = BASE_DIR / "Reports"
PROCESSED_DIR = BASE_DIR / "Processed_Data"

PHA_FEATURES_DEFAULT = [
    "a", "e", "q", "i", "ad", "n",
    "om_sin", "om_cos", "w_sin", "w_cos", "ma_sin", "ma_cos", "rms"
]
DIAMETER_FEATURES_DEFAULT = PHA_FEATURES_DEFAULT + ["H", "albedo"]

st.set_page_config(
    page_title="Planetary Defense Analytics",
    page_icon="☄️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main {background-color: #0b1020;}
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1400px;}
    [data-testid="stMetric"] {background: rgba(255,255,255,0.045); padding: 14px; border: 1px solid rgba(255,255,255,0.10); border-radius: 12px;}
    .hero {padding: 1.5rem 1.7rem; border-radius: 18px; background: linear-gradient(115deg,#172554,#111827 65%,#312e81); border: 1px solid #334155; margin-bottom: 1.2rem;}
    .hero h1 {margin: 0 0 .35rem 0; font-size: 2.15rem;}
    .hero p {margin: 0; color: #cbd5e1; font-size: 1rem;}
    .note {padding: 12px 14px; border-radius: 10px; background: rgba(59,130,246,.10); border: 1px solid rgba(96,165,250,.35);}
</style>
""", unsafe_allow_html=True)


def read_json(path, fallback=None):
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return fallback or {}


@st.cache_resource(show_spinner=False)
def load_model(path):
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_csv(path):
    return pd.read_csv(path)


pha_config = read_json(MODEL_DIR / "pha_model_config.json", {
    "features": PHA_FEATURES_DEFAULT,
    "lr_threshold": 0.90,
    "rf_threshold": 0.82,
    "positive_label": 1
})
diameter_config = read_json(MODEL_DIR / "diameter_model_config.json", {})

pha_lr_path = MODEL_DIR / "pha_logistic_regression.joblib"
pha_rf_path = MODEL_DIR / "pha_random_forest.joblib"
diameter_path = MODEL_DIR / "diameter_best_model.joblib"

pha_lr = load_model(pha_lr_path) if pha_lr_path.exists() else None
pha_rf = load_model(pha_rf_path) if pha_rf_path.exists() else None
diameter_model = load_model(diameter_path) if diameter_path.exists() else None

st.markdown("""
<div class="hero">
  <h1>☄️ Planetary Defense Analytics</h1>
  <p>Explore asteroid catalogue data, classify Potentially Hazardous Asteroids, and estimate asteroid diameter.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("Navigation")
    page = st.radio("Go to", ["Project Overview", "Asteroid Prediction", "Model Evaluation", "Dataset Explorer"])
    st.divider()
    st.caption("NASA asteroid catalogue · Machine learning project")
    st.caption("Predictions are model estimates, not official hazard assessments.")


def make_features(values):
    values = dict(values)
    for angle in ["om", "w", "ma"]:
        radians = math.radians(values[angle] % 360)
        values[f"{angle}_sin"] = math.sin(radians)
        values[f"{angle}_cos"] = math.cos(radians)
    return values


def feature_frame(values, features):
    engineered = make_features(values)
    missing = [feature for feature in features if feature not in engineered]
    if missing:
        raise ValueError(f"Model configuration contains unsupported features: {missing}")
    return pd.DataFrame([[engineered[feature] for feature in features]], columns=features)


def numeric_inputs(include_physical=True):
    st.subheader("Orbital parameters")
    c1, c2, c3 = st.columns(3)
    with c1:
        a = st.number_input("Semi-major axis (a, AU)", min_value=0.000001, value=2.5, step=0.1, format="%.6f")
        e = st.number_input("Eccentricity (e)", min_value=0.0, max_value=0.999999, value=0.2, step=0.01, format="%.6f")
        q = st.number_input("Perihelion distance (q, AU)", min_value=0.000001, value=2.0, step=0.1, format="%.6f")
        i = st.number_input("Inclination (i, degrees)", min_value=0.0, max_value=180.0, value=5.0, step=0.5)
    with c2:
        ad = st.number_input("Aphelion distance (ad, AU)", min_value=0.000001, value=3.0, step=0.1, format="%.6f")
        n = st.number_input("Mean motion (n, deg/day)", min_value=0.000001, value=0.25, step=0.01, format="%.6f")
        om = st.number_input("Longitude of ascending node (om, degrees)", min_value=0.0, max_value=360.0, value=80.0, step=1.0)
        w = st.number_input("Argument of perihelion (w, degrees)", min_value=0.0, max_value=360.0, value=150.0, step=1.0)
    with c3:
        ma = st.number_input("Mean anomaly (ma, degrees)", min_value=0.0, max_value=360.0, value=45.0, step=1.0)
        rms = st.number_input("Orbit fit RMS", min_value=0.0, value=0.5, step=0.1, format="%.6f")
        if include_physical:
            H = st.number_input("Absolute magnitude (H)", value=18.0, step=0.5)
            albedo = st.number_input("Geometric albedo", min_value=0.0, max_value=1.0, value=0.15, step=0.01, format="%.4f")
        else:
            H, albedo = 18.0, 0.15
    return {"a": a, "e": e, "q": q, "i": i, "ad": ad, "n": n,
            "om": om, "w": w, "ma": ma, "rms": rms, "H": H, "albedo": albedo}


if page == "Project Overview":
    st.subheader("Project at a glance")
    st.write("This application supports the two compulsory project cases: PHA classification and asteroid diameter regression.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Source dataset", "NASA asteroid catalogue")
    c2.metric("Catalogue rows", "958,524", help="Dataset size stated in the project brief.")
    c3.metric("ML use cases", "2")
    st.markdown("### Project workflow")
    steps = [
        ("01", "Dataset understanding", "Inspect records, data types, missing values, distributions and target balance."),
        ("02", "Cleaning and feature engineering", "Prepare observed targets, handle missing predictors and encode orbital angles."),
        ("03", "PHA classification", "Compare classification pipelines while accounting for class imbalance."),
        ("04", "Diameter regression", "Compare regression pipelines and evaluate the selected model on held-out data."),
        ("05", "Interactive application", "Enter asteroid parameters and review model predictions.")
    ]
    for number, heading, detail in steps:
        with st.container(border=True):
            st.markdown(f"**{number} · {heading}**")
            st.write(detail)
    st.markdown("### Model availability")
    status = pd.DataFrame([
        {"Use case": "PHA Logistic Regression", "Status": "Available" if pha_lr else "Missing"},
        {"Use case": "PHA Random Forest", "Status": "Available" if pha_rf else "Missing"},
        {"Use case": "Diameter Regression", "Status": "Available" if diameter_model else "Run Notebook 04 to generate model"}
    ])
    st.dataframe(status, hide_index=True, use_container_width=True)
    st.info("The PHA model files are included in this app package. The diameter model is created by running the corrected Notebook 04 and placing its model and configuration files in the Models folder.")

elif page == "Asteroid Prediction":
    st.subheader("Enter asteroid parameters")
    st.write("Provide the available orbital and physical measurements. Angular values are entered in degrees and converted to sine/cosine features automatically.")
    with st.form("asteroid_prediction_form"):
        values = numeric_inputs(include_physical=True)
        submitted = st.form_submit_button("Run predictions", type="primary", use_container_width=True)
    if submitted:
        errors = []
        if values["q"] > values["ad"]:
            errors.append("Perihelion distance q should not exceed aphelion distance ad.")
        if values["e"] >= 1:
            errors.append("Eccentricity must be below 1 for this asteroid input form.")
        if errors:
            for error in errors:
                st.error(error)
        else:
            st.markdown("### Prediction results")
            left, right = st.columns(2)
            with left:
                st.markdown("#### Case 1 · PHA classification")
                available = []
                if pha_lr is not None:
                    available.append("Logistic Regression")
                if pha_rf is not None:
                    available.append("Random Forest")
                if not available:
                    st.error("PHA model files are missing. Add the saved pipelines to the Models folder.")
                else:
                    selected = st.selectbox("PHA model", available)
                    model = pha_lr if selected == "Logistic Regression" else pha_rf
                    threshold = float(pha_config.get("lr_threshold", 0.90) if selected == "Logistic Regression" else pha_config.get("rf_threshold", 0.82))
                    features = pha_config.get("features", PHA_FEATURES_DEFAULT)
                    X_input = feature_frame(values, features)
                    probability = float(model.predict_proba(X_input)[0, 1])
                    prediction = int(probability >= threshold)
                    if prediction == 1:
                        st.error("Model classification: Potentially Hazardous Asteroid (PHA)")
                    else:
                        st.success("Model classification: Non-PHA")
                    st.metric("Estimated PHA probability", f"{probability:.2%}")
                    st.caption(f"Decision threshold: {threshold:.2f}. This is the model's score, not a calibrated impact probability.")
            with right:
                st.markdown("#### Case 2 · Diameter regression")
                if diameter_model is None:
                    st.warning("Diameter model not found. Run Notebook 04 successfully, then copy `diameter_best_model.joblib` and `diameter_model_config.json` into the app's Models folder.")
                else:
                    features = diameter_config.get("features", DIAMETER_FEATURES_DEFAULT)
                    X_input = feature_frame(values, features)
                    diameter_prediction = float(diameter_model.predict(X_input)[0])
                    if not np.isfinite(diameter_prediction) or diameter_prediction <= 0:
                        st.warning("The model returned a non-positive or invalid diameter estimate. Review the input values and model artefact.")
                    else:
                        st.metric("Predicted asteroid diameter", f"{diameter_prediction:.4f} km")
                        st.caption("Regression output in kilometres, as trained in Notebook 04.")
            result = {"a": values["a"], "e": values["e"], "q": values["q"], "i": values["i"], "ad": values["ad"], "n": values["n"], "om": values["om"], "w": values["w"], "ma": values["ma"], "rms": values["rms"], "H": values["H"], "albedo": values["albedo"]}
            st.download_button("Download entered asteroid parameters", pd.DataFrame([result]).to_csv(index=False), "asteroid_input.csv", "text/csv")

elif page == "Model Evaluation":
    st.subheader("Model evaluation")
    pha_report = REPORT_DIR / "pha_model_comparison.csv"
    diam_validation = REPORT_DIR / "diameter_model_comparison.csv"
    diam_test = REPORT_DIR / "diameter_final_test_metrics.csv"
    st.markdown("### Case 1 · PHA classification")
    if pha_report.exists():
        df = load_csv(pha_report)
        st.dataframe(df, use_container_width=True, hide_index=True)
        metric_cols = [c for c in ["Precision", "Recall", "F1", "PR_AUC", "ROC_AUC"] if c in df.columns]
        if metric_cols and "Model" in df.columns:
            chart_df = df.set_index("Model")[metric_cols]
            st.bar_chart(chart_df)
    else:
        st.info("Run Notebook 03 to generate Reports/pha_model_comparison.csv.")
    st.markdown("### Case 2 · Diameter regression")
    if diam_validation.exists():
        st.markdown("Validation comparison")
        st.dataframe(load_csv(diam_validation), use_container_width=True, hide_index=True)
    else:
        st.info("Run Notebook 04 to generate Reports/diameter_model_comparison.csv.")
    if diam_test.exists():
        st.markdown("Held-out test result")
        st.dataframe(load_csv(diam_test), use_container_width=True, hide_index=True)
    else:
        st.info("The final held-out test metrics will appear after Notebook 04 completes.")
    st.caption("Classification and regression metrics are displayed separately. Validation model selection is not presented as final held-out test performance.")

elif page == "Dataset Explorer":
    st.subheader("Dataset explorer")
    dataset_path = PROCESSED_DIR / "asteroids_cleaned.csv"
    if dataset_path.exists():
        data = load_csv(dataset_path)
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", f"{len(data):,}")
        c2.metric("Columns", f"{len(data.columns):,}")
        c3.metric("Duplicate rows", f"{int(data.duplicated().sum()):,}")
        st.markdown("### Preview")
        st.dataframe(data.head(100), use_container_width=True)
        st.download_button("Download cleaned dataset", data.to_csv(index=False), "asteroids_cleaned.csv", "text/csv")
        if "pha" in data.columns:
            st.markdown("### PHA target distribution")
            st.bar_chart(data["pha"].value_counts(dropna=False).rename_axis("PHA label").to_frame("Count"))
        if "diameter" in data.columns:
            st.markdown("### Diameter distribution")
            diameters = pd.to_numeric(data["diameter"], errors="coerce").dropna()
            if not diameters.empty:
                st.line_chart(diameters.clip(upper=diameters.quantile(0.99)).reset_index(drop=True).rename("Diameter (km)"))
    else:
        st.warning("Cleaned dataset not found. Run Notebook 02 and copy Processed_Data/asteroids_cleaned.csv into this app's Processed_Data folder.")
        st.write("You can still use the prediction page with the available saved model pipelines.")

st.divider()
st.caption("Planetary Defense Analytics · Educational decision-support prototype · Verify all findings with authoritative orbital data and domain experts.")
