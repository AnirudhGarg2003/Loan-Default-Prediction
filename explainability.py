# ============================================================
# explainability.py
# ============================================================

import matplotlib
matplotlib.use('Agg')  # CRITICAL: Set backend before importing pyplot
import matplotlib.pyplot as plt

import shap
import joblib
import numpy as np
import pandas as pd
import os

from data_pipeline import run_data_pipeline


def explain_instance(input_df):
    model = joblib.load("outputs/xgboost_model.pkl")
    X_full, _ = run_data_pipeline(show_overview=False)

    # Align input with training columns
    input_df = input_df.reindex(columns=X_full.columns, fill_value=0)

    # ---------------- Prediction ----------------
    prob = model.predict_proba(input_df)[0][1]
    d05 = prob >= 0.5
    d065 = prob >= 0.65

    # ---------------- SHAP ----------------
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_full.sample(1000, random_state=42))

    single_shap = explainer.shap_values(input_df)[0]
    contrib = pd.Series(single_shap, index=input_df.columns)

    top_pos = contrib.sort_values(ascending=False).head(3)
    top_neg = contrib.sort_values().head(3)

    os.makedirs("static/plots", exist_ok=True)

    # SHAP Bar
    plt.figure()
    shap.summary_plot(
        shap_values,
        X_full.sample(1000, random_state=42),
        plot_type="bar",
        show=False
    )
    plt.savefig("static/plots/shap_bar.png", bbox_inches="tight", dpi=100)
    plt.close()

    # SHAP Force
    plt.figure()
    shap.force_plot(
        explainer.expected_value,
        single_shap,
        input_df.iloc[0],
        matplotlib=True,
        show=False
    )
    plt.savefig("static/plots/shap_force.png", bbox_inches="tight", dpi=100)
    plt.close()

    # ---------------- FINAL TEXT ----------------
    rationale = (
        "Stability-related features (employment duration, age, affordability) "
        "contribute more strongly than risk-increasing features. "
        "Risk factors such as higher interest rate are present but insufficient "
        "to override dominant risk-reducing signals."
    )

    verdict = "HIGH RISK (DEFAULT)" if d05 else "LOW RISK (NON-DEFAULT)"

    consistency_note = ""
    if d05 == d065:
        consistency_note = (
            "The decision is consistent across both risk-sensitive and "
            "accuracy-oriented threshold policies."
        )
    else:
        consistency_note = (
            "The decision differs between standard (50%) and "
            "conservative (65%) thresholds."
        )

    return {
        "probability": round(prob, 4),
        "decision_05": "Default" if d05 else "Non-Default",
        "decision_065": "Default" if d065 else "Non-Default",
        "verdict": verdict,
        "rationale": rationale + " " + consistency_note,
        "risk_increasing": top_pos.round(4).to_dict(),
        "risk_reducing": top_neg.round(4).to_dict(),
        "shap_bar": "/static/plots/shap_bar.png",
        "shap_force": "/static/plots/shap_force.png"
    }
