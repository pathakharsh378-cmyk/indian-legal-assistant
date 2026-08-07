"""
frontend/pages/2_Dashboard.py

Displays the model comparison results produced by
training/train_classical_models.py (saved_models/model_comparison.csv).
"""

from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Dashboard", page_icon="📊", layout="wide")
st.title("📊 Model Performance Dashboard")

SAVED_MODELS_DIR = Path(__file__).resolve().parents[2] / "saved_models"
comparison_path = SAVED_MODELS_DIR / "model_comparison.csv"
confusion_path = SAVED_MODELS_DIR / "confusion_matrices.png"
best_model_path = SAVED_MODELS_DIR / "best_model.txt"

if not comparison_path.exists():
    st.warning(
        "No model comparison data found yet. Run "
        "`python training/train_classical_models.py` first."
    )
    st.stop()

df = pd.read_csv(comparison_path)

if best_model_path.exists():
    best_model = best_model_path.read_text().strip()
    st.success(f"Currently deployed model: **{best_model}**")

st.markdown("### Model comparison")
st.dataframe(
    df.style.highlight_max(
        subset=["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr"],
        color="lightgreen",
    ),
    use_container_width=True,
)

st.markdown("### Metrics chart")
metric_to_plot = st.selectbox(
    "Choose a metric to compare across models:",
    ["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr"],
)
st.bar_chart(df.set_index("model")[metric_to_plot])

if confusion_path.exists():
    st.markdown("### Confusion matrices")
    st.image(str(confusion_path), use_container_width=True)
else:
    st.caption("Confusion matrix image not found.")
