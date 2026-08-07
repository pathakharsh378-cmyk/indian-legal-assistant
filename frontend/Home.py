"""
frontend/Home.py
==================
Entry point for the Streamlit app. Streamlit auto-discovers files in
frontend/pages/ and builds the sidebar navigation from them.

RUN LOCALLY
-----------
    streamlit run frontend/Home.py

Then open the URL it prints (usually http://localhost:8501).

IMPORTANT: the FastAPI backend (api/main.py) must be running separately
on port 8000 for the Prediction and Judgment Search pages to work.
"""

import streamlit as st

st.set_page_config(
    page_title="Indian Legal Assistant",
    page_icon="⚖️",
    layout="wide",
)

st.title("⚖️ Indian Legal Assistant")
st.subheader("AI-powered educational legal information system")

st.warning(
    "**Disclaimer:** This tool provides educational legal information only. "
    "It is NOT a substitute for professional legal advice. Always consult a "
    "licensed advocate for actual legal matters.",
    icon="⚠️",
)

st.markdown(
    """
    ### What this app does

    Describe a legal problem in plain language, and this system will:

    - Predict the likely **legal issue category**
    - Suggest relevant **BNS / BNSS / BSA** sections
    - Suggest relevant **Constitution of India** articles
    - Show a **confidence score** for its prediction
    - (Coming in a later phase) retrieve similar court judgments

    ### How to use it

    Use the sidebar to navigate:
    - **Legal Query** — describe your situation and get a prediction
    - **Dashboard** — view model performance metrics
    - **About** — project background, tech stack, and limitations

    ### Built with

    Python · Scikit-learn · XGBoost · FastAPI · Streamlit
    """
)

st.divider()
st.caption(
    "This is a student/portfolio project. Statutory section references "
    "should be independently verified against official India Code text "
    "before being relied upon for any real matter."
)
