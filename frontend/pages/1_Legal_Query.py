"""
frontend/pages/1_Legal_Query.py

Numbering the filename (1_...) controls its order in Streamlit's sidebar.
"""

import requests
import streamlit as st

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Legal Query", page_icon="📝", layout="wide")
st.title("📝 Describe Your Legal Problem")

st.warning(
    "Educational information only — not legal advice.",
    icon="⚠️",
)

query = st.text_area(
    "Describe what happened, in your own words:",
    height=150,
    placeholder="e.g. My neighbor broke into my house at night and stole jewelry...",
)

col1, col2 = st.columns([1, 5])
with col1:
    submit = st.button("Analyze", type="primary", use_container_width=True)

if submit:
    if not query or len(query.strip()) < 5:
        st.error("Please enter at least a few words describing your situation.")
    else:
        with st.spinner("Analyzing your query..."):
            try:
                response = requests.post(
                    f"{API_URL}/predict", json={"text": query}, timeout=15
                )
            except requests.exceptions.ConnectionError:
                st.error(
                    "Could not reach the API server. Make sure it's running: "
                    "`uvicorn api.main:app --reload --port 8000`"
                )
                st.stop()

        if response.status_code == 503:
            st.error(
                "Model is not loaded on the server. "
                f"Details: {response.json().get('detail')}"
            )
            st.stop()
        elif response.status_code != 200:
            st.error(f"API error ({response.status_code}): {response.text}")
            st.stop()

        result = response.json()

        st.divider()

        # --- Predicted category + confidence ---
        col_a, col_b = st.columns([2, 1])
        with col_a:
            st.subheader(f"Predicted category: **{result['predicted_category']}**")
        with col_b:
            st.metric("Confidence", f"{result['confidence'] * 100:.1f}%")

        st.progress(result["confidence"])

        # --- Top-3 breakdown ---
        with st.expander("See full confidence breakdown"):
            for item in result["top_categories"]:
                st.write(f"{item['category']}: {item['probability'] * 100:.1f}%")

        st.divider()

        # --- Plain explanation ---
        st.markdown("### 💡 In plain language")
        st.info(result["plain_explanation"])

        # --- Statutory references ---
        st.markdown("### 📚 Relevant statutory provisions")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**BNS Sections**")
            for s in result["bns_sections"] or ["None mapped for this category"]:
                st.write(f"- {s}")
            st.markdown("**BNSS Sections**")
            for s in result["bnss_sections"] or ["None mapped for this category"]:
                st.write(f"- {s}")
        with col2:
            st.markdown("**BSA Sections**")
            for s in result["bsa_sections"] or ["None mapped for this category"]:
                st.write(f"- {s}")
            st.markdown("**Constitution Articles**")
            for s in result["constitution_articles"] or ["None mapped for this category"]:
                st.write(f"- {s}")

        st.divider()
        st.caption(f"Model used: {result['model_used']}")
        st.caption(result["disclaimer"])
