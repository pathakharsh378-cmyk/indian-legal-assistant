"""
frontend/pages/3_About.py
"""

import streamlit as st

st.set_page_config(page_title="About", page_icon="ℹ️", layout="wide")
st.title("ℹ️ About This Project")

st.markdown(
    """
    ### What is this?

    The **Indian Legal Assistant** is a portfolio/educational project that
    demonstrates an end-to-end applied NLP system: from raw legal text, to a
    trained classification model, to a served API, to a usable web
    interface.

    ### Tech stack

    | Layer | Technology |
    |---|---|
    | Data processing | Pandas, NumPy, NLTK |
    | Classical ML | Scikit-learn (Logistic Regression, Naive Bayes, Random Forest), XGBoost |
    | Deep learning (planned) | PyTorch, Hugging Face Transformers (BERT / Legal-BERT) |
    | Semantic search (planned) | Sentence-Transformers, FAISS |
    | API | FastAPI |
    | Frontend | Streamlit |

    ### Known limitations

    - The current model is trained on a small dataset and should not be
      treated as production-accurate.
    - Statutory section references were compiled by hand for project
      structure and **must be independently verified** against the official
      BNS/BNSS/BSA text on India Code before any real-world use.
    - This tool does not replace a licensed advocate.

    ### Roadmap

    - [x] Data pipeline + classical ML models
    - [x] FastAPI backend + Streamlit frontend
    - [ ] Fine-tuned BERT / Legal-BERT classifier
    - [ ] FAISS-based semantic judgment search
    - [ ] Judgment summarization
    - [ ] Deployment (Render / Streamlit Community Cloud)
    """
)
