# Indian Legal Assistant (AI-Powered Legal Information System)

> **Disclaimer:** This project provides *educational legal information* only.
> It is **not** a substitute for professional legal advice. Always consult a
> licensed advocate for actual legal matters.

## 1. What this project does

Given a natural-language description of a legal problem, the system:

1. Predicts the **legal issue category** (e.g. theft, cheating, matrimonial dispute).
2. Suggests relevant **BNS** (Bharatiya Nyaya Sanhita, 2023) sections.
3. Suggests relevant **BNSS** (Bharatiya Nagarik Suraksha Sanhita, 2023) sections, where applicable.
4. Suggests relevant **BSA** (Bharatiya Sakshya Adhiniyam, 2023) provisions, where applicable.
5. Suggests relevant **Constitution of India** articles, where applicable.
6. Retrieves **similar Supreme Court / High Court judgments** using semantic search.
7. Summarizes the retrieved judgments.
8. Explains the relevant legal concept in plain language.
9. Reports a **confidence score** for every prediction.

## 2. Architecture

```
Streamlit Frontend  --HTTP-->  FastAPI Backend  -->  ML/NLP Core  -->  Data Layer
(UI, forms, charts)            (REST endpoints)      (models,          (SQLite/Postgres,
                                                        retrieval,        FAISS index,
                                                        explainability)   raw corpora)
```

See `docs/architecture.md` for the full diagram and rationale.

## 3. Project structure

```
indian-legal-assistant/
├── dataset/
│   ├── raw/            # original downloaded datasets, untouched
│   ├── processed/       # cleaned, tokenized, feature-engineered data
│   └── external/        # BNS/BNSS/BSA/Constitution section reference tables
├── models/
│   ├── classical/       # LR, Naive Bayes, RF, XGBoost artifacts
│   ├── transformers/    # fine-tuned BERT / Legal-BERT checkpoints
│   └── embeddings/      # sentence-transformer embeddings cache
├── src/
│   ├── preprocessing/   # text cleaning, tokenization, lemmatization
│   ├── features/        # TF-IDF, embedding feature builders
│   ├── models/           # model classes (training + inference wrappers)
│   ├── retrieval/        # FAISS index building + semantic search
│   ├── explainability/   # confidence scoring, SHAP/attention explanations
│   └── utils/            # shared helpers (config, logging, io)
├── api/                  # FastAPI application
├── frontend/             # Streamlit application
│   └── pages/
├── training/
│   └── notebooks/        # EDA + model training notebooks
├── saved_models/         # final serialized models used by the API
├── tests/                # unit tests (pytest)
├── docs/                 # architecture docs, diagrams, API docs
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── app.py                # convenience entry point
```

## 4. Tech stack

Python · Pandas · NumPy · Scikit-learn · PyTorch · Hugging Face Transformers
(BERT / Legal-BERT) · Sentence-Transformers · FAISS · SQLite/PostgreSQL ·
Streamlit · FastAPI · Docker

## 5. Getting started

```bash
git clone <your-repo-url>
cd indian-legal-assistant
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Run the API:
```bash
uvicorn api.main:app --reload --port 8000
```

Run the frontend (in a second terminal):
```bash
streamlit run frontend/Home.py
```

## 6. Project status

This repository is being built in phases:

- [x] Phase 1 — Architecture & pipeline design
- [ ] Phase 2 — Data collection & preprocessing
- [ ] Phase 3 — Model training & comparison
- [ ] Phase 4 — Semantic judgment search (FAISS)
- [ ] Phase 5 — Streamlit interface
- [ ] Phase 6 — Deployment

## 7. Legal & ethical notes

- This system does **not** give legal advice and must never be presented as doing so.
- All statutory text (BNS/BNSS/BSA/Constitution) must be sourced from official government publications (India Code, Ministry of Law and Justice) and cited.
- Judgment data must come from public sources (e.g. Indian Kanoon, e-Courts, IndianKanoon API/scraping in line with their terms, or curated open datasets).
