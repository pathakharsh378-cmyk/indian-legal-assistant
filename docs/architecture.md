# System Architecture

## 1. Layered overview

```mermaid
flowchart TD
    subgraph FE[Frontend - Streamlit]
        A1[Home page]
        A2[Legal query page]
        A3[Prediction page]
        A4[Judgment search page]
        A5[Dashboard]
    end

    subgraph API[API layer - FastAPI]
        B1["/predict"]
        B2["/search-judgments"]
        B3["/summarize"]
        B4["/explain"]
    end

    subgraph CORE[ML / NLP core]
        C1[Preprocessing]
        C2[Feature engineering]
        C3[Classification models]
        C4[Semantic retrieval - FAISS]
        C5[Explainability]
    end

    subgraph DATA[Data layer]
        D1[(SQLite / PostgreSQL)]
        D2[(FAISS index)]
        D3[Raw + processed corpora]
    end

    FE -->|HTTP requests| API
    API --> CORE
    CORE --> DATA
```

## 2. Request lifecycle for a prediction

```mermaid
sequenceDiagram
    participant U as User (Streamlit)
    participant A as FastAPI
    participant P as Preprocessing
    participant M as Classifier
    participant R as FAISS Retriever
    participant DB as Database

    U->>A: POST /predict {query text}
    A->>P: clean_text(), tokenize(), lemmatize()
    P-->>A: cleaned tokens
    A->>M: vectorize + predict_proba()
    M-->>A: category, confidence
    A->>DB: lookup BNS/BNSS/BSA/Article mapping for category
    DB-->>A: statutory sections
    A->>R: embed(query) + search(top_k)
    R-->>A: similar judgments
    A-->>U: {category, confidence, sections, judgments, disclaimer}
```

## 3. ML pipeline

1. **Ingestion** — raw legal text datasets loaded into `dataset/raw/`.
2. **Cleaning** — lowercase, remove HTML/special chars, normalize whitespace.
3. **Tokenization** — split into word tokens (spaCy / NLTK).
4. **Lemmatization** — reduce inflected forms to lemma.
5. **Feature engineering** — TF-IDF vectors (classical models) and
   transformer embeddings (BERT/Legal-BERT models).
6. **Model training** — multiple candidate models trained and compared.
7. **Model selection** — best model (by F1 / ROC-AUC on held-out test set)
   promoted to `saved_models/`.
8. **Inference** — FastAPI loads the promoted model once at startup and
   serves predictions with a confidence score attached.

## 4. NLP / retrieval pipeline

1. Encode all indexed judgments once (offline) with a Sentence-Transformer
   model into dense vectors.
2. Build a FAISS index (e.g. `IndexFlatIP` with normalized vectors for
   cosine similarity, or `IndexIVFFlat` for larger corpora).
3. At query time, encode the user's query with the same model.
4. Search the FAISS index for top-k nearest neighbours.
5. Return the corresponding judgment metadata (case name, court, citation,
   snippet) plus similarity scores.
6. Optionally summarize retrieved judgments with an abstractive summarizer.

## 5. Deployment architecture

```mermaid
flowchart LR
    Dev[Developer] -->|git push| GH[GitHub repo]
    GH -->|CI build| Docker[Docker images: api + frontend]
    Docker --> Render[Render / Streamlit Cloud]
    Render --> Users[End users]
```

- Models are loaded **once** at process startup, not per-request.
- API and frontend are deployed as separate services communicating over HTTP.
- Environment variables manage secrets (DB connection strings, etc.) — never
  hard-coded.

## 6. Design principles applied

| Principle | Where it shows up |
|---|---|
| Separation of concerns | Frontend / API / ML core / Data are independent layers |
| Single Responsibility | Each `src/` submodule does exactly one job |
| Reproducibility | `requirements.txt`, fixed random seeds, versioned datasets |
| Testability | Pure functions in `src/`, unit tests in `tests/` |
| Explainability | Every prediction carries a confidence score and disclaimer |
