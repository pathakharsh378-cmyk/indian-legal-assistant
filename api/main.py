"""
api/main.py
============
FastAPI backend for the Indian Legal Assistant.

RUN LOCALLY
-----------
    uvicorn api.main:app --reload --port 8000

Then open http://localhost:8000/docs for the interactive Swagger UI, or
http://localhost:8000 for a basic health check.

DESIGN NOTE: model loading
---------------------------
The trained model, vectorizer, and label encoder are loaded ONCE at process
startup (module import time) — not inside the request handler. Loading a
pickle file from disk on every request would add significant latency and is
a classic mistake in ML API design; interviewers will ask about this.
"""

import sys
from pathlib import Path
from typing import List

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.text_cleaner import preprocess_for_classical_ml  # noqa: E402
from src.utils.config import Config  # noqa: E402
from src.utils.statute_reference import get_statute_info  # noqa: E402

cfg = Config()

# --------------------------------------------------------------------------
# LOAD MODEL ARTIFACTS ONCE AT STARTUP
# --------------------------------------------------------------------------

SAVED_MODELS_DIR = cfg.SAVED_MODELS_DIR


def _load_artifacts():
    """
    Load the winning model + its vectorizer + label encoder from
    saved_models/. Raises a clear error if any file is missing, rather than
    failing with a confusing pickle error deep in a request handler.
    """
    best_model_path = SAVED_MODELS_DIR / "best_model.txt"
    if not best_model_path.exists():
        raise FileNotFoundError(
            f"{best_model_path} not found. Run training first "
            f"(training/train_classical_models.py) and place its output "
            f"in {SAVED_MODELS_DIR}."
        )

    best_model_name = best_model_path.read_text().strip()
    model_path = SAVED_MODELS_DIR / f"{best_model_name}.pkl"
    vectorizer_path = SAVED_MODELS_DIR / "tfidf_vectorizer.pkl"
    label_encoder_path = SAVED_MODELS_DIR / "label_encoder.pkl"

    for path in [model_path, vectorizer_path, label_encoder_path]:
        if not path.exists():
            raise FileNotFoundError(
                f"Expected file missing: {path}. Make sure all of "
                f"logistic_regression.pkl / naive_bayes.pkl / etc, "
                f"tfidf_vectorizer.pkl, and label_encoder.pkl are in "
                f"{SAVED_MODELS_DIR}."
            )

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    label_encoder = joblib.load(label_encoder_path)
    print(f"Loaded model: {best_model_name}")
    return model, vectorizer, label_encoder, best_model_name


try:
    MODEL, VECTORIZER, LABEL_ENCODER, MODEL_NAME = _load_artifacts()
    MODEL_LOADED = True
    LOAD_ERROR = None
except FileNotFoundError as e:
    # Don't crash the whole app if models aren't trained yet — instead,
    # the /predict endpoint will return a clear 503 error explaining why.
    MODEL, VECTORIZER, LABEL_ENCODER, MODEL_NAME = None, None, None, None
    MODEL_LOADED = False
    LOAD_ERROR = str(e)
    print(f"WARNING: model artifacts not loaded: {LOAD_ERROR}")


# --------------------------------------------------------------------------
# FASTAPI APP SETUP
# --------------------------------------------------------------------------

app = FastAPI(
    title="Indian Legal Assistant API",
    description=(
        "Educational legal-information API. Predicts legal issue category, "
        "suggests relevant statutory sections, and is NOT a substitute for "
        "legal advice."
    ),
    version="0.1.0",
)

# Allow the Streamlit frontend (running on a different port) to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this to your frontend's exact origin in production
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------
# REQUEST / RESPONSE SCHEMAS (pydantic)
# --------------------------------------------------------------------------

class PredictRequest(BaseModel):
    """Request body for POST /predict."""
    text: str = Field(
        ...,
        min_length=5,
        max_length=5000,
        description="Natural-language description of the legal problem.",
        examples=["Someone stole my bike from outside my house last night."],
    )


class CategoryProbability(BaseModel):
    """One category's predicted probability, used to build the confidence breakdown."""
    category: str
    probability: float


class PredictResponse(BaseModel):
    """Response body for POST /predict."""
    predicted_category: str
    confidence: float
    top_categories: List[CategoryProbability]
    bns_sections: List[str]
    bnss_sections: List[str]
    bsa_sections: List[str]
    constitution_articles: List[str]
    plain_explanation: str
    model_used: str
    disclaimer: str


# --------------------------------------------------------------------------
# ROUTES
# --------------------------------------------------------------------------

@app.get("/")
def health_check():
    """Basic health check — confirms the API is up and whether the model loaded."""
    return {
        "status": "ok",
        "model_loaded": MODEL_LOADED,
        "model_name": MODEL_NAME,
        "load_error": LOAD_ERROR,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """
    Predict the legal issue category for a user's query, and return
    relevant statutory references, a confidence score, and a disclaimer.
    """
    if not MODEL_LOADED:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model is not loaded. "
                f"Reason: {LOAD_ERROR}. "
                "Train a model first and place its artifacts in saved_models/."
            ),
        )

    # 1. Preprocess exactly as done during training (same function -> no
    #    training/serving skew, see text_cleaner.py docstring).
    cleaned = preprocess_for_classical_ml(request.text)

    # 2. Vectorize with the SAME fitted TF-IDF vectorizer used in training.
    #    We must use .transform(), never .fit_transform(), at inference time
    #    -- fitting again here would learn a new vocabulary and break
    #    compatibility with the trained model's expected input shape.
    X = VECTORIZER.transform([cleaned])

    # 3. Predict category + full probability distribution.
    predicted_label = MODEL.predict(X)[0]
    probabilities = MODEL.predict_proba(X)[0]

    predicted_category = LABEL_ENCODER.inverse_transform([predicted_label])[0]
    confidence = float(probabilities[predicted_label])

    # 4. Build a sorted top-3 breakdown across ALL categories -- useful for
    #    showing the user "how sure" the model is, not just the top pick.
    category_names = LABEL_ENCODER.inverse_transform(range(len(probabilities)))
    top_categories = sorted(
        [
            CategoryProbability(category=cat, probability=float(prob))
            for cat, prob in zip(category_names, probabilities)
        ],
        key=lambda c: c.probability,
        reverse=True,
    )[:3]

    # 5. Look up statutory references for the predicted category (static
    #    lookup, NOT model-generated -- see statute_reference.py docstring).
    statute_info = get_statute_info(predicted_category)

    return PredictResponse(
        predicted_category=predicted_category,
        confidence=round(confidence, 4),
        top_categories=top_categories,
        bns_sections=statute_info.bns_sections,
        bnss_sections=statute_info.bnss_sections,
        bsa_sections=statute_info.bsa_sections,
        constitution_articles=statute_info.constitution_articles,
        plain_explanation=statute_info.plain_explanation,
        model_used=MODEL_NAME,
        disclaimer=cfg.DISCLAIMER,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
