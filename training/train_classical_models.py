"""
train_classical_models.py
==========================
Trains and compares four classical ML models on the legal query category
classification task: Logistic Regression, Multinomial Naive Bayes,
Random Forest, and XGBoost.

WHERE TO RUN THIS
------------------
This script is written to work in BOTH environments without modification:

1. KAGGLE NOTEBOOK
   - Create a new Kaggle Notebook.
   - Click "Add Input" -> upload `sample_legal_queries.csv` (or your own
     dataset with the same two columns: `text`, `category`) as a Kaggle
     Dataset, OR just upload it as a Notebook input file.
   - Copy this entire file's contents into a notebook cell (or upload it
     as a script and `%run train_classical_models.py`).
   - The script auto-detects the Kaggle input path (/kaggle/input/...).
   - Trained models + metrics + plots are saved to /kaggle/working/,
     which you can then download from the notebook's Output panel.

2. LOCAL MACHINE
   - Place your CSV at: indian-legal-assistant/dataset/raw/sample_legal_queries.csv
   - Run: python training/train_classical_models.py
   - Outputs are saved to: indian-legal-assistant/saved_models/

WHAT IT DOES
------------
1. Loads the labeled dataset.
2. Preprocesses text (clean -> tokenize -> remove stopwords -> lemmatize).
3. Splits into train/test sets (stratified, so class balance is preserved).
4. Vectorizes text with TF-IDF.
5. Trains 4 classical models.
6. Evaluates each with Accuracy, Precision, Recall, F1, ROC-AUC, and a
   confusion matrix.
7. Saves a comparison table (CSV) and the best model (pickle) to disk.
"""

import json
import os
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# 1. ENVIRONMENT-AWARE PATHS
#    Auto-detect whether we're running on Kaggle or locally, so the SAME
#    script works in both places without edits.
# --------------------------------------------------------------------------

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

IS_KAGGLE = os.path.exists("/kaggle/input")

if IS_KAGGLE:
    # Kaggle mounts uploaded datasets under /kaggle/input/<dataset-name>/
    # Update DATASET_NAME below to match whatever you name your uploaded dataset.
    DATASET_NAME = "sample-legal-queries"  # <-- change if you name it differently
    candidate_paths = list(Path("/kaggle/input").rglob("*.csv"))
    if not candidate_paths:
        raise FileNotFoundError(
            "No CSV found under /kaggle/input. Upload your dataset as a "
            "Kaggle Notebook input first."
        )
    DATA_PATH = candidate_paths[0]  # first CSV found
    OUTPUT_DIR = Path("/kaggle/working")
else:
    # Local run: assumes this script lives in <project_root>/training/
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    DATA_PATH = PROJECT_ROOT / "dataset" / "raw" / "sample_legal_queries.csv"
    OUTPUT_DIR = PROJECT_ROOT / "saved_models"

    # Make src/ importable when running this script directly
    sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"Running on Kaggle: {IS_KAGGLE}")
print(f"Data path:         {DATA_PATH}")
print(f"Output dir:        {OUTPUT_DIR}")

# Import our shared preprocessing function (works locally; on Kaggle we
# inline a fallback in case src/ isn't uploaded alongside this script).
try:
    from src.preprocessing.text_cleaner import preprocess_for_classical_ml
except ImportError:
    import re
    import string

    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize

    for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
        try:
            nltk.data.find(pkg)
        except LookupError:
            nltk.download(pkg, quiet=True)

    _lemmatizer = WordNetLemmatizer()
    _stopwords = set(stopwords.words("english"))

    def preprocess_for_classical_ml(text: str) -> str:
        text = text.lower()
        text = re.sub(r"http\S+|www\.\S+", " ", text)
        text = re.sub(r"\d+", " ", text)
        text = text.translate(str.maketrans("", "", string.punctuation))
        text = re.sub(r"\s+", " ", text).strip()
        tokens = word_tokenize(text)
        tokens = [t for t in tokens if t not in _stopwords]
        tokens = [_lemmatizer.lemmatize(t) for t in tokens]
        return " ".join(tokens)


# --------------------------------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------------------------------

df = pd.read_csv(DATA_PATH)
assert {"text", "category"}.issubset(df.columns), (
    f"Expected columns 'text' and 'category', found: {list(df.columns)}. "
    "Rename your columns or edit this script's column names."
)
df = df.dropna(subset=["text", "category"]).drop_duplicates(subset=["text"])
print(f"\nLoaded {len(df)} rows across {df['category'].nunique()} categories.")
print(df["category"].value_counts())

# --------------------------------------------------------------------------
# 3. PREPROCESS
# --------------------------------------------------------------------------

df["clean_text"] = df["text"].apply(preprocess_for_classical_ml)

label_encoder = LabelEncoder()
df["label"] = label_encoder.fit_transform(df["category"])
n_classes = len(label_encoder.classes_)
print(f"\nClasses: {list(label_encoder.classes_)}")

# --------------------------------------------------------------------------
# 4. TRAIN / TEST SPLIT
#    stratify=df["label"] keeps class proportions identical in train & test,
#    which matters a lot on small / imbalanced datasets like this one.
# --------------------------------------------------------------------------

X_train_text, X_test_text, y_train, y_test = train_test_split(
    df["clean_text"],
    df["label"],
    test_size=0.2,
    random_state=RANDOM_SEED,
    stratify=df["label"],
)
print(f"\nTrain size: {len(X_train_text)}  |  Test size: {len(X_test_text)}")

# --------------------------------------------------------------------------
# 5. VECTORIZE (TF-IDF)
#    TF-IDF weights a word by how often it appears in a document, divided by
#    how common it is across all documents — so "theft" (rare, informative)
#    scores higher than "the" (common, uninformative) even without a
#    stopword list.
# --------------------------------------------------------------------------

vectorizer = TfidfVectorizer(max_features=20_000, ngram_range=(1, 2))
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

# --------------------------------------------------------------------------
# 6. DEFINE MODELS
# --------------------------------------------------------------------------

models = {
    "logistic_regression": LogisticRegression(
        max_iter=1000, random_state=RANDOM_SEED
    ),
    "naive_bayes": MultinomialNB(),
    "random_forest": RandomForestClassifier(
        n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1
    ),
    "xgboost": XGBClassifier(
        n_estimators=200,
        random_state=RANDOM_SEED,
        eval_metric="mlogloss",
    ),
}

# --------------------------------------------------------------------------
# 7. TRAIN + EVALUATE EACH MODEL
# --------------------------------------------------------------------------

results = []
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
axes = axes.flatten()

for i, (name, model) in enumerate(models.items()):
    print(f"\n{'='*60}\nTraining: {name}\n{'='*60}")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # predict_proba gives class probabilities -> used for ROC-AUC AND as
    # the "confidence score" the API will later return with each prediction
    try:
        y_proba = model.predict_proba(X_test)
        # multi_class="ovr": one-vs-rest ROC-AUC, standard for multi-class
        roc_auc = roc_auc_score(y_test, y_proba, multi_class="ovr")
    except Exception:
        roc_auc = float("nan")

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "roc_auc_ovr": roc_auc,
    }
    results.append(metrics)
    print(json.dumps(metrics, indent=2))

    # Confusion matrix plot for this model
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=label_encoder.classes_
    )
    disp.plot(ax=axes[i], xticks_rotation=45, colorbar=False, cmap="Blues")
    axes[i].set_title(name)

    # Save each trained model
    joblib.dump(model, OUTPUT_DIR / f"{name}.pkl")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrices.png", dpi=150)
print(f"\nSaved confusion matrix grid to {OUTPUT_DIR / 'confusion_matrices.png'}")

# --------------------------------------------------------------------------
# 8. SAVE COMPARISON TABLE + PICK THE BEST MODEL
# --------------------------------------------------------------------------

results_df = pd.DataFrame(results).sort_values("f1_macro", ascending=False)
results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
print(f"\n{'='*60}\nMODEL COMPARISON (sorted by F1 macro)\n{'='*60}")
print(results_df.to_string(index=False))

best_model_name = results_df.iloc[0]["model"]
print(f"\nBest model: {best_model_name}")

# Save the vectorizer + label encoder alongside the best model — the API
# needs all three at inference time to go from raw text -> category name.
joblib.dump(vectorizer, OUTPUT_DIR / "tfidf_vectorizer.pkl")
joblib.dump(label_encoder, OUTPUT_DIR / "label_encoder.pkl")
with open(OUTPUT_DIR / "best_model.txt", "w") as f:
    f.write(best_model_name)

print(f"\nAll artifacts saved to: {OUTPUT_DIR}")
print("Files: <model_name>.pkl (x4), tfidf_vectorizer.pkl, label_encoder.pkl, "
      "best_model.txt, model_comparison.csv, confusion_matrices.png")
