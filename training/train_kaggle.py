"""
train_kaggle.py
================
Run this on Kaggle (as a Notebook, one cell, or `python train_kaggle.py`
in a Kaggle Notebook environment) to train and compare multiple models
for legal-issue classification.

DATASET (attach this to your Kaggle Notebook first):
    https://www.kaggle.com/datasets/dev523/indian-penal-code-ipc-sections-information

HOW TO USE ON KAGGLE:
    1. Go to kaggle.com -> Create -> New Notebook
    2. On the right panel, click "Add Input" -> search
       "Indian Penal Code (IPC) Sections Information" -> Add
    3. Copy this whole file into a notebook cell (or upload it as a .py
       file via Add Utility Script) and run it.
    4. It will print a comparison table of all models and save the best
       one to /kaggle/working/saved_models/ - download that folder as your
       trained artifact.

WHAT THIS SCRIPT DOES:
    1. Loads the IPC dataset from /kaggle/input/
    2. Cleans the offense description text
    3. Builds a TARGET LABEL: we bucket individual IPC sections into
       broader "legal issue categories" (see CATEGORY_KEYWORDS below) -
       this is what makes the model useful for a real user query instead
       of just memorizing section numbers.
    4. Extracts TF-IDF features
    5. Trains 4 classical models: Logistic Regression, Naive Bayes,
       Random Forest, XGBoost
    6. Compares them with Accuracy / Precision / Recall / F1 / ROC-AUC
    7. Saves the best model + the TF-IDF vectorizer + the label encoder
"""

import glob
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.feature_extraction.text import TfidfVectorizer
from xgboost import XGBClassifier

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# ---------------------------------------------------------------------------
# 1. LOCATE AND LOAD THE DATASET
# ---------------------------------------------------------------------------

def find_dataset_csv() -> Path:
    """
    Kaggle mounts attached datasets under /kaggle/input/<dataset-slug>/.
    We search for any CSV there so this script survives minor filename
    differences. Falls back to a local ./dataset/raw/ path so the SAME
    script also works if you download the CSV manually and run locally.
    """
    kaggle_candidates = glob.glob("/kaggle/input/**/*.csv", recursive=True)
    if kaggle_candidates:
        print(f"Found Kaggle input file: {kaggle_candidates[0]}")
        return Path(kaggle_candidates[0])

    local_candidates = glob.glob("dataset/raw/**/*.csv", recursive=True)
    if local_candidates:
        print(f"Found local file: {local_candidates[0]}")
        return Path(local_candidates[0])

    raise FileNotFoundError(
        "No CSV found. On Kaggle: attach the dataset via 'Add Input'. "
        "Locally: place the downloaded CSV inside dataset/raw/."
    )


def load_and_standardize_columns(csv_path: Path) -> pd.DataFrame:
    """
    Different uploads of this dataset use slightly different column
    names (e.g. 'Description', 'Offense', 'offense_description'). This
    function normalizes whatever it finds into two columns: 'section'
    and 'description'.
    """
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    section_col = next((c for c in df.columns if "section" in c), None)
    desc_col = next(
        (c for c in df.columns if "description" in c or "offense" in c or "offence" in c),
        None,
    )

    if section_col is None or desc_col is None:
        raise ValueError(
            f"Could not find section/description columns automatically. "
            f"Columns found: {list(df.columns)}. "
            f"Edit `section_col` / `desc_col` in load_and_standardize_columns() "
            f"to match your CSV."
        )

    df = df.rename(columns={section_col: "section", desc_col: "description"})
    df = df[["section", "description"]].dropna()
    df = df.drop_duplicates(subset=["description"])
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. BUILD LEGAL-ISSUE CATEGORY LABELS FROM RAW TEXT (keyword-based bucketing)
# ---------------------------------------------------------------------------

# Each category maps to keywords that, if found in the offense description,
# assign that row to the category. This turns 500+ granular IPC sections
# into a manageable set of ~10 categories a user's plain-language query
# will actually match.
CATEGORY_KEYWORDS = {
    "theft_and_property_offenses": ["theft", "steal", "robbery", "dacoity", "burglary", "extort"],
    "assault_and_hurt": ["hurt", "assault", "injury", "grievous", "wound"],
    "murder_and_homicide": ["murder", "homicide", "death", "kill"],
    "cheating_and_fraud": ["cheat", "fraud", "forgery", "counterfeit", "dishonest"],
    "matrimonial_and_family": ["marriage", "dowry", "cruelty", "husband", "wife", "divorce"],
    "sexual_offenses": ["rape", "sexual", "modesty", "outrage"],
    "public_order_and_riot": ["riot", "unlawful assembly", "public tranquility", "affray"],
    "defamation_and_reputation": ["defamation", "reputation", "insult"],
    "criminal_intimidation": ["intimidation", "threat", "criminal force"],
    "kidnapping_and_abduction": ["kidnap", "abduct", "wrongful confinement"],
}


def assign_category(description: str) -> str:
    """Assign one category label based on keyword match; default = 'other_offenses'."""
    text = description.lower()
    for category, keywords in CATEGORY_KEYWORDS.items():
        if any(keyword in text for keyword in keywords):
            return category
    return "other_offenses"


# ---------------------------------------------------------------------------
# 3. TEXT CLEANING
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Lowercase, strip punctuation/numbers, collapse whitespace."""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# 4. MODEL TRAINING + COMPARISON
# ---------------------------------------------------------------------------

def evaluate_model(name, model, X_test, y_test, label_encoder) -> dict:
    """Compute Accuracy, Precision, Recall, F1, and (macro, one-vs-rest) ROC-AUC."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    n_classes = len(label_encoder.classes_)
    y_test_bin = label_binarize(y_test, classes=range(n_classes))

    try:
        roc_auc = roc_auc_score(y_test_bin, y_proba, average="macro", multi_class="ovr")
    except ValueError:
        roc_auc = float("nan")  # can happen if a class is missing from the test split

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "roc_auc_macro": roc_auc,
    }
    print(f"\n=== {name} ===")
    for k, v in metrics.items():
        if k != "model":
            print(f"  {k}: {v:.4f}")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_, zero_division=0))
    return metrics


def main():
    output_dir = Path("saved_models") if not Path("/kaggle/working").exists() else Path("/kaggle/working/saved_models")
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Load data ---
    csv_path = find_dataset_csv()
    df = load_and_standardize_columns(csv_path)
    print(f"Loaded {len(df)} rows after cleaning duplicates/nulls.")

    df["category"] = df["description"].apply(assign_category)
    df["clean_description"] = df["description"].apply(clean_text)

    print("\nCategory distribution:")
    print(df["category"].value_counts())

    # --- Encode labels ---
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["category"])

    # --- TF-IDF features ---
    vectorizer = TfidfVectorizer(max_features=20_000, ngram_range=(1, 2))
    X = vectorizer.fit_transform(df["clean_description"])

    # --- Train/test split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    # --- Define candidate models ---
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        "naive_bayes": MultinomialNB(),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED),
        "xgboost": XGBClassifier(
            eval_metric="mlogloss", random_state=RANDOM_SEED, n_estimators=200
        ),
    }

    results = []
    trained_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[name] = model
        results.append(evaluate_model(name, model, X_test, y_test, label_encoder))

    results_df = pd.DataFrame(results).sort_values("f1_macro", ascending=False)
    print("\n===== MODEL COMPARISON (sorted by F1 macro) =====")
    print(results_df.to_string(index=False))

    # --- Pick and save the best model ---
    best_name = results_df.iloc[0]["model"]
    best_model = trained_models[best_name]
    print(f"\nBest model: {best_name}")

    joblib.dump(best_model, output_dir / "best_model.pkl")
    joblib.dump(vectorizer, output_dir / "tfidf_vectorizer.pkl")
    joblib.dump(label_encoder, output_dir / "label_encoder.pkl")
    results_df.to_csv(output_dir / "model_comparison.csv", index=False)

    with open(output_dir / "best_model_info.json", "w") as f:
        json.dump({"best_model": best_name, "metrics": results_df.iloc[0].to_dict()}, f, indent=2)

    print(f"\nSaved: best_model.pkl, tfidf_vectorizer.pkl, label_encoder.pkl -> {output_dir}")
    print("Download these 3 files from Kaggle's Output panel and place them in")
    print("saved_models/ in your local project folder.")


if __name__ == "__main__":
    main()
