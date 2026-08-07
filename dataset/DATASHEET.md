# Datasheet: Legal Query Category Dataset

Following the "Datasheets for Datasets" framework (Gebru et al., 2018) — a
standard practice for documenting ML datasets, and something interviewers
specifically look for when they ask "how do you handle data documentation?"

## 1. Motivation

- **Why was this dataset created?**
  To train a text classifier that maps a citizen's plain-language description
  of a legal problem to a legal issue **category** (e.g. Theft, Cheating and
  Fraud, Cybercrime, Matrimonial Dispute, Assault, Property Dispute,
  Employment Dispute, Motor Vehicle Accident). The category is then used to
  look up relevant BNS/BNSS/BSA/Constitutional provisions from a separate
  reference table.

- **Who created it?**
  `dataset/raw/sample_legal_queries.csv` is a small **synthetic starter
  dataset** written for this project to validate the pipeline end-to-end. It
  is NOT sufficient for a production-quality classifier and must be replaced
  or heavily augmented with a real dataset (see Section 6).

## 2. Composition

| Field | Type | Description |
|---|---|---|
| `text` | string | Plain-language description of a legal problem, written the way a citizen would phrase it |
| `category` | string (categorical) | One of 8 legal issue categories |

- **Rows:** 39 (starter set only — intentionally small)
- **Categories (8):** Theft, Cheating and Fraud, Cybercrime, Matrimonial
  Dispute, Assault, Property Dispute, Employment Dispute, Motor Vehicle
  Accident
- **Class balance:** Roughly 5 examples per category (balanced by design,
  which real-world data will NOT be — see Section 5).
- **Missing values:** None in the starter set.
- **Language:** English only.

## 3. Collection process

The starter rows were manually authored to be representative of common
first-information-report (FIR) style complaints, for pipeline-testing
purposes only — they are not drawn from real complaints or real people.

## 4. Preprocessing

Applied in `src/preprocessing/`:
1. Lowercasing
2. Removing punctuation/special characters
3. Tokenization
4. Stopword removal (for classical TF-IDF models only — NOT applied before
   transformer models, which need natural sentence structure)
5. Lemmatization

## 5. Known limitations (be upfront about these — this is what separates a
   junior from a senior candidate in an interview)

- **Too small to train a reliable model.** 39 rows will overfit almost any
  classifier. It exists purely to prove the pipeline runs end-to-end.
- **Synthetic, not real-world.** Real complaints are messier, longer, mix
  multiple issues in one query, and are class-imbalanced (theft and cheating
  cases vastly outnumber others in real FIR data).
- **English only.** A production system for India needs Hindi and regional
  language support.
- **No overlapping/multi-label cases.** Real legal queries often span more
  than one category (e.g. theft + assault in the same incident). This
  dataset is single-label only.

## 6. Recommended real datasets to scale up with

| Dataset | What it contains | Where |
|---|---|---|
| **ILDC / LeSICiN** (IPC statute identification) | Real fact patterns mapped to relevant IPC sections — closest match to this project's task | Saptarshi Ghosh's lab page (AAAI 2022 / COLING 2020 papers), linked from IIT Kharagpur's legal NLP group |
| **IPC Sections Information** (Kaggle) | Section-wise IPC description, offense, and punishment text — good for building the **statute reference table**, not for query classification directly | kaggle.com/datasets/dev523/indian-penal-code-ipc-sections-information |
| **LLM Fine-Tuning Dataset of Indian Legal Texts** (Kaggle) | QA pairs on IPC/CrPC/Constitution | kaggle.com/datasets/akshatgupta7/llm-fine-tuning-dataset-of-indian-legal-texts |
| **InLegalBERT / InCaseLawBERT** (pretrained models, not a dataset) | Legal-domain BERT pretrained on Indian court judgments — use as your Legal-BERT backbone instead of generic `legal-bert-base-uncased` | HuggingFace: `law-ai/InLegalBERT` |

**Note:** BNS/BNSS/BSA are the *new* codes (effective July 2024) that
replaced IPC/CrPC/Evidence Act. Most public datasets are still labeled with
old IPC section numbers. You will need a **mapping table (IPC → BNS)** —
this is publicly available from the Ministry of Home Affairs and is a
required preprocessing step, not optional. We'll build this in Phase 2.

## 7. Distribution & license

This starter file is original content created for this project and may be
used/modified freely within it. Any real dataset you substitute must be
checked individually for its own license before redistribution (Kaggle
datasets carry their own license per-dataset — check before publishing your
trained model or the raw data in your public GitHub repo).

## 8. Maintenance

Owner: you (project author). Update this datasheet every time you add,
remove, or re-source a dataset, so the documentation never drifts from the
actual data in `dataset/raw/`.
