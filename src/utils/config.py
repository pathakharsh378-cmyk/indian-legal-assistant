"""
Centralized configuration for the Indian Legal Assistant project.

Why this file exists
---------------------
Hard-coding paths and hyperparameters throughout the codebase makes a project
brittle: change a folder name and you must hunt down every reference to it.
Instead, every path and constant lives in ONE place (this module) and every
other module imports from here. This is the "single source of truth"
pattern, and it is one of the first things reviewers look for in a
production-quality repo.

Usage
-----
    from src.utils.config import Config

    cfg = Config()
    df = pd.read_csv(cfg.RAW_DATA_DIR / "cases.csv")
"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """
    Immutable (frozen=True) container for all project-wide settings.

    Freezing the dataclass prevents accidental mutation of shared config
    at runtime (e.g. one module changing `Config.RANDOM_SEED` and silently
    breaking reproducibility for every other module).
    """

    # --- Project root ---
    # Path(__file__) -> this file's location
    # .resolve()      -> convert to an absolute path
    # .parents[2]     -> go up 3 levels: utils/ -> src/ -> project root
    PROJECT_ROOT: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[2]
    )

    # --- Dataset paths ---
    @property
    def DATASET_DIR(self) -> Path:
        return self.PROJECT_ROOT / "dataset"

    @property
    def RAW_DATA_DIR(self) -> Path:
        return self.DATASET_DIR / "raw"

    @property
    def PROCESSED_DATA_DIR(self) -> Path:
        return self.DATASET_DIR / "processed"

    @property
    def EXTERNAL_DATA_DIR(self) -> Path:
        return self.DATASET_DIR / "external"

    # --- Model paths ---
    @property
    def SAVED_MODELS_DIR(self) -> Path:
        return self.PROJECT_ROOT / "saved_models"

    @property
    def CLASSICAL_MODELS_DIR(self) -> Path:
        return self.PROJECT_ROOT / "models" / "classical"

    @property
    def TRANSFORMER_MODELS_DIR(self) -> Path:
        return self.PROJECT_ROOT / "models" / "transformers"

    @property
    def EMBEDDINGS_DIR(self) -> Path:
        return self.PROJECT_ROOT / "models" / "embeddings"

    # --- Database ---
    DATABASE_URL: str = "sqlite:///./dataset/processed/legal_assistant.db"

    # --- Reproducibility ---
    RANDOM_SEED: int = 42

    # --- NLP / ML constants ---
    MAX_SEQUENCE_LENGTH: int = 256          # max tokens fed to transformer models
    TFIDF_MAX_FEATURES: int = 20_000        # vocabulary cap for TF-IDF
    TEST_SIZE: float = 0.2                  # train/test split ratio
    VALIDATION_SIZE: float = 0.1            # portion of train used for validation

    # --- Retrieval ---
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    TOP_K_JUDGMENTS: int = 5                # how many similar judgments to return

    # --- Transformer models ---
    BERT_MODEL_NAME: str = "bert-base-uncased"
    LEGAL_BERT_MODEL_NAME: str = "nlpaueb/legal-bert-base-uncased"

    # --- Disclaimer shown with every prediction ---
    DISCLAIMER: str = (
        "This output is generated for educational and informational purposes "
        "only. It does NOT constitute legal advice. Please consult a "
        "licensed advocate for any actual legal matter."
    )

    def ensure_directories_exist(self) -> None:
        """
        Create every directory this config references, if missing.

        Called once at application startup (see api/main.py) so that the
        rest of the codebase can assume these folders always exist.
        """
        dirs = [
            self.RAW_DATA_DIR,
            self.PROCESSED_DATA_DIR,
            self.EXTERNAL_DATA_DIR,
            self.SAVED_MODELS_DIR,
            self.CLASSICAL_MODELS_DIR,
            self.TRANSFORMER_MODELS_DIR,
            self.EMBEDDINGS_DIR,
        ]
        for directory in dirs:
            directory.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    # Quick manual check: `python -m src.utils.config`
    cfg = Config()
    cfg.ensure_directories_exist()
    print(f"Project root: {cfg.PROJECT_ROOT}")
    print(f"Raw data dir: {cfg.RAW_DATA_DIR}")
    print(f"Disclaimer:   {cfg.DISCLAIMER}")
