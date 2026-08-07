"""
Unit tests for src.utils.config.Config

Run with:
    pytest tests/test_config.py -v
"""

from pathlib import Path

import pytest

from src.utils.config import Config


@pytest.fixture
def cfg() -> Config:
    """Provide a fresh Config instance to each test (pytest fixture pattern)."""
    return Config()


def test_project_root_exists(cfg: Config) -> None:
    """The computed project root must actually exist on disk."""
    assert cfg.PROJECT_ROOT.exists()
    assert isinstance(cfg.PROJECT_ROOT, Path)


def test_derived_paths_are_children_of_project_root(cfg: Config) -> None:
    """Every derived path property should live under PROJECT_ROOT."""
    for path in [
        cfg.RAW_DATA_DIR,
        cfg.PROCESSED_DATA_DIR,
        cfg.EXTERNAL_DATA_DIR,
        cfg.SAVED_MODELS_DIR,
    ]:
        assert cfg.PROJECT_ROOT in path.parents


def test_config_is_immutable(cfg: Config) -> None:
    """
    Config is a frozen dataclass; attempting to mutate it must raise.
    This protects reproducibility (see docstring in config.py).
    """
    with pytest.raises(Exception):
        cfg.RANDOM_SEED = 123  # type: ignore[misc]


def test_ensure_directories_exist_creates_folders(tmp_path, monkeypatch) -> None:
    """
    ensure_directories_exist() should create every referenced directory.
    We monkeypatch PROJECT_ROOT to a temp dir so this test never touches
    the real project folders.
    """
    cfg = Config()
    object.__setattr__(cfg, "PROJECT_ROOT", tmp_path)  # bypass frozen=True for the test
    cfg.ensure_directories_exist()

    assert (tmp_path / "dataset" / "raw").exists()
    assert (tmp_path / "dataset" / "processed").exists()
    assert (tmp_path / "saved_models").exists()


def test_disclaimer_is_non_empty_string(cfg: Config) -> None:
    """The educational disclaimer must always be present and non-trivial."""
    assert isinstance(cfg.DISCLAIMER, str)
    assert len(cfg.DISCLAIMER) > 20
    assert "not" in cfg.DISCLAIMER.lower() or "NOT" in cfg.DISCLAIMER
