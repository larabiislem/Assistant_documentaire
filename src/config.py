"""Configuration centrale de USTHBrain."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Charge le fichier .env local sans écraser les variables déjà présentes.
load_dotenv(BASE_DIR / ".env", override=False)

APP_NAME: str = "USTHBrain"
UNIVERSITY_NAME: str = "USTHB"
UNIVERSITY_FULL_NAME: str = (
    "Université des Sciences et de la Technologie Houari Boumediene"
)
REFUSAL_MESSAGE: str = "Information non disponible dans les documents fournis."

DEFAULT_TOP_K: int = 5
DEFAULT_HYBRID_ALPHA: float = 0.55
DEFAULT_REFUSAL_THRESHOLD: float = 0.20
DEFAULT_MIN_CHUNK_CHARS: int = 120
DEFAULT_MAX_CHUNK_CHARS: int = 800
DEFAULT_CHUNK_OVERLAP: int = 80


def _resolve_path(raw_value: str, fallback: str) -> Path:
    """Résout un chemin relatif par rapport à BASE_DIR."""
    value = (raw_value or fallback).strip()
    path = Path(value)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def _parse_int(raw_value: str, default: int) -> int:
    try:
        return int(str(raw_value).strip())
    except (TypeError, ValueError):
        return default


def _parse_float(raw_value: str, default: float) -> float:
    try:
        return float(str(raw_value).strip())
    except (TypeError, ValueError):
        return default


class Settings(BaseModel):
    """Paramètres d'exécution de l'application USTHBrain."""

    app_name: str = APP_NAME
    llm_api_key: str = ""
    llm_base_url: str = "https://app.ai-grid.io/v1"
    llm_model_name: str = "google/gemma-4-31B"
    llm_model_alias: str = "chat"
    llm_timeout_seconds: int = 60
    llm_temperature: float = 0.1
    corpus_dir: Path = BASE_DIR / "corpus (1)"
    index_dir: Path = BASE_DIR / ".cache" / "index"
    eval_dir: Path = BASE_DIR / "eval"
    top_k: int = DEFAULT_TOP_K
    hybrid_alpha: float = DEFAULT_HYBRID_ALPHA
    refusal_threshold: float = DEFAULT_REFUSAL_THRESHOLD


def _get_config_value(key: str, default: str = "") -> str:
    """Lit une variable depuis l'environnement (.env), puis depuis st.secrets (Streamlit Cloud)."""
    env_val = os.getenv(key)
    if env_val is not None and env_val.strip() != "":
        return env_val.strip()
    try:
        import streamlit as st  # Import tardif pour rester indépendant en CLI/pytest

        if key in st.secrets:
            sec_val = st.secrets[key]
            if sec_val is not None and str(sec_val).strip() != "":
                return str(sec_val).strip()
    except Exception:
        pass
    return default


def get_settings() -> Settings:
    """Lit la configuration courante depuis .env / env / st.secrets (Streamlit Cloud)."""
    load_dotenv(BASE_DIR / ".env", override=False)
    return Settings(
        app_name=_get_config_value("APP_NAME", APP_NAME) or APP_NAME,
        llm_api_key=_get_config_value("LLM_API_KEY", ""),
        llm_base_url=_get_config_value(
            "LLM_BASE_URL", "https://app.ai-grid.io/v1"
        ).rstrip("/"),
        llm_model_name=_get_config_value(
            "LLM_MODEL_NAME", "google/gemma-4-31B"
        ),
        llm_model_alias=_get_config_value("LLM_MODEL_ALIAS", "chat"),
        llm_timeout_seconds=_parse_int(
            _get_config_value("LLM_TIMEOUT_SECONDS", "60"), 60
        ),
        llm_temperature=_parse_float(
            _get_config_value("LLM_TEMPERATURE", "0.1"), 0.1
        ),
        corpus_dir=_resolve_path(
            _get_config_value("CORPUS_DIR", "corpus (1)"), "corpus (1)"
        ),
        index_dir=_resolve_path(
            _get_config_value("INDEX_DIR", ".cache/index"), ".cache/index"
        ),
        eval_dir=_resolve_path(_get_config_value("EVAL_DIR", "eval"), "eval"),
        top_k=_parse_int(_get_config_value("TOP_K", str(DEFAULT_TOP_K)), DEFAULT_TOP_K),
        hybrid_alpha=_parse_float(
            _get_config_value("HYBRID_ALPHA", str(DEFAULT_HYBRID_ALPHA)),
            DEFAULT_HYBRID_ALPHA,
        ),
        refusal_threshold=_parse_float(
            _get_config_value("REFUSAL_THRESHOLD", str(DEFAULT_REFUSAL_THRESHOLD)),
            DEFAULT_REFUSAL_THRESHOLD,
        ),
    )


def masked_api_key(key: str) -> str:
    """Masque une clé API pour un affichage sûr dans l'interface ou les logs."""
    cleaned = (key or "").strip()
    if not cleaned:
        return "Non configurée"
    if len(cleaned) <= 10:
        return "•" * len(cleaned)
    return f"{cleaned[:6]}••••{cleaned[-3:]}"
