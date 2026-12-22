"""Application settings, loaded from environment variables and backend/.env.

Blank values in .env (e.g. ``TOP_K=``) are ignored so the defaults below apply.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

# macOS: torch (sentence-transformers) and faiss each bundle their own OpenMP
# runtime. These settings avoid the "duplicate libomp" abort and tokenizer fork warnings.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from pydantic import field_validator, model_validator  # noqa: E402
from pydantic_settings import BaseSettings, SettingsConfigDict  # noqa: E402

BASE_DIR = Path(__file__).resolve().parents[2]  # .../backend


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    DATABASE_URL: str = "postgresql+psycopg2://localhost:5432/research_companion"
    OPENROUTER_API_KEY: str = ""
    OPENROUTER_MODEL: str = "openai/gpt-4o-mini"
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    FAISS_INDEX_PATH: Path = Path("storage/faiss_indexes/index.faiss")
    UPLOAD_DIR: Path = Path("storage/uploads")
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 150
    TOP_K: int = 8
    SIMILARITY_THRESHOLD: float = 0.12
    MAX_CONTEXT_CHARS: int = 14000
    HISTORY_TURNS: int = 8
    ASSISTANT_NAME: str = "Sage"
    MAX_FILE_SIZE_MB: int = 25
    CORS_ORIGINS: str = "*"

    @model_validator(mode="before")
    @classmethod
    def _drop_blank_values(cls, values: Any) -> Any:
        if isinstance(values, dict):
            return {k: v for k, v in values.items() if not (isinstance(v, str) and not v.strip())}
        return values

    @field_validator("FAISS_INDEX_PATH", "UPLOAD_DIR")
    @classmethod
    def _resolve_relative_to_backend(cls, value: Path) -> Path:
        return value if value.is_absolute() else BASE_DIR / value

    @model_validator(mode="after")
    def _check_chunking(self) -> "Settings":
        if self.CHUNK_SIZE < 100:
            raise ValueError("CHUNK_SIZE must be at least 100")
        if not 0 <= self.CHUNK_OVERLAP < self.CHUNK_SIZE:
            raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE")
        return self

    @property
    def max_file_bytes(self) -> int:
        return self.MAX_FILE_SIZE_MB * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
