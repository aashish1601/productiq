"""Application configuration loaded from .env and environment variables."""
from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Capgemini gateway, model, and local FAISS index settings."""

    capgemini_api_base: str
    capgemini_api_key: str
    embedding_model: str
    embedding_dimension: int
    chat_model: str
    chat_fallback_model: str
    index_folder: str

    @classmethod
    def from_env(cls) -> "Settings":
        """Load and validate required gateway settings from .env / environment."""
        load_dotenv(Path(__file__).resolve().parent / ".env")
        load_dotenv()

        api_key = os.getenv("CAPGEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("CAPGEMINI_API_KEY must be configured.")

        return cls(
            capgemini_api_base=os.getenv(
                "CAPGEMINI_API_BASE",
                "https://openai.generative.engine.capgemini.com/v1",
            ).rstrip("/"),
            capgemini_api_key=api_key,
            embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small").strip()
            or "text-embedding-3-small",
            embedding_dimension=int(os.getenv("EMBEDDING_DIMENSION", "1536")),
            chat_model=os.getenv("CHAT_MODEL", "claude-haiku-4-5-20251001").strip()
            or "claude-haiku-4-5-20251001",
            chat_fallback_model=os.getenv("CHAT_FALLBACK_MODEL", "openai.gpt-4o").strip(),
            index_folder=os.getenv("INDEX_FOLDER", "faiss_index").strip() or "faiss_index",
        )

    @classmethod
    def try_from_env(cls) -> "Settings | None":
        """Return Settings if configured, or None for offline fallback mode."""
        try:
            return cls.from_env()
        except Exception:
            return None
