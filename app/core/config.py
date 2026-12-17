from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.exceptions import ConfigurationError

MINILM = "sentence-transformers/all-MiniLM-L6-v2"
BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    app_name: str = "Enterprise IT Support Agentic RAG Copilot"
    app_env: str = "development"
    langfuse_enabled: bool = False
    langfuse_public_key: SecretStr = SecretStr("")
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_base_url: str = "https://cloud.langfuse.com"
    llm_provider: Literal["ollama", "groq"] = "ollama"
    ollama_base_url: Literal["http://127.0.0.1:11434", "http://host.docker.internal:11434"] = (
        "http://127.0.0.1:11434"
    )
    ollama_model: str = Field("llama3.2:3b", min_length=1)
    llm_timeout_seconds: int = Field(60, ge=1, le=300)
    llm_retries: int = Field(1, ge=0, le=2)
    groq_api_key: str = ""
    tavily_api_key: str = ""
    vector_backend: Literal["qdrant", "pinecone"] = "qdrant"
    qdrant_path: Path = BASE_DIR / "data" / "qdrant"
    qdrant_collection: str = Field("company_it_kb_v1", pattern=r"^[a-zA-Z0-9_-]+$")
    index_timeout_seconds: int = Field(30, ge=1, le=120)
    pinecone_api_key: str = ""
    pinecone_index_name: str = "enterprise-it-support-rag"
    pinecone_namespace: str = "company-it-kb"
    embedding_model: Literal[MINILM] = MINILM
    embedding_revision: str = Field(
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", pattern=r"^[0-9a-f]{40}$"
    )
    groq_model: str = "llama-3.3-70b-versatile"
    chunk_size: int = Field(900, gt=0)
    chunk_overlap: int = Field(120, ge=0)
    chunk_strategy: Literal["recursive", "section"] = "recursive"
    top_k: int = Field(4, ge=1, le=50)
    grading_enabled: bool = True
    rewrite_enabled: bool = True
    web_enabled: bool = False
    max_concurrent_queries: int = Field(2, ge=1, le=4)
    query_timeout_seconds: int = Field(120, ge=1, le=600)
    max_retries: int = Field(1, ge=0, le=3)
    query_api_key: str = Field(default="", repr=False)
    admin_api_key: str = Field(default="", repr=False)
    max_upload_mb: int = Field(10, ge=1, le=50)
    manifest_path: Path = BASE_DIR / "data" / "ingestion.db"
    audit_db_path: str = str(BASE_DIR / "data" / "audit.db")
    upload_dir: str = str(BASE_DIR / "uploads")
    sample_kb_dir: str = str(BASE_DIR / "data" / "sample_kb")

    @field_validator(
        "query_api_key", "admin_api_key", "groq_api_key", "tavily_api_key", "pinecone_api_key"
    )
    @classmethod
    def discard_placeholders(cls, value: str) -> str:
        value = value.strip()
        if value.lower() in {
            "change-me",
            "replace-with-strong-random-secret",
            "your_secret_admin_key",
            "your_query_api_key",
            "your_groq_api_key",
            "your_pinecone_api_key",
            "your_tavily_api_key",
        }:
            return ""
        return value

    @model_validator(mode="after")
    def validate_chunking(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ConfigurationError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self

    @model_validator(mode="after")
    def validate_backend(self):
        if self.query_api_key and self.query_api_key == self.admin_api_key:
            raise ConfigurationError("Use separate query and admin keys")
        if self.llm_provider == "groq" and not self.groq_api_key:
            raise ConfigurationError("GROQ_API_KEY is required when using Groq")
        if self.llm_provider == "ollama" and self.ollama_model.lower().endswith(
            ("-cloud", ":cloud")
        ):
            raise ConfigurationError("Choose a local Ollama model")
        if self.vector_backend == "pinecone" and not self.pinecone_api_key:
            raise ConfigurationError("PINECONE_API_KEY is required for the Pinecone backend")
        return self

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"), extra="ignore", hide_input_in_errors=True
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
