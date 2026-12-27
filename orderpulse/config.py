"""Centralized configuration loaded from environment variables and `.env`."""

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_project_root() -> Path:
    """Resolve repository/runtime root cleanly for both editable and installed packages."""
    pkg_root = Path(__file__).resolve().parent.parent
    if (pkg_root / "data" / "policies").exists():
        return pkg_root
    cwd = Path.cwd()
    if (cwd / "data" / "policies").exists():
        return cwd
    return pkg_root


class Settings(BaseSettings):
    """Application settings for the OrderPulse pipeline, model, agent, and API.

    Attributes:
        project_root: Root directory of the OrderPulse repository.
        raw_orders_path: Path to the raw Kaggle food-delivery CSV.
        policies_dir: Directory containing Markdown SOP policy files.
        processed_dir: Directory for cleaned and feature-engineered Parquet tables.
        artifacts_dir: Base directory for trained models and RAG indices.
        models_dir: Model registry directory holding versioned bundles.
        index_dir: Directory storing FAISS, BM25, and chunk metadata artifacts.
        eval_sets_dir: Directory storing RAG, agent, and injection evaluation sets.
        reports_dir: Directory for weekly reports, figures, and final report.
        random_seed: Global deterministic seed for NumPy, PyTorch, and Python random.
        llm_provider: Configured LLM backend name (e.g., ``ollama``, ``openai``).
        llm_api_key: API key for external LLM provider (never committed).
        model_name: LLM identifier used by the resolution agent.
        llm_base_url: Base URL for OpenAI-compatible or local Ollama endpoint.
        embedding_model_name: SentenceTransformer model used for kitchen notes and RAG.
        model_version: Active model registry version promoted for serving.
        agent_timeout_seconds: Timeout before switching to deterministic fallback.
        api_rate_limit_per_min: Maximum requests per minute per client on the API.
        app_env: Execution environment (development, test, production).
        log_level: Structured logger minimum severity level.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_root: Path = Field(default_factory=_default_project_root)
    raw_orders_path: Path = Path("data/raw/orders_base.csv")
    policies_dir: Path = Path("data/policies")
    processed_dir: Path = Path("data/processed")
    artifacts_dir: Path = Path("artifacts")
    models_dir: Path = Path("artifacts/models")
    index_dir: Path = Path("artifacts/index")
    eval_sets_dir: Path = Path("eval_sets")
    reports_dir: Path = Path("reports")

    random_seed: int = 42
    llm_provider: str = "ollama"
    llm_api_key: str = ""
    model_name: str = "llama3.1:8b"
    llm_base_url: str = "http://localhost:11434/v1"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model_name: str = "gpt-4o-mini"
    anthropic_api_key: str = ""
    anthropic_base_url: str = "https://api.anthropic.com/v1"
    anthropic_model_name: str = "claude-3-5-haiku-latest"
    gemini_api_key: str = ""
    google_api_key: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_model_name: str = "gemini-2.0-flash"
    llm_max_retries: int = Field(default=3, ge=1, le=6)
    llm_input_cost_per_1m_usd: float | None = None
    llm_output_cost_per_1m_usd: float | None = None
    allow_provider_fallback_in_eval: bool = False
    embedding_model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    model_version: str = ""
    shadow_model_version: str = ""
    agent_timeout_seconds: float = 2.5
    api_rate_limit_per_min: int = 60
    api_auth_token: str = "orderpulse-local-dev-token"
    api_customer_tokens: dict[str, str] = Field(default_factory=dict)
    trusted_api_base: str = "http://127.0.0.1:8000"
    allow_synthetic_orders: bool = False
    ledger_backend: Literal["sqlite", "postgres", "jsonl"] = "sqlite"
    database_url: str = ""
    db_pool_min_size: int = Field(default=1, ge=1, le=20)
    db_pool_max_size: int = Field(default=10, ge=1, le=100)
    db_connect_timeout_seconds: float = Field(default=5.0, gt=0.1, le=30.0)
    db_statement_timeout_ms: int = Field(default=5000, ge=100, le=60000)
    idempotency_lease_seconds: int = Field(default=30, ge=5, le=300)
    redis_url: str = ""
    job_stream_name: str = "orderpulse:jobs"
    job_consumer_group: str = "orderpulse-workers"
    job_max_attempts: int = Field(default=5, ge=1, le=20)
    job_lease_seconds: int = Field(default=30, ge=5, le=300)
    job_execution_timeout_seconds: int = Field(default=15, ge=1, le=120)
    outbox_poll_interval_seconds: float = Field(default=0.5, gt=0.05, le=30.0)
    outbox_batch_size: int = Field(default=50, ge=1, le=500)
    notification_adapter: Literal["local_recording", "disabled"] = "local_recording"
    app_env: str = "development"
    log_level: str = "INFO"

    @model_validator(mode="after")
    def _validate_production_security(self) -> "Settings":
        """Reject empty or published development credentials when running in production."""
        if self.app_env.strip().lower() == "production":
            tok = self.api_auth_token.strip()
            has_prod_token = bool(tok) and tok != "orderpulse-local-dev-token"
            if not has_prod_token and not self.api_customer_tokens:
                raise ValueError(
                    "Production mode requires a non-default api_auth_token or api_customer_tokens."
                )
        if self.ledger_backend == "postgres" and not self.database_url.strip():
            raise ValueError("ledger_backend='postgres' requires DATABASE_URL to be configured.")
        if self.db_pool_min_size > self.db_pool_max_size:
            raise ValueError("db_pool_min_size cannot exceed db_pool_max_size.")
        return self

    def resolve_path(self, path: Path) -> Path:
        """Resolve a potentially relative path against ``project_root``.

        Args:
            path: Relative or absolute filesystem path.

        Returns:
            Resolved absolute path.
        """
        if path.is_absolute():
            return path
        return (self.project_root / path).resolve()


def get_settings() -> Settings:
    """Create and return application settings.

    Returns:
        Populated ``Settings`` instance.
    """
    return Settings()
