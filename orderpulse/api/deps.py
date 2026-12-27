"""FastAPI dependency injection container populated once during app lifespan."""

import time
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx
import numpy as np
import pandas as pd
from fastapi import Request

from orderpulse.agent.graph import ResolutionAgentGraph
from orderpulse.agent.guardrails import InjectionGuard
from orderpulse.agent.llm_client import (
    build_llm_client,
)
from orderpulse.agent.storage import LedgerRepository, SQLiteLedgerRepository
from orderpulse.agent.tools import AgentToolkit, OrderStore
from orderpulse.config import Settings, get_settings
from orderpulse.core.logging import configure_logging, get_logger
from orderpulse.core.protocols import LLMClient
from orderpulse.jobs.broker import RedisStreamBroker
from orderpulse.jobs.notifications import (
    DisabledNotificationAdapter,
    LocalRecordingNotificationAdapter,
    NotificationAdapter,
)
from orderpulse.models.dataset import TEXT_EMBEDDING_DIM, _compute_notes_fingerprint
from orderpulse.models.registry import ModelRegistry, OrderPulsePredictor
from orderpulse.persistence.postgres import PostgresLedgerRepository
from orderpulse.rag.embedder import PolicyEmbedder
from orderpulse.rag.retriever import HybridRetriever

_logger = get_logger("orderpulse.api.deps")


@dataclass
class AppContainer:
    """Shared singleton runtime dependencies initialized once in FastAPI lifespan."""

    settings: Settings
    started_at: float
    predictor: OrderPulsePredictor
    retriever: HybridRetriever
    store: OrderStore
    llm_client: LLMClient
    agent: ResolutionAgentGraph
    shadow_predictor: OrderPulsePredictor | None = None
    broker: RedisStreamBroker | None = None
    notification_adapter: NotificationAdapter | None = None


def _probe_ollama_model(base_url: str, configured_model: str) -> str | None:
    """Check local Ollama ``/api/tags`` once and return ``configured_model`` if pulled."""
    parsed = urlparse(base_url)
    if not parsed.scheme or not parsed.netloc:
        return None
    tags_url = f"{parsed.scheme}://{parsed.netloc}/api/tags"
    try:
        resp = httpx.get(tags_url, timeout=0.5)
        resp.raise_for_status()
        models = resp.json().get("models", [])
    except Exception:
        return None
    if not isinstance(models, list):
        return None
    available = {str(m.get("name", "")) for m in models if isinstance(m, dict)}
    if configured_model in available:
        return configured_model
    if f"{configured_model}:latest" in available:
        return f"{configured_model}:latest"
    return None


def _select_llm_client(
    cfg: Settings,
    llm_client_override: LLMClient | None = None,
) -> LLMClient:
    """Select override, configured provider (OpenAI/Anthropic/Gemini/Ollama), or deterministic fallback."""
    if llm_client_override is not None:
        return llm_client_override

    def _logged_probe(base_url: str, configured_model: str) -> str | None:
        found = _probe_ollama_model(base_url, configured_model)
        if found is not None:
            _logger.info("ollama_live_model_selected", model=found)
        return found

    return build_llm_client(cfg, allow_fallback=True, ollama_probe=_logged_probe)


def _build_note_cache(
    processed_dir: object,
    model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
) -> dict[str, np.ndarray]:
    """Load precomputed kitchen_note embeddings after validating alignment and SHA fingerprint."""
    from pathlib import Path

    p_dir = Path(str(processed_dir))
    feat_path = p_dir / "features.parquet"
    emb_path = p_dir / "kitchen_note_embeddings.parquet"
    if not (feat_path.exists() and emb_path.exists()):
        return {}
    features_meta = pd.read_parquet(feat_path, columns=["order_id", "kitchen_note"])
    embs_df = pd.read_parquet(emb_path)
    if len(features_meta) != len(embs_df):
        _logger.warning(
            "stale_note_embeddings_ignored",
            feat_rows=len(features_meta),
            emb_rows=len(embs_df),
        )
        return {}
    if (
        "order_id" in embs_df.columns
        and not (
            features_meta["order_id"].astype(str).reset_index(drop=True)
            == embs_df["order_id"].astype(str).reset_index(drop=True)
        ).all()
    ):
        _logger.warning("misaligned_note_embeddings_ignored", rows=len(features_meta))
        return {}

    notes_list = features_meta["kitchen_note"].fillna("").astype(str).tolist()
    expected_fp = _compute_notes_fingerprint(notes_list, model_name=model_name)
    has_fp = "notes_fingerprint" in embs_df.columns and len(embs_df) > 0
    cached_fp = str(embs_df["notes_fingerprint"].iloc[0]) if has_fp else ""
    if not has_fp or cached_fp != expected_fp:
        _logger.warning("stale_note_fingerprint_ignored", rows=len(features_meta))
        return {}

    notes = pd.Series(notes_list)
    emb_cols = [f"emb_{i}" for i in range(TEXT_EMBEDDING_DIM)]
    emb_mat = embs_df[emb_cols].to_numpy(dtype=np.float32)
    cache: dict[str, np.ndarray] = {}
    for note, vec in zip(notes, emb_mat, strict=True):
        clean = note.strip()
        if clean and clean not in cache:
            cache[clean] = vec
    return cache


def create_app_container(
    settings: Settings | None = None,
    llm_client_override: LLMClient | None = None,
) -> AppContainer:
    """Load model bundle, FAISS/BM25 index, OrderStore, and agent graph."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    processed_dir = cfg.resolve_path(cfg.processed_dir)
    models_dir = cfg.resolve_path(cfg.models_dir)
    index_dir = cfg.resolve_path(cfg.index_dir)
    policies_dir = cfg.resolve_path(cfg.policies_dir)
    artifacts_dir = cfg.resolve_path(cfg.artifacts_dir)

    registry = ModelRegistry(models_dir)
    pinned_version = cfg.model_version.strip() or None
    bundle = registry.load(pinned_version)

    embedder = PolicyEmbedder(model_name=cfg.embedding_model_name)
    note_cache = _build_note_cache(processed_dir, model_name=cfg.embedding_model_name)
    predictor = OrderPulsePredictor(
        bundle=bundle,
        note_embedding_lookup=note_cache,
        text_encoder=embedder._model,
    )
    shadow_predictor: OrderPulsePredictor | None = None
    shadow_version = cfg.shadow_model_version.strip()
    if shadow_version and shadow_version != bundle.version:
        try:
            shadow_bundle = registry.load(shadow_version)
            shadow_predictor = OrderPulsePredictor(
                bundle=shadow_bundle,
                note_embedding_lookup=note_cache,
                text_encoder=embedder._model,
            )
            _logger.info(
                "shadow_model_loaded",
                champion=bundle.version,
                challenger=shadow_bundle.version,
            )
        except Exception as exc:
            _logger.warning(
                "shadow_model_load_failed",
                challenger=shadow_version,
                error=str(exc),
            )

    retriever = HybridRetriever(
        index_dir=index_dir,
        policies_dir=policies_dir,
        embedder=embedder,
        embedding_model_name=cfg.embedding_model_name,
    )

    ledger_storage: LedgerRepository | None
    if cfg.ledger_backend == "postgres":
        ledger_storage = PostgresLedgerRepository(
            cfg.database_url,
            min_size=cfg.db_pool_min_size,
            max_size=cfg.db_pool_max_size,
            connect_timeout_s=cfg.db_connect_timeout_seconds,
            statement_timeout_ms=cfg.db_statement_timeout_ms,
            auto_migrate=False,
        )
    elif cfg.ledger_backend == "sqlite":
        ledger_storage = SQLiteLedgerRepository(artifacts_dir / "orderpulse.db")
    else:
        ledger_storage = None

    legacy_ledger_path = (
        None if cfg.ledger_backend == "postgres" else (artifacts_dir / "credit_ledger.jsonl")
    )
    store = (
        OrderStore.from_processed_dir(
            processed_dir=processed_dir,
            ledger_path=legacy_ledger_path,
            allow_synthetic_orders=cfg.allow_synthetic_orders,
            storage=ledger_storage,
        )
        if (processed_dir / "features.parquet").exists()
        else OrderStore(
            features_df=pd.DataFrame(),
            ledger_path=legacy_ledger_path,
            allow_synthetic_orders=cfg.allow_synthetic_orders,
            storage=ledger_storage,
        )
    )

    broker: RedisStreamBroker | None = (
        RedisStreamBroker(
            cfg.redis_url,
            stream_name=cfg.job_stream_name,
            consumer_group=cfg.job_consumer_group,
        )
        if cfg.redis_url.strip()
        else None
    )
    notification_adapter: NotificationAdapter = (
        DisabledNotificationAdapter()
        if cfg.notification_adapter == "disabled"
        else LocalRecordingNotificationAdapter(artifacts_dir / "local_notifications.jsonl")
    )

    llm_client = _select_llm_client(cfg, llm_client_override=llm_client_override)

    toolkit = AgentToolkit(predictor=predictor, retriever=retriever, store=store)
    injection_guard = InjectionGuard(embedder=embedder)
    agent = ResolutionAgentGraph(
        toolkit=toolkit,
        llm_client=llm_client,
        injection_guard=injection_guard,
        known_clause_ids=retriever.known_clause_ids,
        audit_log_path=artifacts_dir / "audit_log.jsonl",
        llm_timeout_seconds=cfg.agent_timeout_seconds,
    )
    agent.idempotency_lease_seconds = cfg.idempotency_lease_seconds

    _logger.info(
        "app_container_initialized",
        model_version=bundle.version,
        policy_clauses=len(retriever.known_clause_ids),
        llm_client=type(llm_client).__name__,
        ledger_backend=cfg.ledger_backend,
    )
    return AppContainer(
        settings=cfg,
        started_at=time.monotonic(),
        predictor=predictor,
        retriever=retriever,
        store=store,
        llm_client=llm_client,
        agent=agent,
        shadow_predictor=shadow_predictor,
        broker=broker,
        notification_adapter=notification_adapter,
    )


def get_container(request: Request) -> AppContainer:
    """FastAPI dependency returning the lifespan-initialized ``AppContainer``."""
    container: AppContainer = request.app.state.container
    return container
