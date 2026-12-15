"""FastAPI dependency injection container populated once during app lifespan."""

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from fastapi import Request

from orderpulse.agent.graph import ResolutionAgentGraph
from orderpulse.agent.guardrails import InjectionGuard
from orderpulse.agent.llm_client import (
    DeterministicOfflineLLMClient,
    OpenAICompatibleLLMClient,
)
from orderpulse.agent.tools import AgentToolkit, OrderStore
from orderpulse.config import Settings, get_settings
from orderpulse.core.logging import configure_logging, get_logger
from orderpulse.core.protocols import LLMClient
from orderpulse.models.dataset import TEXT_EMBEDDING_DIM
from orderpulse.models.registry import ModelRegistry, OrderPulsePredictor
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


def _build_note_cache(processed_dir: object) -> dict[str, np.ndarray]:
    """Load precomputed kitchen_note embeddings into an O(1) lookup dictionary."""
    from pathlib import Path

    p_dir = Path(str(processed_dir))
    feat_path = p_dir / "features.parquet"
    emb_path = p_dir / "kitchen_note_embeddings.parquet"
    if not (feat_path.exists() and emb_path.exists()):
        return {}
    notes = pd.read_parquet(feat_path, columns=["kitchen_note"])["kitchen_note"].astype(str)
    embs_df = pd.read_parquet(emb_path)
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
    bundle = registry.load(cfg.model_version if (models_dir / cfg.model_version).exists() else None)

    embedder = PolicyEmbedder(model_name=cfg.embedding_model_name)
    note_cache = _build_note_cache(processed_dir)
    predictor = OrderPulsePredictor(
        bundle=bundle,
        note_embedding_lookup=note_cache,
        text_encoder=embedder._model,
    )

    retriever = HybridRetriever(
        index_dir=index_dir,
        policies_dir=policies_dir,
        embedder=embedder,
        embedding_model_name=cfg.embedding_model_name,
    )

    store = (
        OrderStore.from_processed_dir(
            processed_dir=processed_dir,
            ledger_path=artifacts_dir / "credit_ledger.jsonl",
        )
        if (processed_dir / "features.parquet").exists()
        else OrderStore(
            features_df=pd.DataFrame(), ledger_path=artifacts_dir / "credit_ledger.jsonl"
        )
    )

    if llm_client_override is not None:
        llm_client: LLMClient = llm_client_override
    elif cfg.llm_api_key and cfg.llm_api_key != "your-api-key-here":
        llm_client = OpenAICompatibleLLMClient(
            base_url=cfg.llm_base_url,
            model_name=cfg.model_name,
            api_key=cfg.llm_api_key,
            timeout_seconds=cfg.agent_timeout_seconds,
        )
    else:
        llm_client = DeterministicOfflineLLMClient()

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

    _logger.info(
        "app_container_initialized",
        model_version=bundle.version,
        policy_clauses=len(retriever.known_clause_ids),
        llm_client=type(llm_client).__name__,
    )
    return AppContainer(
        settings=cfg,
        started_at=time.monotonic(),
        predictor=predictor,
        retriever=retriever,
        store=store,
        llm_client=llm_client,
        agent=agent,
    )


def get_container(request: Request) -> AppContainer:
    """FastAPI dependency returning the lifespan-initialized ``AppContainer``."""
    container: AppContainer = request.app.state.container
    return container
