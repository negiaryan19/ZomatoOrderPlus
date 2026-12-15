"""Hybrid semantic (FAISS cosine) + lexical (BM25) policy retriever with TTL caching."""

import asyncio
import json
import pickle
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from orderpulse.core.decorators import log_execution_latency, ttl_cache
from orderpulse.core.schemas import PolicyChunk
from orderpulse.rag.embedder import PolicyEmbedder
from orderpulse.rag.index import build_policy_index, compute_corpus_sha256, tokenize_policy_text


class HybridRetriever:
    """``Retriever`` combining L2-normalised FAISS cosine similarity and min-max BM25."""

    def __init__(
        self,
        index_dir: Path,
        policies_dir: Path | None = None,
        alpha: float = 0.7,
        embedder: PolicyEmbedder | None = None,
        embedding_model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ) -> None:
        """Load or build FAISS, BM25, chunk metadata, and model-identity manifest.

        Args:
            index_dir: Directory storing ``faiss.index``, ``bm25.pkl``, ``chunks.parquet``, and ``index_meta.json``.
            policies_dir: Optional fallback SOP directory if index artifacts are missing or stale.
            alpha: Hybrid interpolation weight in ``[0, 1]`` for semantic cosine score.
            embedder: Optional shared ``PolicyEmbedder`` instance.
            embedding_model_name: HuggingFace model identifier.
        """
        self.index_dir = index_dir
        self.alpha = alpha
        self.embedder = embedder or PolicyEmbedder(model_name=embedding_model_name)
        expected_model = str(getattr(self.embedder, "model_name", None) or embedding_model_name)

        gen_dir, mismatch_reason = self._resolve_generation_dir(
            index_dir=index_dir,
            policies_dir=policies_dir,
            expected_model=expected_model,
        )
        if gen_dir is None:
            if policies_dir is None:
                raise FileNotFoundError(f"Policy index unusable in {index_dir}: {mismatch_reason}")
            build_policy_index(
                policies_dir=policies_dir,
                index_dir=index_dir,
                embedder=self.embedder,
                embedding_model_name=expected_model,
            )
            gen_dir, mismatch_reason = self._resolve_generation_dir(
                index_dir=index_dir,
                policies_dir=policies_dir,
                expected_model=expected_model,
            )
            if gen_dir is None:
                raise RuntimeError(f"Rebuilt policy index still unusable: {mismatch_reason}")

        self.generation_dir = gen_dir
        self.faiss_index, self.bm25, self.chunks_df = self._load_generation_artifacts(gen_dir)

        bm25_size = int(getattr(self.bm25, "corpus_size", len(self.chunks_df)))
        n_chunks = len(self.chunks_df)
        if n_chunks != int(self.faiss_index.ntotal) or bm25_size != n_chunks:
            if policies_dir is not None:
                build_policy_index(
                    policies_dir=policies_dir,
                    index_dir=index_dir,
                    embedder=self.embedder,
                    embedding_model_name=expected_model,
                )
                rebuilt_dir, rebuild_err = self._resolve_generation_dir(
                    index_dir=index_dir,
                    policies_dir=policies_dir,
                    expected_model=expected_model,
                )
                if rebuilt_dir is None:
                    raise RuntimeError(f"Rebuilt policy index failed check: {rebuild_err}")
                self.generation_dir = rebuilt_dir
                self.faiss_index, self.bm25, self.chunks_df = self._load_generation_artifacts(
                    rebuilt_dir
                )
                bm25_size = int(getattr(self.bm25, "corpus_size", len(self.chunks_df)))
                n_chunks = len(self.chunks_df)
            if n_chunks != int(self.faiss_index.ntotal) or bm25_size != n_chunks:
                raise RuntimeError(
                    f"Corrupt policy index generation in {self.generation_dir}: "
                    f"chunks={n_chunks}, faiss={self.faiss_index.ntotal}, bm25={bm25_size}"
                )
        self.known_clause_ids: set[str] = set(self.chunks_df["clause_id"].astype(str))

    @staticmethod
    def _resolve_generation_dir(
        index_dir: Path,
        policies_dir: Path | None,
        expected_model: str,
    ) -> tuple[Path | None, str]:
        """Resolve and validate active generation directory from ``current_gen.json``."""
        pointer_path = index_dir / "current_gen.json"
        if not pointer_path.exists():
            return None, "artifacts missing"
        try:
            pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None, "invalid generation pointer"
        gen_id = str(pointer.get("generation_id", "")).strip()
        if not gen_id:
            return None, "missing generation_id"
        gen_dir = index_dir / "generations" / gen_id
        faiss_path = gen_dir / "faiss.index"
        bm25_path = gen_dir / "bm25.pkl"
        chunks_path = gen_dir / "chunks.parquet"
        meta_path = gen_dir / "index_meta.json"
        if not (
            faiss_path.exists()
            and bm25_path.exists()
            and chunks_path.exists()
            and meta_path.exists()
        ):
            return None, "generation artifacts incomplete"
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None, "invalid generation manifest"
        if meta.get("embedding_model_name") != expected_model:
            return (
                None,
                f"embedding model mismatch (index={meta.get('embedding_model_name')!r}, requested={expected_model!r})",
            )
        if policies_dir is not None and meta.get("corpus_sha256") != compute_corpus_sha256(
            policies_dir
        ):
            return None, "policy corpus changed"
        return gen_dir, ""

    @staticmethod
    def _load_generation_artifacts(gen_dir: Path) -> tuple[faiss.Index, BM25Okapi, pd.DataFrame]:
        """Load FAISS index, BM25 scorer, and chunks Parquet from one pinned generation."""
        faiss_idx = faiss.read_index(str(gen_dir / "faiss.index"))
        with (gen_dir / "bm25.pkl").open("rb") as fh:
            bm25_obj: BM25Okapi = pickle.load(fh)
        chunks_df = pd.read_parquet(gen_dir / "chunks.parquet")
        return faiss_idx, bm25_obj, chunks_df

    def search_sync(
        self,
        query: str,
        k: int = 5,
        filters: dict[str, str] | None = None,
        alpha: float | None = None,
    ) -> list[PolicyChunk]:
        """Execute synchronous hybrid cosine + min-max BM25 retrieval."""
        if not query.strip():
            return []
        weight = self.alpha if alpha is None else alpha
        n_docs = len(self.chunks_df)
        if n_docs == 0:
            return []

        q_vec = self.embedder.encode([query]).astype(np.float32)
        cos_scores, indices = self.faiss_index.search(q_vec, n_docs)

        # Scatter FAISS scores back to row indices 0..n_docs-1
        dense_arr = np.zeros(n_docs, dtype=np.float32)
        for rank_idx, doc_idx in enumerate(indices[0]):
            if 0 <= int(doc_idx) < n_docs:
                dense_arr[int(doc_idx)] = max(0.0, float(cos_scores[0][rank_idx]))

        tokens = tokenize_policy_text(query)
        bm25_raw = np.asarray(self.bm25.get_scores(tokens), dtype=np.float32)
        b_min, b_max = float(bm25_raw.min()), float(bm25_raw.max())
        bm25_norm = (
            (bm25_raw - b_min) / (b_max - b_min) if b_max > b_min else np.zeros_like(bm25_raw)
        )

        combined = weight * dense_arr + (1.0 - weight) * bm25_norm

        # Apply optional metadata filtering / Gold prioritization
        mask = np.ones(n_docs, dtype=bool)
        if filters:
            sec = filters.get("section")
            if sec:
                sec_mask = self.chunks_df["section"].astype(str).str.lower() == sec.lower()
                if sec_mask.any():
                    mask &= sec_mask.to_numpy()
            if filters.get("is_gold", "").lower() == "true":
                gold_mask = self.chunks_df["section"].astype(str).str.lower() == "gold"
                combined = np.where(gold_mask.to_numpy(), combined + 0.08, combined)

        candidate_idx = np.flatnonzero(mask)
        if len(candidate_idx) == 0:
            candidate_idx = np.arange(n_docs)

        ranked_idx = candidate_idx[np.argsort(combined[candidate_idx])[::-1][:k]]

        results: list[PolicyChunk] = []
        for idx in ranked_idx:
            row = self.chunks_df.iloc[int(idx)]
            cap_val = row["max_credit_inr"]
            cap_float = None if pd.isna(cap_val) else float(cap_val)
            results.append(
                PolicyChunk(
                    clause_id=str(row["clause_id"]),
                    section=str(row["section"]),
                    text=str(row["text"]),
                    max_credit_inr=cap_float,
                    score=round(float(max(0.0, combined[int(idx)])), 4),
                )
            )
        return results

    @log_execution_latency
    @ttl_cache(ttl_seconds=300.0)
    async def search(
        self,
        query: str,
        k: int = 5,
        filters: dict[str, str] | None = None,
    ) -> list[PolicyChunk]:
        """Asynchronously search policy clauses with TTL caching and latency logging.

        Args:
            query: Natural-language query.
            k: Maximum number of clauses to return.
            filters: Optional metadata filters (``section``, ``is_gold``).

        Returns:
            Top-k ranked ``PolicyChunk`` results.
        """
        return await asyncio.to_thread(self.search_sync, query, k, filters)
