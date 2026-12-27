"""Hybrid semantic (FAISS cosine) + lexical (BM25) policy retriever with TTL caching."""

import asyncio
import json
import pickle
import re
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from orderpulse.core.decorators import log_execution_latency, ttl_cache
from orderpulse.core.schemas import PolicyChunk
from orderpulse.rag.embedder import PolicyEmbedder
from orderpulse.rag.index import build_policy_index, compute_corpus_sha256, tokenize_policy_text

_HINGLISH_TERM_MAP: dict[str, str] = {
    "baarish": "monsoon rain waterlogging stormy weather",
    "barish": "monsoon rain waterlogging stormy weather",
    "galat": "wrong incorrect someone else",
    "thanda": "cold food",
    "thandi": "cold food",
    "gali": "abusive profanity harassment",
    "galoch": "abusive profanity harassment",
    "dhamki": "threat legal safety escalation",
    "baar": "repeat repeated frequent",
    "raste": "in transit delivery",
    "raaste": "in transit delivery",
    "khana": "food meal",
    "din": "days window",
    "maang": "claim request refund",
    "chahiye": "request refund credit",
    "ho": "delay elapsed",
    "gaye": "elapsed late",
    "gaya": "elapsed",
    "jam": "congestion traffic jam",
    "paise": "refund credit fee charge",
    "charge": "fee waiver",
    "lag": "charged fee",
    "bina": "without",
    "kam": "missing incomplete",
    "gayab": "missing incomplete",
    "gir": "spillage spill damaged",
    "bikhra": "spillage damage",
    "spill": "spillage damaged leaked container",
    "leaked": "spillage damaged container",
    "leak": "spillage damaged container",
    "pahuncha": "arrived delivery",
    "der": "late delay",
    "beech": "in transit",
}

_NUMBER_RE = re.compile(r"(?:₹|rs\.?|inr)?\s*(\d{2,6})\b", re.IGNORECASE)
_CLAUSE_TITLE_RE = re.compile(r"^[A-Z]+-[A-Z]*-?\d+(?:\.\d+)?\s+([^:]+):")


def expand_hinglish_query(query: str) -> str:
    """Append canonical English domain equivalents for common Romanized Hinglish terms."""
    tokens = tokenize_policy_text(query)
    expansions: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        mapped = _HINGLISH_TERM_MAP.get(tok)
        if mapped and mapped not in seen:
            expansions.append(mapped)
            seen.add(mapped)
    # Surface numeric domain cues for threshold-governed SOP clauses
    for num_str in _NUMBER_RE.findall(query):
        val = int(num_str)
        if val > 2500 and "high value order threshold" not in seen:
            expansions.append("high value order threshold escalate")
            seen.add("high value order threshold")
        elif val > 500 and "high credit ceiling" not in seen:
            expansions.append("high requested credit ceiling escalate")
            seen.add("high credit ceiling")
    if "baar baar" in query.lower() and "repeat claims" not in seen:
        expansions.append("repeat claims fraud")
    if not expansions:
        return query
    return f"{query} {' '.join(expansions)}"


class PolicyReranker(Protocol):
    """Protocol for stage-2 reranking of candidate policy chunks."""

    def rerank(self, query: str, candidates: list[PolicyChunk], top_k: int) -> list[PolicyChunk]:
        """Return ``top_k`` candidates reordered by stage-2 relevance."""
        ...


class HybridDomainReranker:
    """Zero-network stage-2 reranker combining stage-1 rank, title overlap, and threshold match."""

    def rerank(self, query: str, candidates: list[PolicyChunk], top_k: int) -> list[PolicyChunk]:
        """Rerank top hybrid candidates using expanded Hinglish/English title and threshold cues."""
        if len(candidates) <= 1:
            return candidates[:top_k]

        expanded = expand_hinglish_query(query)
        q_tokens = set(tokenize_policy_text(expanded))
        nums = [int(n) for n in _NUMBER_RE.findall(query)]
        has_high_value = any(n > 2500 for n in nums)
        wants_delay = bool(
            q_tokens & {"delay", "late", "min", "minutes", "monsoon", "jam", "elapsed"}
        )
        wants_spill = bool(q_tokens & {"spill", "spillage", "leaked", "leak", "bikhra", "gir"})
        wants_gold = bool(q_tokens & {"gold"})
        wants_fallback = bool(q_tokens & {"fallback", "timeout", "outage", "provider"})

        scored: list[tuple[float, PolicyChunk]] = []
        for rank_idx, chunk in enumerate(candidates):
            title_match = _CLAUSE_TITLE_RE.match(chunk.text)
            title_tokens = set(
                tokenize_policy_text(title_match.group(1) if title_match else chunk.text[:80])
            )
            body_tokens = set(tokenize_policy_text(chunk.text))

            title_overlap = len(q_tokens & title_tokens) / max(len(title_tokens), 1)
            body_overlap = len(q_tokens & body_tokens) / max(len(q_tokens), 1)
            rrf_prior = 1.0 / (rank_idx + 4)

            domain_boost = 0.0
            if has_high_value and chunk.clause_id == "ESC-1.1":
                domain_boost += 0.45
            if wants_delay and chunk.clause_id in {
                "CX-REF-2.3",
                "GOLD-1.4",
                "GOLD-1.3",
                "CX-DEL-1.2",
            }:
                domain_boost += 0.14
            if wants_spill and chunk.clause_id in {"CX-SPL-2.1", "CX-SPL-2.2"}:
                domain_boost += 0.20
            if wants_gold and chunk.section == "gold":
                domain_boost += 0.12
            if wants_fallback and chunk.clause_id in {"OPS-FB-1.1", "OPS-FB-1.2"}:
                domain_boost += 0.22

            final_score = (
                0.45 * chunk.score
                + 0.30 * rrf_prior
                + 0.25 * title_overlap
                + 0.20 * body_overlap
                + domain_boost
            )
            scored.append((final_score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            chunk.model_copy(update={"score": round(max(0.0, float(score)), 4)})
            for score, chunk in scored[:top_k]
        ]


class CrossEncoderReranker:
    """Optional HuggingFace ``CrossEncoder`` stage-2 reranker with local-cache-first load."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        """Initialize CrossEncoder on CPU (preferring local HuggingFace cache)."""
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        try:
            self._model = CrossEncoder(model_name, device="cpu", local_files_only=True)
        except Exception:
            self._model = CrossEncoder(model_name, device="cpu")

    def rerank(self, query: str, candidates: list[PolicyChunk], top_k: int) -> list[PolicyChunk]:
        """Score ``(query, candidate.text)`` pairs via cross-encoder and return top ``top_k``."""
        if not candidates:
            return []
        expanded = expand_hinglish_query(query)
        pairs = [(expanded, c.text) for c in candidates]
        raw_scores = np.asarray(
            self._model.predict(pairs, show_progress_bar=False), dtype=np.float32
        )
        order = np.argsort(raw_scores)[::-1][:top_k]
        return [
            candidates[int(idx)].model_copy(
                update={"score": round(max(0.0, float(raw_scores[int(idx)])), 4)}
            )
            for idx in order
        ]


class HybridRetriever:
    """``Retriever`` combining L2-normalised FAISS cosine similarity and min-max BM25."""

    def __init__(
        self,
        index_dir: Path,
        policies_dir: Path | None = None,
        alpha: float = 0.5,
        embedder: PolicyEmbedder | None = None,
        embedding_model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        reranker: PolicyReranker | None = None,
        use_reranker: bool = True,
    ) -> None:
        """Load or build FAISS, BM25, chunk metadata, model-identity manifest, and stage-2 reranker.

        Args:
            index_dir: Directory storing ``faiss.index``, ``bm25.pkl``, ``chunks.parquet``, and ``index_meta.json``.
            policies_dir: Optional fallback SOP directory if index artifacts are missing or stale.
            alpha: Hybrid interpolation weight in ``[0, 1]`` for semantic cosine score.
            embedder: Optional shared ``PolicyEmbedder`` instance.
            embedding_model_name: HuggingFace model identifier.
            reranker: Optional custom stage-2 ``PolicyReranker`` implementation.
            use_reranker: Whether to apply stage-2 reranking (defaults to ``HybridDomainReranker``).
        """
        self.index_dir = index_dir
        self.alpha = alpha
        self.embedder = embedder or PolicyEmbedder(model_name=embedding_model_name)
        self.use_reranker = use_reranker
        self.reranker: PolicyReranker | None = (
            (reranker or HybridDomainReranker()) if use_reranker else None
        )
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

        expanded_query = expand_hinglish_query(query)
        q_vec = self.embedder.encode([expanded_query]).astype(np.float32)
        cos_scores, indices = self.faiss_index.search(q_vec, n_docs)

        # Scatter FAISS scores back to row indices 0..n_docs-1
        dense_arr = np.zeros(n_docs, dtype=np.float32)
        for rank_idx, doc_idx in enumerate(indices[0]):
            if 0 <= int(doc_idx) < n_docs:
                dense_arr[int(doc_idx)] = max(0.0, float(cos_scores[0][rank_idx]))

        tokens = tokenize_policy_text(expanded_query)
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

        stage1_k = max(k, min(n_docs, 10)) if self.reranker is not None else k
        ranked_idx = candidate_idx[np.argsort(combined[candidate_idx])[::-1][:stage1_k]]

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
        if self.reranker is not None:
            return self.reranker.rerank(query, results, top_k=k)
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
