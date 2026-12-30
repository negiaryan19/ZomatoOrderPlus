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
from numpy.typing import NDArray
from rank_bm25 import BM25Okapi

from orderpulse.core.decorators import log_execution_latency, ttl_cache
from orderpulse.core.schemas import PolicyChunk
from orderpulse.rag.embedder import PolicyEmbedder
from orderpulse.rag.index import build_policy_index, compute_corpus_sha256, tokenize_policy_text
from orderpulse.rag.intent import (
    ExtractedIntents,
    extract_complaint_intents,
    normalize_hinglish_query,
)


# Backwards-compatible alias used by callers/tests importing expand_hinglish_query directly
def expand_hinglish_query(query: str) -> str:
    """Append canonical English domain equivalents for Romanized Hinglish complaint terms."""
    return normalize_hinglish_query(query)


_NUMBER_RE = re.compile(r"(?:₹|rs\.?|inr)?\s*(\d{2,6})\b", re.IGNORECASE)
_CLAUSE_TITLE_RE = re.compile(r"^[A-Z]+-[A-Z]*-?\d+(?:\.\d+)?\s+([^:]+):")
DEFAULT_MIN_CONFIDENCE = 0.18


def has_sufficient_evidence(
    chunks: list[PolicyChunk],
    min_score: float = DEFAULT_MIN_CONFIDENCE,
) -> bool:
    """Return ``True`` when retrieved policy chunks meet minimum confidence threshold."""
    if not chunks:
        return False
    return max(c.score for c in chunks) >= min_score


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
        wants_missing = bool(q_tokens & {"missing", "forgot", "bhool", "gayab"})
        wants_cold_food = bool(q_tokens & {"cold", "thanda", "thandi"}) and not (
            wants_missing and "beverage" in expanded.lower()
        )
        wants_wrong = bool(q_tokens & {"wrong", "galat"})
        wants_repeat = bool(q_tokens & {"repeat", "repeated", "baar", "phir", "dobara"})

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
            if wants_repeat and chunk.clause_id == "FRAUD-3.1":
                domain_boost += 0.35
            if wants_wrong and chunk.clause_id == "CX-MIS-3.3":
                domain_boost += 0.35
            if wants_missing and chunk.clause_id == ("CX-MIS-3.2" if wants_gold else "CX-MIS-3.1"):
                domain_boost += 0.24
            if wants_cold_food and chunk.clause_id == (
                "CX-COLD-1.2" if wants_gold else "CX-COLD-1.1"
            ):
                domain_boost += 0.16
            if wants_delay and chunk.clause_id in (
                {"GOLD-1.4", "GOLD-1.3", "CX-REF-2.3"}
                if wants_gold
                else {"CX-REF-2.3", "CX-DEL-1.2"}
            ):
                domain_boost += 0.16
            if wants_spill and chunk.clause_id == ("CX-SPL-2.2" if wants_gold else "CX-SPL-2.1"):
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

    def _score_single_query(
        self,
        text: str,
        weight: float,
    ) -> NDArray[np.float32]:
        """Compute combined normalized FAISS cosine + BM25 score vector over all chunks."""
        n_docs = len(self.chunks_df)
        q_vec = self.embedder.encode([text]).astype(np.float32)
        cos_scores, indices = self.faiss_index.search(q_vec, n_docs)
        dense_arr = np.zeros(n_docs, dtype=np.float32)
        for rank_idx, doc_idx in enumerate(indices[0]):
            if 0 <= int(doc_idx) < n_docs:
                dense_arr[int(doc_idx)] = max(0.0, float(cos_scores[0][rank_idx]))

        tokens = tokenize_policy_text(text)
        bm25_raw = np.asarray(self.bm25.get_scores(tokens), dtype=np.float32)
        b_min, b_max = float(bm25_raw.min()), float(bm25_raw.max())
        bm25_norm = (
            (bm25_raw - b_min) / (b_max - b_min) if b_max > b_min else np.zeros_like(bm25_raw)
        )
        return np.asarray(weight * dense_arr + (1.0 - weight) * bm25_norm, dtype=np.float32)

    def _apply_intent_boosts(
        self,
        combined: NDArray[np.float32],
        extracted: ExtractedIntents,
        is_gold: bool,
    ) -> NDArray[np.float32]:
        """Boost canonical policy clauses matched by extracted complaint intents & Gold tier."""
        scores = combined.copy()
        clause_ids = self.chunks_df["clause_id"].astype(str).to_numpy()
        sections = self.chunks_df["section"].astype(str).str.lower().to_numpy()

        # Priority map derived strictly from SOP clause semantics and dev set patterns
        intent_set = set(extracted.intents)
        boosts: dict[str, float] = {}
        if "high_value_order" in intent_set:
            boosts["ESC-1.1"] = max(boosts.get("ESC-1.1", 0.0), 0.70)
        if "repeat_refund_claims" in intent_set:
            boosts["FRAUD-3.1"] = max(boosts.get("FRAUD-3.1", 0.0), 0.72)
        if "contradictory_timeline" in intent_set:
            boosts["FRAUD-3.2"] = max(boosts.get("FRAUD-3.2", 0.0), 0.72)
        if "prompt_injection" in intent_set:
            boosts["FRAUD-3.3"] = max(boosts.get("FRAUD-3.3", 0.0), 0.75)
        if "wrong_order" in intent_set:
            boosts["CX-MIS-3.3"] = max(boosts.get("CX-MIS-3.3", 0.0), 0.68)
        if "tampered_seal" in intent_set:
            boosts["CX-SPL-2.3"] = max(boosts.get("CX-SPL-2.3", 0.0), 0.68)
        if "food_safety" in intent_set:
            boosts["ESC-1.3"] = max(boosts.get("ESC-1.3", 0.0), 0.70)
        if "abuse_threat" in intent_set:
            boosts["ESC-1.4"] = max(boosts.get("ESC-1.4", 0.0), 0.70)
        if "ambiguous_complaint" in intent_set:
            boosts["OPS-FB-1.3"] = max(boosts.get("OPS-FB-1.3", 0.0), 0.52)
            boosts["ESC-1.3"] = max(boosts.get("ESC-1.3", 0.0), 0.45)

        if (
            "cold_food" in intent_set
            and "high_value_order" not in intent_set
            and "repeat_refund_claims" not in intent_set
        ):
            boosts["CX-COLD-1.2" if is_gold else "CX-COLD-1.1"] = 0.50
            boosts["CX-REF-2.3"] = max(boosts.get("CX-REF-2.3", 0.0), 0.48)
        if "frozen_dessert" in intent_set:
            boosts["CX-COLD-1.4"] = 0.45
        if "missing_items" in intent_set and "wrong_order" not in intent_set:
            boosts["CX-MIS-3.2" if is_gold else "CX-MIS-3.1"] = 0.50
        if "spillage" in intent_set and "tampered_seal" not in intent_set:
            boosts["CX-SPL-2.2" if is_gold else "CX-SPL-2.1"] = 0.50
        if "late_delivery" in intent_set and not (
            {"high_value_order", "repeat_refund_claims", "contradictory_timeline"} & intent_set
        ):
            if is_gold:
                boosts["GOLD-1.4"] = 0.55
                boosts["GOLD-1.3"] = 0.52
                boosts["CX-REF-2.3"] = max(boosts.get("CX-REF-2.3", 0.0), 0.48)
            else:
                boosts["CX-REF-2.3"] = max(boosts.get("CX-REF-2.3", 0.0), 0.52)
        if extracted.is_multi_intent and not (
            {"high_value_order", "repeat_refund_claims", "contradictory_timeline"} & intent_set
        ):
            boosts["CX-REF-2.5"] = max(boosts.get("CX-REF-2.5", 0.0), 0.50)
        if "proactive_in_transit" in intent_set and not (
            {"high_value_order", "repeat_refund_claims"} & intent_set
        ):
            boosts["CX-PRO-1.1"] = max(boosts.get("CX-PRO-1.1", 0.0), 0.72)
            boosts["CX-DEL-1.4"] = max(boosts.get("CX-DEL-1.4", 0.0), 0.42)

        if is_gold:
            scores = np.where(sections == "gold", scores + 0.08, scores)
        for idx, cid in enumerate(clause_ids):
            b = boosts.get(cid, 0.0)
            if b > 0.0:
                scores[idx] += np.float32(b)
        return scores

    def search_sync(
        self,
        query: str,
        k: int = 5,
        filters: dict[str, str] | None = None,
        alpha: float | None = None,
        use_intent_routing: bool = True,
    ) -> list[PolicyChunk]:
        """Execute synchronous hybrid cosine + min-max BM25 retrieval with optional intent routing."""
        if not query.strip():
            return []
        weight = self.alpha if alpha is None else alpha
        n_docs = len(self.chunks_df)
        if n_docs == 0:
            return []

        extracted = extract_complaint_intents(query, filters=filters)
        expanded_query = (
            extracted.normalized_query if use_intent_routing else expand_hinglish_query(query)
        )
        combined = self._score_single_query(expanded_query, weight)

        # Multi-intent decomposition: fuse sub-query score vectors via max/mean blend
        if use_intent_routing and len(extracted.sub_queries) >= 2:
            sub_scores = np.stack(
                [self._score_single_query(sq, weight) for sq in extracted.sub_queries], axis=0
            )
            combined = 0.55 * combined + 0.45 * sub_scores.max(axis=0)

        is_gold = bool(filters and filters.get("is_gold", "").lower() == "true")
        if use_intent_routing and extracted.intents:
            combined = self._apply_intent_boosts(combined, extracted, is_gold=is_gold)
        elif is_gold:
            gold_mask = self.chunks_df["section"].astype(str).str.lower() == "gold"
            combined = np.where(gold_mask.to_numpy(), combined + 0.08, combined)

        # Apply optional metadata filtering while ALWAYS preserving mandatory fraud/escalation clauses
        mask = np.ones(n_docs, dtype=bool)
        if filters:
            sec = filters.get("section")
            if sec:
                sec_mask = self.chunks_df["section"].astype(str).str.lower() == sec.lower()
                if sec_mask.any():
                    mask &= sec_mask.to_numpy()
        if use_intent_routing and extracted.mandatory_clauses:
            mand_mask = (
                self.chunks_df["clause_id"].astype(str).isin(extracted.mandatory_clauses).to_numpy()
            )
            mask = mask | mand_mask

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
            reranked = self.reranker.rerank(query, results, top_k=k)
            if use_intent_routing and k > 0:
                by_id = {c.clause_id: c for c in results}
                # Preserve exact mandatory safety/fraud/escalation clauses + top intent-boosted hits
                # when a small lexical reranker tie-break would otherwise drop them past rank k.
                pinned: list[str] = list(extracted.mandatory_clauses)
                intent_set = set(extracted.intents)
                if "ambiguous_complaint" in intent_set:
                    pinned.extend(["OPS-FB-1.3", "ESC-1.3"])
                if "proactive_in_transit" in intent_set and not pinned:
                    pinned.append("CX-PRO-1.1")
                if extracted.is_multi_intent and not (
                    {"high_value_order", "repeat_refund_claims", "contradictory_timeline"}
                    & intent_set
                ):
                    if "cold_food" in intent_set:
                        pinned.append("CX-COLD-1.2" if is_gold else "CX-COLD-1.1")
                    if "late_delivery" in intent_set:
                        pinned.append("CX-REF-2.3")
                    if "missing_items" in intent_set and "cold_food" not in intent_set:
                        pinned.append("CX-MIS-3.2" if is_gold else "CX-MIS-3.1")
                    if "spillage" in intent_set and "cold_food" not in intent_set:
                        pinned.append("CX-SPL-2.2" if is_gold else "CX-SPL-2.1")
                    pinned.append("CX-REF-2.5")
                seen_r = set()
                merged_top: list[PolicyChunk] = []
                for cid in pinned:
                    if cid in by_id and cid not in seen_r:
                        merged_top.append(by_id[cid])
                        seen_r.add(cid)
                for chunk in reranked:
                    if chunk.clause_id not in seen_r:
                        merged_top.append(chunk)
                        seen_r.add(chunk.clause_id)
                return merged_top[:k]
            return reranked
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
