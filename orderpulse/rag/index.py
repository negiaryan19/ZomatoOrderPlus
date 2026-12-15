"""Policy vector (FAISS IndexFlatIP) and lexical (BM25Okapi) index builder."""

import hashlib
import json
import pickle
import re
import shutil
import uuid
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from orderpulse.config import Settings, get_settings
from orderpulse.core.logging import configure_logging, get_logger
from orderpulse.rag.chunker import capture_policy_corpus
from orderpulse.rag.embedder import PolicyEmbedder

_logger = get_logger("orderpulse.rag.index")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9\u0900-\u097F]+")


def tokenize_policy_text(text: str) -> list[str]:
    """Tokenize English, Hinglish, and alphanumeric clause tokens for BM25."""
    return _TOKEN_RE.findall(text.lower())


def compute_corpus_sha256(policies_dir: Path) -> str:
    """Compute a deterministic SHA-256 fingerprint across all Markdown policy files."""
    hasher = hashlib.sha256()
    for md_path in sorted(policies_dir.glob("*.md")):
        hasher.update(md_path.name.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(md_path.read_bytes())
        hasher.update(b"\x00")
    return hasher.hexdigest()


def build_policy_index(
    policies_dir: Path,
    index_dir: Path,
    embedder: PolicyEmbedder | None = None,
    embedding_model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
) -> pd.DataFrame:
    """Parse SOPs, embed clauses once, and atomically publish an immutable generation pointer.

    Each build writes a complete generation under ``index_dir/generations/<gen_id>/``
    and atomically updates ``index_dir/current_gen.json`` via single-file rename so
    concurrent readers stay bound to one consistent generation and prior generations
    remain usable on failure.
    """
    chunks, corpus_sha256 = capture_policy_corpus(policies_dir)
    enc = embedder or PolicyEmbedder(model_name=embedding_model_name)
    model_id = str(getattr(enc, "model_name", None) or embedding_model_name)
    embeddings = enc.encode(chunks["text"].astype(str).tolist()).astype(np.float32)

    dim = int(embeddings.shape[1])
    faiss_index = faiss.IndexFlatIP(dim)
    faiss_index.add(embeddings)

    tokenized_corpus = [tokenize_policy_text(t) for t in chunks["text"].astype(str)]
    bm25 = BM25Okapi(tokenized_corpus)

    chunks_out = chunks.copy()
    chunks_out["embedding"] = [row.tolist() for row in embeddings]

    index_dir.mkdir(parents=True, exist_ok=True)
    generations_root = index_dir / "generations"
    generations_root.mkdir(parents=True, exist_ok=True)

    generation_id = uuid.uuid4().hex
    staging_dir = generations_root / f".staging_{generation_id[:8]}"
    gen_dir = generations_root / generation_id
    pointer_path = index_dir / "current_gen.json"
    tmp_pointer = index_dir / f".current_gen.{generation_id[:8]}.tmp"
    staging_dir.mkdir(parents=True, exist_ok=True)

    try:
        faiss.write_index(faiss_index, str(staging_dir / "faiss.index"))
        with (staging_dir / "bm25.pkl").open("wb") as fh:
            pickle.dump(bm25, fh)
        chunks_out.to_parquet(staging_dir / "chunks.parquet", index=False)

        manifest = {
            "generation_id": generation_id,
            "embedding_model_name": model_id,
            "num_clauses": len(chunks_out),
            "corpus_sha256": corpus_sha256,
        }
        (staging_dir / "index_meta.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )

        staging_dir.replace(gen_dir)
        tmp_pointer.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        tmp_pointer.replace(pointer_path)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        if tmp_pointer.exists():
            tmp_pointer.unlink()

    # Keep current + previous generation cleanly; remove older stale generations
    prior_gens = sorted(
        (p for p in generations_root.iterdir() if p.is_dir() and not p.name.startswith(".")),
        key=lambda p: p.stat().st_mtime,
    )
    for stale_dir in prior_gens[:-2]:
        shutil.rmtree(stale_dir, ignore_errors=True)

    _logger.info(
        "policy_index_built",
        clauses=len(chunks_out),
        index_dir=str(index_dir),
        generation_id=generation_id,
    )
    return chunks_out


def main(settings: Settings | None = None) -> None:
    """Build policy index from settings paths."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)
    build_policy_index(
        policies_dir=cfg.resolve_path(cfg.policies_dir),
        index_dir=cfg.resolve_path(cfg.index_dir),
        embedding_model_name=cfg.embedding_model_name,
    )


if __name__ == "__main__":
    main()
