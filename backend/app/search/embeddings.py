"""Lazy-loaded sentence-transformers models shared by ingestion and the API.

Models load on first use (not at import) so the API boots fast and tests that don't need them
stay light. Each process holds at most one copy.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

import numpy as np

from app.core.config import get_settings

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder, SentenceTransformer

# BGE models are trained with an instruction prefix on the *query* side only.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_lock = threading.Lock()
_embedder: SentenceTransformer | None = None
_reranker: CrossEncoder | None = None


def _device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_embedder() -> SentenceTransformer:
    global _embedder
    with _lock:
        if _embedder is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(get_settings().embedding_model, device=_device())
            # 256 tokens covers title + structured fields + the first ~1000 chars of the
            # description; halves CPU time vs the 512 default with little quality loss.
            model.max_seq_length = 256
            _embedder = model
    return _embedder


def get_reranker() -> CrossEncoder:
    global _reranker
    with _lock:
        if _reranker is None:
            from sentence_transformers import CrossEncoder

            _reranker = CrossEncoder(get_settings().reranker_model, max_length=384, device="cpu")
    return _reranker


def embed_documents(texts: list[str], batch_size: int = 64) -> np.ndarray[Any, Any]:
    vecs = get_embedder().encode(
        texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
    )
    return np.asarray(vecs, dtype=np.float32)


def embed_query(text: str) -> list[float]:
    vec = get_embedder().encode(
        [BGE_QUERY_PREFIX + text], normalize_embeddings=True, show_progress_bar=False
    )[0]
    return [float(x) for x in vec]


def rerank_scores(query: str, docs: list[str]) -> list[float]:
    if not docs:
        return []
    scores = get_reranker().predict([(query, d) for d in docs], show_progress_bar=False)
    return [float(s) for s in np.asarray(scores).ravel()]
