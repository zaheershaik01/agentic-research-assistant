"""BM25, vector, hybrid fusion, and local cross-encoder reranking."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from langchain_core.documents import Document

from app.services.embeddings import get_cross_encoder, rerank_scores
from app.services.rag_store import get_metadata_store, get_vector_store, owner_of
from app.visitor import visible_owners

RetrievalMode = Literal["hybrid", "vector", "bm25"]
RRF_CONSTANT = 60  # Reciprocal Rank Fusion constant used to combine independent ranks.
BM25_K1 = 1.5
BM25_B = 0.75


class RerankerUnavailableError(RuntimeError):
    """Raised when the configured local cross-encoder cannot load or score results."""


@dataclass
class RetrievalMatch:
    """One chunk plus the scores/ranks produced by each retrieval stage."""

    document: Document
    distance: float | None = None
    bm25_score: float | None = None
    vector_rank: int | None = None
    bm25_rank: int | None = None
    fusion_score: float | None = None
    rerank_score: float | None = None


@dataclass
class _BM25Index:
    """Compact in-memory lexical index, rebuilt after ingestion and cached per process."""

    documents: list[Document]
    term_frequencies: list[Counter[str]]
    document_lengths: list[int]
    average_length: float
    inverse_document_frequency: dict[str, float]
    postings: dict[str, list[int]]


def _tokenize(text: str) -> list[str]:
    """Normalize words consistently for PDF chunks and user search queries."""
    return re.findall(r"[\w]+", text.casefold(), flags=re.UNICODE)


def _chunk_key(document: Document) -> tuple[str, int, int, str]:
    """Make the same Chroma chunk deduplicate across BM25 and vector results."""
    return (
        str(document.metadata.get("source", "")),
        int(document.metadata.get("page", 1)),
        int(document.metadata.get("start_index", 0)),
        document.page_content,
    )


@lru_cache(maxsize=1)
def _get_bm25_index() -> _BM25Index:
    """Load stored text once and precompute term frequencies and postings."""
    stored = get_metadata_store().get(include=["documents", "metadatas"])
    raw_texts = stored.get("documents") or []
    raw_metadata = stored.get("metadatas") or []

    documents: list[Document] = []
    term_frequencies: list[Counter[str]] = []
    document_lengths: list[int] = []
    document_frequency: Counter[str] = Counter()
    postings: dict[str, list[int]] = {}

    for position, text in enumerate(raw_texts):
        if not text or not text.strip():
            continue
        metadata = raw_metadata[position] if position < len(raw_metadata) else {}
        document = Document(page_content=text, metadata=metadata or {})
        tokens = _tokenize(text)
        frequencies = Counter(tokens)
        document_id = len(documents)

        documents.append(document)
        term_frequencies.append(frequencies)
        document_lengths.append(len(tokens))

        # The inverted postings list means a query only scores chunks containing its terms.
        for term in frequencies:
            document_frequency[term] += 1
            postings.setdefault(term, []).append(document_id)

    corpus_size = len(documents)
    average_length = sum(document_lengths) / corpus_size if corpus_size else 1.0
    # BM25's smoothed IDF keeps rare terms useful without dividing by zero.
    inverse_document_frequency = {
        term: math.log(1 + (corpus_size - frequency + 0.5) / (frequency + 0.5))
        for term, frequency in document_frequency.items()
    }
    return _BM25Index(
        documents=documents,
        term_frequencies=term_frequencies,
        document_lengths=document_lengths,
        average_length=average_length,
        inverse_document_frequency=inverse_document_frequency,
        postings=postings,
    )


def invalidate_retrieval_caches() -> None:
    """Make newly ingested or replaced PDF chunks visible to lexical retrieval."""
    _get_bm25_index.cache_clear()


def _get_cross_encoder():
    """Load the local quantized reranker once; it never calls a model API."""
    try:
        return get_cross_encoder()
    except Exception as exc:
        raise RerankerUnavailableError(
            "Could not load the local reranker model. Check the network for its first download, "
            "or turn reranking off."
        ) from exc


def _metadata_filter(source: str | None, owners: list[str] | None) -> dict | None:
    """Build the Chroma filter for an optional paper and the owners visible to this request."""
    conditions = []
    if source:
        conditions.append({"source": source})
    if owners is not None:
        conditions.append({"owner": {"$in": owners}})
    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def _bm25_candidates(
    query: str,
    limit: int,
    source: str | None,
    owners: list[str] | None,
) -> list[tuple[Document, float]]:
    """Score matching chunks with BM25, optionally restricting them to one paper."""
    index = _get_bm25_index()
    query_terms = set(_tokenize(query))
    candidate_ids = {
        document_id
        for term in query_terms
        for document_id in index.postings.get(term, [])
    }

    scores: list[tuple[int, float]] = []
    for document_id in candidate_ids:
        document = index.documents[document_id]
        if source and document.metadata.get("source") != source:
            continue
        if owners is not None and owner_of(document.metadata) not in owners:
            continue

        frequencies = index.term_frequencies[document_id]
        length = index.document_lengths[document_id]
        score = 0.0
        for term in query_terms:
            term_frequency = frequencies.get(term, 0)
            if not term_frequency:
                continue
            idf = index.inverse_document_frequency[term]
            length_normalizer = BM25_K1 * (
                1 - BM25_B + BM25_B * length / index.average_length
            )
            score += idf * (
                term_frequency * (BM25_K1 + 1) / (term_frequency + length_normalizer)
            )
        if score > 0:
            scores.append((document_id, score))

    # Stable document ordering makes ties deterministic between requests.
    scores.sort(key=lambda item: (-item[1], item[0]))
    return [(index.documents[doc_id], score) for doc_id, score in scores[:limit]]


def _rerank(question: str, candidates: list[RetrievalMatch]) -> None:
    """Apply a neural relevance model to the small fused candidate set in batches."""
    if not candidates:
        return
    _get_cross_encoder()
    try:
        scores = rerank_scores(question, [match.document.page_content for match in candidates])
        for match, score in zip(candidates, scores):
            match.rerank_score = score
    except Exception as exc:
        raise RerankerUnavailableError(
            "The cross-encoder model loaded but could not score the retrieved passages. "
            "Check the backend terminal, model cache, and configured device."
        ) from exc


def hybrid_search(
    question: str,
    top_k: int,
    candidate_k: int = 12,
    retrieval_mode: RetrievalMode = "hybrid",
    rerank: bool = True,
    source: str | None = None,
) -> list[RetrievalMatch]:
    """Retrieve with BM25/vector, fuse ranks, optionally rerank, and return final chunks."""
    # The candidate pool is bounded to keep the cross-encoder's CPU work predictable.
    candidate_limit = max(top_k, candidate_k)
    # Public demo: only the shared papers plus this visitor's own uploads are searchable.
    owners = visible_owners()
    metadata_filter = _metadata_filter(source, owners)
    matches_by_key: dict[tuple[str, int, int, str], RetrievalMatch] = {}

    # Chroma may reject a nearest-neighbor query against a brand-new empty collection.
    if retrieval_mode in {"vector", "hybrid"} and not get_metadata_store().get(limit=1).get("ids"):
        return []

    if retrieval_mode in {"vector", "hybrid"}:
        vector_results = get_vector_store().similarity_search_with_score(
            question,
            k=candidate_limit,
            filter=metadata_filter,
        )
        for rank, (document, distance) in enumerate(vector_results, start=1):
            key = _chunk_key(document)
            match = matches_by_key.setdefault(key, RetrievalMatch(document=document))
            match.distance = float(distance)
            match.vector_rank = rank

    if retrieval_mode in {"bm25", "hybrid"}:
        lexical_results = _bm25_candidates(question, candidate_limit, source, owners)
        for rank, (document, score) in enumerate(lexical_results, start=1):
            key = _chunk_key(document)
            match = matches_by_key.setdefault(key, RetrievalMatch(document=document))
            match.bm25_score = float(score)
            match.bm25_rank = rank

    candidates = list(matches_by_key.values())
    if retrieval_mode == "vector":
        candidates.sort(key=lambda match: match.distance if match.distance is not None else math.inf)
    elif retrieval_mode == "bm25":
        candidates.sort(key=lambda match: match.bm25_score or 0.0, reverse=True)
    else:
        # RRF combines rank positions rather than comparing incompatible score scales.
        for match in candidates:
            score = 0.0
            if match.vector_rank is not None:
                score += 1 / (RRF_CONSTANT + match.vector_rank)
            if match.bm25_rank is not None:
                score += 1 / (RRF_CONSTANT + match.bm25_rank)
            match.fusion_score = score
        candidates.sort(key=lambda match: match.fusion_score or 0.0, reverse=True)

    if rerank:
        _rerank(question, candidates)
        # Stable fusion order breaks equal neural scores without discarding provenance.
        candidates.sort(
            key=lambda match: (
                -(match.rerank_score if match.rerank_score is not None else -math.inf),
                -(match.fusion_score or 0.0),
            )
        )

    return candidates[:top_k]


def search_chunks_by_source(
    question: str,
    filenames: list[str],
    top_k_per_source: int,
    candidate_k: int = 10,
    retrieval_mode: RetrievalMode = "hybrid",
    rerank: bool = True,
) -> dict[str, list[RetrievalMatch]]:
    """Run the same hybrid pipeline per paper so every selected source is represented."""
    return {
        filename: hybrid_search(
            question=question,
            top_k=top_k_per_source,
            candidate_k=candidate_k,
            retrieval_mode=retrieval_mode,
            rerank=rerank,
            source=filename,
        )
        for filename in filenames
    }
