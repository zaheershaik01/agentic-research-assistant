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
RRF_CONSTANT = 60
BM25_K1 = 1.5
BM25_B = 0.75


class RerankerUnavailableError(RuntimeError):
    pass


@dataclass
class RetrievalMatch:
    document: Document
    distance: float | None = None
    bm25_score: float | None = None
    vector_rank: int | None = None
    bm25_rank: int | None = None
    fusion_score: float | None = None
    rerank_score: float | None = None


@dataclass
class _BM25Index:
    documents: list[Document]
    term_frequencies: list[Counter[str]]
    document_lengths: list[int]
    average_length: float
    inverse_document_frequency: dict[str, float]
    postings: dict[str, list[int]]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[\w]+", text.casefold(), flags=re.UNICODE)


def _chunk_key(document: Document) -> tuple[str, int, int, str]:
    return (
        str(document.metadata.get("source", "")),
        int(document.metadata.get("page", 1)),
        int(document.metadata.get("start_index", 0)),
        document.page_content,
    )


@lru_cache(maxsize=1)
def _get_bm25_index() -> _BM25Index:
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

        for term in frequencies:
            document_frequency[term] += 1
            postings.setdefault(term, []).append(document_id)

    corpus_size = len(documents)
    average_length = sum(document_lengths) / corpus_size if corpus_size else 1.0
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
    _get_bm25_index.cache_clear()


def _get_cross_encoder():
    try:
        return get_cross_encoder()
    except Exception as exc:
        raise RerankerUnavailableError(
            "The reranker model couldn't be loaded."
        ) from exc


def _metadata_filter(source: str | None, owners: list[str] | None) -> dict | None:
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

    scores.sort(key=lambda item: (-item[1], item[0]))
    return [(index.documents[doc_id], score) for doc_id, score in scores[:limit]]


def _rerank(question: str, candidates: list[RetrievalMatch]) -> None:
    if not candidates:
        return
    _get_cross_encoder()
    try:
        scores = rerank_scores(question, [match.document.page_content for match in candidates])
        for match, score in zip(candidates, scores):
            match.rerank_score = score
    except Exception as exc:
        raise RerankerUnavailableError("The reranker couldn't score the retrieved passages.") from exc


def hybrid_search(
    question: str,
    top_k: int,
    candidate_k: int = 12,
    retrieval_mode: RetrievalMode = "hybrid",
    rerank: bool = True,
    source: str | None = None,
) -> list[RetrievalMatch]:
    candidate_limit = max(top_k, candidate_k)
    owners = visible_owners()
    metadata_filter = _metadata_filter(source, owners)
    matches_by_key: dict[tuple[str, int, int, str], RetrievalMatch] = {}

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
