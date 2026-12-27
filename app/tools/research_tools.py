"""Read-only local-paper and web-search functions used by the LangGraph agent."""

from __future__ import annotations

import logging
from typing import Any
from urllib.parse import urlparse

from app.services.retrieval import hybrid_search

logger = logging.getLogger(__name__)


def search_local_papers(
    query: str,
    *,
    top_k: int,
    retrieval_mode: str,
    rerank: bool,
) -> list[dict[str, Any]]:
    """Search Chroma/BM25 using the existing Stage 5 retrieval pipeline."""
    # A bounded candidate pool prevents the local cross-encoder from scoring too much text.
    matches = hybrid_search(
        question=query,
        top_k=top_k,
        candidate_k=min(40, max(top_k * 3, top_k)),
        retrieval_mode=retrieval_mode,  # type: ignore[arg-type]
        rerank=rerank,
    )
    return [
        {
            "filename": str(match.document.metadata.get("source", "unknown.pdf")),
            "page": int(match.document.metadata.get("page", 1)),
            "excerpt": match.document.page_content.strip()[:1200],
        }
        for match in matches
    ]


def search_web(query: str, *, max_results: int) -> list[dict[str, str]]:
    """Search the public web with DDGS and discard non-HTTP(S) result URLs."""
    try:
        from ddgs import DDGS

        # DDGS is independent of NAUIP and uses the backend machine's network access.
        results = DDGS(timeout=15).text(query, max_results=max_results)
    except Exception as exc:
        # Keep network/provider details in the backend logs, not in a tool prompt.
        logger.exception("Web search failed")
        raise RuntimeError("Web search is unavailable; check backend network access and DDGS configuration.") from exc

    safe_results: list[dict[str, str]] = []
    for result in results or []:
        url = str(result.get("href") or result.get("url") or "").strip()
        if urlparse(url).scheme not in {"http", "https"}:
            continue
        safe_results.append(
            {
                "title": str(result.get("title") or "Untitled result")[:300],
                "url": url[:2000],
                "snippet": str(result.get("body") or result.get("snippet") or "")[:1000],
            }
        )
    return safe_results
