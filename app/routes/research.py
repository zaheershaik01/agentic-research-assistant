"""API routes for multi-document comparison, limitations, and research gaps."""

import asyncio
import logging

from fastapi import APIRouter, HTTPException

from app.prompts.research import RESEARCH_COMPARISON_PROMPT
from app.schemas.rag import Citation
from app.schemas.research import (
    ResearchComparisonRequest,
    ResearchComparisonResponse,
    ResearchLibraryResponse,
    ResearchPaper,
)
from app.services.llm import LLMConfigurationError, LLMError, complete_chat
from app.services.rag_store import list_indexed_sources
from app.services.retrieval import RerankerUnavailableError, search_chunks_by_source

router = APIRouter(prefix="/research", tags=["research paper assistant"])
logger = logging.getLogger(__name__)


@router.get("/papers", response_model=ResearchLibraryResponse)
async def get_research_library() -> ResearchLibraryResponse:
    """List indexed papers so the user can select which ones to compare."""
    try:
        stored_papers = await asyncio.to_thread(list_indexed_sources)
    except Exception as exc:
        logger.exception("Could not list papers from Chroma")
        raise HTTPException(status_code=503, detail="Could not read the Chroma research library.") from exc
    papers = [ResearchPaper(**paper) for paper in stored_papers]
    return ResearchLibraryResponse(papers=papers, total_papers=len(papers))


@router.post("/compare", response_model=ResearchComparisonResponse)
async def compare_research_papers(
    request: ResearchComparisonRequest,
) -> ResearchComparisonResponse:
    """Retrieve evidence from every selected paper and synthesize a cited comparison."""
    # Normalize names and reject duplicates before constructing Chroma metadata filters.
    filenames = list(dict.fromkeys(name.strip() for name in request.papers if name.strip()))
    if len(filenames) < 2:
        raise HTTPException(status_code=422, detail="Select at least two different papers.")

    try:
        library = await asyncio.to_thread(list_indexed_sources)
        available = {str(paper["filename"]) for paper in library}
        missing = [name for name in filenames if name not in available]
        if missing:
            raise HTTPException(
                status_code=404,
                detail=f"These papers are not indexed: {', '.join(missing)}. Add them to the knowledge base first.",
            )

        retrieval_query = (
            f"{request.question}\n"
            "methodology algorithm architecture model dataset experiment metric results "
            "limitations assumptions future work research gap"
        )
        evidence_by_paper = await asyncio.to_thread(
            search_chunks_by_source,
            retrieval_query,
            filenames,
            request.top_k_per_paper,
            request.candidate_k,
            request.retrieval_mode,
            request.rerank,
        )
    except RerankerUnavailableError as exc:
        logger.exception("Cross-encoder reranking failed during paper comparison")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Research comparison retrieval failed")
        raise HTTPException(
            status_code=503,
            detail="Could not retrieve comparison evidence from Chroma. Check backend logs.",
        ) from exc

    empty_sources = [name for name, matches in evidence_by_paper.items() if not matches]
    if empty_sources:
        raise HTTPException(
            status_code=409,
            detail=f"No text chunks were found for: {', '.join(empty_sources)}.",
        )

    context_blocks: list[str] = []
    citations: list[Citation] = []
    for filename in filenames:
        context_blocks.append(f"## Paper: {filename}")
        for match in evidence_by_paper[filename]:
            document = match.document
            page = int(document.metadata.get("page", 1))
            excerpt = document.page_content.strip()
            context_blocks.append(f"[Source: {filename}, p. {page}]\n{excerpt}")
            citations.append(
                Citation(
                    filename=filename,
                    page=page,
                    excerpt=excerpt[:700],
                    distance=match.distance,
                    bm25_score=match.bm25_score,
                    vector_rank=match.vector_rank,
                    bm25_rank=match.bm25_rank,
                    fusion_score=match.fusion_score,
                    rerank_score=match.rerank_score,
                )
            )

    try:
        analysis, model = await complete_chat(
            [
                {"role": "system", "content": RESEARCH_COMPARISON_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Analysis request:\n{request.question}\n\n"
                        "Retrieved evidence, grouped by paper:\n\n"
                        + "\n\n---\n\n".join(context_blocks)
                    ),
                },
            ]
        )
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=f"Comparison model error: {exc}") from exc

    return ResearchComparisonResponse(
        analysis=analysis,
        papers=filenames,
        citations=citations,
        model=model,
        retrieval_mode=request.retrieval_mode,
        reranked=request.rerank,
    )
