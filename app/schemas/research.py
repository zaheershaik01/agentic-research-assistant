"""Request and response models for multi-paper research analysis."""

from pydantic import BaseModel, Field
from typing import Literal

from app.schemas.rag import Citation


class ResearchPaper(BaseModel):
    filename: str
    pages: int
    chunks: int
    mine: bool = False  # uploaded by the current visitor (public demo)


class ResearchLibraryResponse(BaseModel):
    papers: list[ResearchPaper]
    total_papers: int


class ResearchComparisonRequest(BaseModel):
    papers: list[str] = Field(min_length=2, max_length=10)
    question: str = Field(
        default=(
            "Compare the papers' methodologies, algorithms, experimental setups, and results. "
            "Identify stated limitations and evidence-based research gaps."
        ),
        min_length=1,
        max_length=3000,
    )
    top_k_per_paper: int = Field(default=3, ge=1, le=5)
    candidate_k: int = Field(default=10, ge=1, le=30)
    retrieval_mode: Literal["hybrid", "vector", "bm25"] = "hybrid"
    rerank: bool = True


class ResearchComparisonResponse(BaseModel):
    analysis: str
    papers: list[str]
    citations: list[Citation]
    model: str
    retrieval_mode: Literal["hybrid", "vector", "bm25"]
    reranked: bool
