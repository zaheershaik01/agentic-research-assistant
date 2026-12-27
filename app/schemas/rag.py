"""Request and response shapes for the retrieval-augmented QA endpoints."""

from pydantic import BaseModel, Field
from typing import Literal


class IngestedFile(BaseModel):
    filename: str
    pages: int
    chunks: int


class IngestResponse(BaseModel):
    files: list[IngestedFile]
    total_chunks: int


class RAGQuestion(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=12)
    candidate_k: int = Field(default=12, ge=1, le=40)
    retrieval_mode: Literal["hybrid", "vector", "bm25"] = "hybrid"
    rerank: bool = True


class Citation(BaseModel):
    filename: str
    page: int
    excerpt: str
    distance: float | None = Field(
        default=None,
        description="Raw Chroma distance when vector search was used; lower is closer.",
    )
    bm25_score: float | None = Field(default=None, description="Raw lexical BM25 score.")
    vector_rank: int | None = Field(default=None, description="Position in vector search results.")
    bm25_rank: int | None = Field(default=None, description="Position in BM25 search results.")
    fusion_score: float | None = Field(default=None, description="Reciprocal Rank Fusion score.")
    rerank_score: float | None = Field(default=None, description="Cross-encoder relevance score.")


class RAGAnswer(BaseModel):
    answer: str
    citations: list[Citation]
    model: str
    retrieval_mode: Literal["hybrid", "vector", "bm25"]
    reranked: bool


class RAGSearchResponse(BaseModel):
    """Retrieved evidence for inspection without making an LLM request."""

    question: str
    results: list[Citation]
    retrieval_mode: Literal["hybrid", "vector", "bm25"]
    reranked: bool
