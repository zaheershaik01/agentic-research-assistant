"""Validated request and response shapes used by the Q&A endpoint."""

from pydantic import BaseModel, Field


class QuestionRequest(BaseModel):
    # Bound input lengths so accidental or oversized requests are rejected early.
    question: str = Field(min_length=1, max_length=8000, description="Question for the language model")
    system_prompt: str | None = Field(
        default=None,
        max_length=4000,
        description="Optional system instruction; a safe default is used when omitted",
    )


class QuestionResponse(BaseModel):
    # Keep the response small and predictable for both API and UI clients.
    answer: str
    model: str
