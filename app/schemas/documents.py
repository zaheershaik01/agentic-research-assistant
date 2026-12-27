"""JSON response model for PDF summarization."""

from pydantic import BaseModel


class DocumentSummaryResponse(BaseModel):
    filename: str
    page_count: int
    extracted_characters: int
    chunk_count: int
    summary: str
    text_preview: str
