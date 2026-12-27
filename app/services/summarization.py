"""Text chunking and map-reduce summarization for long PDFs."""

import re

from app.prompts.summarization import (
    FINAL_SUMMARY_REQUEST,
    MAP_SYSTEM_PROMPT,
    REDUCE_SYSTEM_PROMPT,
)
from app.services.llm import LLMError, complete_chat

# About 3,000 tokens at a rough four characters per token; leaves room for prompts.
MAX_CHUNK_CHARS = 12_000
# Repeatedly compress groups so even long PDFs fit into a final synthesis request.
REDUCE_GROUP_SIZE = 6
MAX_SUMMARY_CHUNKS = 30


class SummarizationError(Exception):
    """Raised when the model cannot complete a document summary."""


class DocumentTooLongError(SummarizationError):
    """Raised when a document would require too many model requests."""


def split_into_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split at paragraph/sentence boundaries, hard-splitting only long passages."""
    segments = re.split(r"\n\s*\n|(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""

    for segment in segments:
        segment = segment.strip()
        if not segment:
            continue

        # Break a single oversized paragraph into smaller pieces near a word boundary.
        while len(segment) > max_chars:
            split_at = segment.rfind(" ", 0, max_chars)
            if split_at < max_chars // 2:
                split_at = max_chars
            piece, segment = segment[:split_at].strip(), segment[split_at:].strip()
            if current:
                chunks.append(current)
                current = ""
            if piece:
                chunks.append(piece)

        candidate = f"{current}\n{segment}".strip() if current else segment
        if len(candidate) > max_chars:
            chunks.append(current)
            current = segment
        else:
            current = candidate

    if current:
        chunks.append(current)
    return chunks


async def _summarize_notes(notes: list[str]) -> str:
    """Compress up to a small group of notes into a shorter faithful note."""
    joined_notes = "\n\n---\n\n".join(notes)
    try:
        summary, _ = await complete_chat(
            [
                {"role": "system", "content": REDUCE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "Combine these partial summaries into concise notes. "
                        "Keep key facts and limitations; do not write the final report yet.\n\n"
                        f"{joined_notes}"
                    ),
                },
            ]
        )
        return summary
    except LLMError as exc:
        raise SummarizationError(f"The model failed while combining partial summaries: {exc}") from exc


async def summarize_document(text: str) -> tuple[str, int]:
    """Map each text chunk to notes, then reduce notes into one final summary."""
    chunks = split_into_chunks(text)
    if not chunks:
        raise SummarizationError("There is no readable text to summarize.")
    if len(chunks) > MAX_SUMMARY_CHUNKS:
        raise DocumentTooLongError(
            "This PDF contains too much text for one summary request. "
            f"The current limit is {MAX_SUMMARY_CHUNKS} chunks; split the PDF into smaller files."
        )

    # Map pass: summarize each independent text span while preserving its evidence.
    mapped_notes: list[str] = []
    for chunk_number, chunk in enumerate(chunks, start=1):
        try:
            note, _ = await complete_chat(
                [
                    {"role": "system", "content": MAP_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Summarize excerpt {chunk_number} of {len(chunks)}. "
                            "Keep its key claims, methods, findings, numbers, and limitations.\n\n"
                            f"<source_excerpt>\n{chunk}\n</source_excerpt>"
                        ),
                    },
                ]
            )
            mapped_notes.append(note)
        except LLMError as exc:
            raise SummarizationError(
                f"The model failed on excerpt {chunk_number} of {len(chunks)}: {exc}"
            ) from exc

    # Reduce pass: compress in groups until the notes fit a final synthesis request.
    reduced_notes = mapped_notes
    while len(reduced_notes) > REDUCE_GROUP_SIZE:
        groups = [
            reduced_notes[index : index + REDUCE_GROUP_SIZE]
            for index in range(0, len(reduced_notes), REDUCE_GROUP_SIZE)
        ]
        reduced_notes = [await _summarize_notes(group) for group in groups]

    final_notes = "\n\n---\n\n".join(reduced_notes)
    try:
        final_summary, _ = await complete_chat(
            [
                {"role": "system", "content": REDUCE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": FINAL_SUMMARY_REQUEST.format(notes=final_notes),
                },
            ]
        )
    except LLMError as exc:
        raise SummarizationError(f"The model failed while creating the final summary: {exc}") from exc
    return final_summary, len(chunks)
