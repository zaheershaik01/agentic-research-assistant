import re

from app.prompts.summarization import (
    FINAL_SUMMARY_REQUEST,
    MAP_SYSTEM_PROMPT,
    REDUCE_SYSTEM_PROMPT,
)
from app.services.llm import LLMError, complete_chat

MAX_CHUNK_CHARS = 12_000
REDUCE_GROUP_SIZE = 6
MAX_SUMMARY_CHUNKS = 30


class SummarizationError(Exception):
    pass


class DocumentTooLongError(SummarizationError):
    pass


def split_into_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    segments = re.split(r"\n\s*\n|(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""

    for segment in segments:
        segment = segment.strip()
        if not segment:
            continue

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
    chunks = split_into_chunks(text)
    if not chunks:
        raise SummarizationError("There is no readable text to summarize.")
    if len(chunks) > MAX_SUMMARY_CHUNKS:
        raise DocumentTooLongError(
            "This PDF contains too much text for one summary request. "
            f"The current limit is {MAX_SUMMARY_CHUNKS} chunks; split the PDF into smaller files."
        )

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
