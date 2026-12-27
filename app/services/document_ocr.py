"""Page-aware text extraction with local OCR fallback for scanned pages."""

import asyncio

from app import settings
from app.services.local_ocr import recognize_scan_pages
from app.services.pdf_rendering import extract_pdf_text_and_scan_images


async def extract_pdf_pages(pdf_bytes: bytes) -> list[str]:
    """Return text page by page; use local OCR only where no useful text layer exists."""
    page_texts, scan_images = await asyncio.to_thread(
        extract_pdf_text_and_scan_images, pdf_bytes
    )
    if not page_texts:
        raise ValueError("No pages could be read from this PDF.")
    if not scan_images:
        return page_texts
    if not settings.ENABLE_OCR:
        # Without OCR, image-only pages stay empty; a fully scanned PDF has nothing to read.
        if not any(text.strip() for text in page_texts):
            raise ValueError(
                "This PDF appears to be scanned (images only). Please upload a PDF with selectable text."
            )
        return page_texts

    # Local CPU inference avoids per-page API calls and NAUIP OCR timeouts.
    transcriptions = await asyncio.to_thread(
        recognize_scan_pages, scan_images
    )
    for page_number, text in transcriptions.items():
        page_texts[page_number - 1] = text.strip()
    return page_texts


async def extract_pdf_text(pdf_bytes: bytes) -> tuple[str, int]:
    """Join page text for Stage 2 summaries while retaining page headings."""
    page_texts = await extract_pdf_pages(pdf_bytes)
    combined = "\n\n".join(
        f"## Page {page_number}\n{text}"
        for page_number, text in enumerate(page_texts, start=1)
        if text
    )
    if not combined.strip():
        raise ValueError("PDF extraction returned no readable text.")
    return combined, len(page_texts)
