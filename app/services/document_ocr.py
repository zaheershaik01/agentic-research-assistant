import asyncio

from app import settings
from app.services.local_ocr import recognize_scan_pages
from app.services.pdf_rendering import extract_pdf_text_and_scan_images


async def extract_pdf_pages(pdf_bytes: bytes) -> list[str]:
    page_texts, scan_images = await asyncio.to_thread(
        extract_pdf_text_and_scan_images, pdf_bytes
    )
    if not page_texts:
        raise ValueError("No pages could be read from this PDF.")
    if not scan_images:
        return page_texts
    if not settings.ENABLE_OCR:
        if not any(text.strip() for text in page_texts):
            raise ValueError(
                "This PDF appears to be scanned (images only). Please upload a PDF with selectable text."
            )
        return page_texts

    transcriptions = await asyncio.to_thread(
        recognize_scan_pages, scan_images
    )
    for page_number, text in transcriptions.items():
        page_texts[page_number - 1] = text.strip()
    return page_texts


async def extract_pdf_text(pdf_bytes: bytes) -> tuple[str, int]:
    page_texts = await extract_pdf_pages(pdf_bytes)
    combined = "\n\n".join(
        f"## Page {page_number}\n{text}"
        for page_number, text in enumerate(page_texts, start=1)
        if text
    )
    if not combined.strip():
        raise ValueError("PDF extraction returned no readable text.")
    return combined, len(page_texts)
