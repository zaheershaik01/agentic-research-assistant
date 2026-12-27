"""HTTP endpoint for uploading, OCR processing, and summarizing a PDF."""

from fastapi import APIRouter, File, HTTPException, UploadFile

from app import settings
from app.schemas.documents import DocumentSummaryResponse
from app.services.document_ocr import extract_pdf_text
from app.services.local_ocr import OCRProcessingError
from app.services.llm import LLMConfigurationError
from app.services.pdf_rendering import PDFRenderingError
from app.services.summarization import DocumentTooLongError, SummarizationError, summarize_document

router = APIRouter(prefix="/documents", tags=["documents"])
MAX_PDF_BYTES = settings.UPLOAD_MAX_MB * 1024 * 1024


@router.post("/summarize", response_model=DocumentSummaryResponse)
async def summarize_pdf(
    file: UploadFile = File(...),
) -> DocumentSummaryResponse:
    """Extract PDF text, summarize it in chunks, and return summary metadata."""
    filename = file.filename or "uploaded.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Upload a PDF file with a .pdf extension.")

    # Read one byte past the limit so oversized requests are rejected safely.
    pdf_bytes = await file.read(MAX_PDF_BYTES + 1)
    await file.close()
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail=f"PDFs must be {settings.UPLOAD_MAX_MB} MB or smaller.")
    if b"%PDF-" not in pdf_bytes[:1024]:
        raise HTTPException(status_code=415, detail="The uploaded file does not look like a PDF.")

    try:
        # Extract selectable text locally and use RapidOCR locally on scans only.
        extracted_text, page_count = await extract_pdf_text(pdf_bytes)
    except PDFRenderingError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OCRProcessingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        summary, chunk_count = await summarize_document(extracted_text)
    except DocumentTooLongError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except SummarizationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return DocumentSummaryResponse(
        filename=filename,
        page_count=page_count,
        extracted_characters=len(extracted_text),
        chunk_count=chunk_count,
        summary=summary,
        text_preview=extracted_text[:1500],
    )
