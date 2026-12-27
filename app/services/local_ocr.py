"""Local RapidOCR adapter; it never sends PDF pages to a remote OCR service."""

import logging
import threading
from functools import lru_cache
from io import BytesIO

from PIL import Image

logger = logging.getLogger(__name__)
_ENGINE_LOCK = threading.Lock()


class OCRProcessingError(Exception):
    """Raised when the local OCR engine is unavailable or fails on a page."""


@lru_cache(maxsize=1)
def _get_engine():
    """Load RapidOCR once per backend process; model files ship with the package."""
    try:
        from rapidocr import RapidOCR
    except ImportError as exc:
        raise OCRProcessingError(
            "Local OCR dependencies are missing. Run `python -m pip install -r requirements.txt`."
        ) from exc
    return RapidOCR()


def recognize_scan_pages(scan_images: dict[int, bytes]) -> dict[int, str]:
    """Recognize image-only pages locally and return text keyed by page number."""
    import numpy as np

    recognized_pages: dict[int, str] = {}
    # One engine instance is shared by API requests; serialize calls to protect its state.
    with _ENGINE_LOCK:
        try:
            engine = _get_engine()
        except OCRProcessingError:
            raise
        except Exception as exc:
            logger.exception("RapidOCR could not load its local models/runtime")
            raise OCRProcessingError(
                "Could not load local OCR models. Reinstall rapidocr and onnxruntime, then restart FastAPI."
            ) from exc
        for page_number, image_bytes in scan_images.items():
            try:
                with Image.open(BytesIO(image_bytes)) as image:
                    # RapidOCR's image-array input follows OpenCV's BGR channel order.
                    image_bgr = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
                result = engine(image_bgr)
                lines = getattr(result, "txts", None) if result is not None else None
                recognized_pages[page_number] = "\n".join(
                    line.strip() for line in (lines or ()) if line and line.strip()
                )
            except Exception as exc:
                logger.exception("RapidOCR failed on PDF page %s", page_number)
                raise OCRProcessingError(
                    f"Local OCR could not read PDF page {page_number}. Check the backend terminal."
                ) from exc
    return recognized_pages
