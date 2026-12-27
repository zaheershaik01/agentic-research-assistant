import logging
import threading
from functools import lru_cache
from io import BytesIO

from PIL import Image

logger = logging.getLogger(__name__)
_ENGINE_LOCK = threading.Lock()


class OCRProcessingError(Exception):
    pass


@lru_cache(maxsize=1)
def _get_engine():
    try:
        from rapidocr import RapidOCR
    except ImportError as exc:
        raise OCRProcessingError(
            "Scanned-page text recognition is unavailable."
        ) from exc
    return RapidOCR()


def recognize_scan_pages(scan_images: dict[int, bytes]) -> dict[int, str]:
    import numpy as np

    recognized_pages: dict[int, str] = {}
    with _ENGINE_LOCK:
        try:
            engine = _get_engine()
        except OCRProcessingError:
            raise
        except Exception as exc:
            logger.exception("RapidOCR could not load its local models/runtime")
            raise OCRProcessingError(
                "Scanned-page text recognition is unavailable."
            ) from exc
        for page_number, image_bytes in scan_images.items():
            try:
                with Image.open(BytesIO(image_bytes)) as image:
                    image_bgr = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
                result = engine(image_bgr)
                lines = getattr(result, "txts", None) if result is not None else None
                recognized_pages[page_number] = "\n".join(
                    line.strip() for line in (lines or ()) if line and line.strip()
                )
            except Exception as exc:
                logger.exception("RapidOCR failed on PDF page %s", page_number)
                raise OCRProcessingError(
                    f"Text on page {page_number} couldn't be recognized."
                ) from exc
    return recognized_pages
