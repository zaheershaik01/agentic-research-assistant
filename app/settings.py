import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)


def _flag(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


PUBLIC_DEMO = _flag("PUBLIC_DEMO")
READ_ONLY_LIBRARY = _flag("READ_ONLY_LIBRARY")
WARM_UP_MODELS = _flag("WARM_UP_MODELS", PUBLIC_DEMO)

ENABLE_OCR = _flag("ENABLE_OCR", not PUBLIC_DEMO)

UPLOAD_MAX_MB = int(os.getenv("UPLOAD_MAX_MB", "10" if PUBLIC_DEMO else "25"))
UPLOAD_MAX_FILES = int(os.getenv("UPLOAD_MAX_FILES", "3" if PUBLIC_DEMO else "10"))
UPLOAD_MAX_PAGES = int(os.getenv("UPLOAD_MAX_PAGES", "60" if PUBLIC_DEMO else "0"))
UPLOAD_MAX_PAPERS_PER_VISITOR = int(os.getenv("UPLOAD_MAX_PAPERS_PER_VISITOR", "5"))
UPLOAD_TTL_HOURS = int(os.getenv("UPLOAD_TTL_HOURS", "24"))
UPLOAD_MAX_TOTAL_CHUNKS = int(os.getenv("UPLOAD_MAX_TOTAL_CHUNKS", "4000"))

RATE_LIMIT_ENABLED = _flag("RATE_LIMIT_ENABLED", PUBLIC_DEMO)
RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "20"))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "600"))
