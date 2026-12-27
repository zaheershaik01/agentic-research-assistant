import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from app import settings
from app.rate_limit import rate_limit_middleware
from app.security import security_middleware
from app.visitor import visitor_middleware
from app.routes.documents import router as documents_router
from app.routes.agent import router as agent_router
from app.routes.qa import router as qa_router
from app.routes.rag import router as rag_router
from app.routes.research import router as research_router

logger = logging.getLogger("uvicorn.error")


def _warm_up_models() -> None:
    logger.info("Model warm-up started")
    try:
        from app.services.embeddings import rerank_scores
        from app.services.rag_store import get_embeddings, get_vector_store
        from app.services.retrieval import _get_bm25_index

        get_embeddings().embed_query("warm up")
        get_vector_store()
        _get_bm25_index()
        rerank_scores("warm up", ["warm up"])
        logger.info("Model warm-up finished")
    except Exception:
        logger.exception("Model warm-up failed")


@asynccontextmanager
async def lifespan(_: FastAPI):
    if settings.WARM_UP_MODELS:
        threading.Thread(target=_warm_up_models, daemon=True).start()
    yield


docs_enabled = not settings.PUBLIC_DEMO
app = FastAPI(
    title="Agentic Research Assistant",
    description=(
        "Question answering, PDF summaries, hybrid retrieval with cited answers, "
        "multi-paper comparison, and a research agent."
    ),
    version="0.1.0",
    docs_url="/docs" if docs_enabled else None,
    redoc_url="/redoc" if docs_enabled else None,
    openapi_url="/openapi.json" if docs_enabled else None,
    lifespan=lifespan,
)
app.middleware("http")(rate_limit_middleware)
app.middleware("http")(visitor_middleware)
app.middleware("http")(security_middleware)

app.include_router(qa_router, prefix="/api/v1")
app.include_router(documents_router, prefix="/api/v1")
app.include_router(rag_router, prefix="/api/v1")
app.include_router(research_router, prefix="/api/v1")
app.include_router(agent_router, prefix="/api/v1")


@app.get("/health", tags=["operations"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/v1/config", tags=["operations"])
def client_config() -> dict[str, bool | int]:
    return {
        "read_only_library": settings.READ_ONLY_LIBRARY,
        "private_uploads": settings.PUBLIC_DEMO,
        "upload_ttl_hours": settings.UPLOAD_TTL_HOURS,
        "max_upload_mb": settings.UPLOAD_MAX_MB,
        "max_upload_files": settings.UPLOAD_MAX_FILES,
    }


FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"

if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
elif docs_enabled:
    @app.get("/", include_in_schema=False)
    def home() -> RedirectResponse:
        return RedirectResponse(url="/docs", status_code=302)
