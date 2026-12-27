"""Lightweight local ONNX models (no PyTorch): sentence embeddings and a reranker.

Both are 8-bit quantized MiniLM models run with ONNX Runtime through fastembed. Together
they need well under 100 MB of RAM, so the whole backend fits small free hosting plans.
"""

import os
import threading
from functools import lru_cache
from pathlib import Path

from langchain_core.embeddings import Embeddings

# These public models need no login; never send a stale personal Hugging Face token.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

from fastembed import TextEmbedding  # noqa: E402
from fastembed.common.model_description import ModelSource, PoolingType  # noqa: E402
from fastembed.rerank.cross_encoder import TextCrossEncoder  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EMBEDDING_MODEL = "ara/all-MiniLM-L6-v2-int8"
RERANKER_MODEL = "ara/ms-marco-MiniLM-L-6-v2-int8"
EMBEDDING_DIM = 384

_registered = False
_register_lock = threading.Lock()


def _register_models() -> None:
    """Register the quantized ONNX exports of the two MiniLM models with fastembed once."""
    global _registered
    with _register_lock:
        if _registered:
            return
        TextEmbedding.add_custom_model(
            model=EMBEDDING_MODEL,
            pooling=PoolingType.MEAN,
            normalization=True,
            sources=ModelSource(hf="Xenova/all-MiniLM-L6-v2"),
            dim=EMBEDDING_DIM,
            model_file="onnx/model_quantized.onnx",
        )
        TextCrossEncoder.add_custom_model(
            model=RERANKER_MODEL,
            sources=ModelSource(hf="Xenova/ms-marco-MiniLM-L-6-v2"),
            model_file="onnx/model_quantized.onnx",
        )
        _registered = True


def _model_options() -> dict:
    return {
        "cache_dir": os.getenv("MODEL_CACHE_DIR", str(PROJECT_ROOT / ".cache" / "models")),
        "threads": int(os.getenv("MODEL_THREADS", "1")),
        # ONNX Runtime's memory pool otherwise keeps growing after large uploads.
        "enable_cpu_mem_arena": False,
    }


@lru_cache(maxsize=1)
def get_text_embedding() -> TextEmbedding:
    _register_models()
    return TextEmbedding(EMBEDDING_MODEL, **_model_options())


@lru_cache(maxsize=1)
def get_cross_encoder() -> TextCrossEncoder:
    _register_models()
    return TextCrossEncoder(RERANKER_MODEL, **_model_options())


class OnnxEmbeddings(Embeddings):
    """LangChain embedding interface backed by the local quantized ONNX model."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # Small batches keep peak memory low while embedding a whole uploaded paper.
        return [vector.tolist() for vector in get_text_embedding().embed(texts, batch_size=4)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(get_text_embedding().query_embed(text))).tolist()


def rerank_scores(query: str, passages: list[str]) -> list[float]:
    """Score each passage's relevance to the query with the local cross-encoder."""
    return [float(score) for score in get_cross_encoder().rerank(query, passages, batch_size=4)]
