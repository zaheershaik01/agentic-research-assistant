import os
import threading
from functools import lru_cache
from pathlib import Path

from langchain_core.embeddings import Embeddings

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType
from fastembed.rerank.cross_encoder import TextCrossEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EMBEDDING_MODEL = "ara/all-MiniLM-L6-v2-int8"
RERANKER_MODEL = "ara/ms-marco-MiniLM-L-6-v2-int8"
EMBEDDING_DIM = 384

_registered = False
_register_lock = threading.Lock()


def _register_models() -> None:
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
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in get_text_embedding().embed(texts, batch_size=4)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(get_text_embedding().query_embed(text))).tolist()


def rerank_scores(query: str, passages: list[str]) -> list[float]:
    return [float(score) for score in get_cross_encoder().rerank(query, passages, batch_size=4)]
