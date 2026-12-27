"""LangChain chunking, local embeddings, and persistent Chroma storage."""

import hashlib
import os
import time
from functools import lru_cache
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.services.embeddings import OnnxEmbeddings
from app.visitor import PUBLIC_OWNER, visible_owners

# Keep the local vector database inside the project unless the user overrides it.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"
COLLECTION_NAME = "research_documents"


@lru_cache(maxsize=1)
def get_embeddings() -> OnnxEmbeddings:
    """Return the shared local embedding model (loaded lazily on first use)."""
    return OnnxEmbeddings()


@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    """Open the persistent local Chroma collection used by ingestion and search."""
    configured_dir = _chroma_directory()
    configured_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(configured_dir),
    )


def _chroma_directory() -> Path:
    """Resolve the configured local database directory once consistently."""
    configured_dir = Path(os.getenv("CHROMA_DB_DIR", str(DEFAULT_CHROMA_DIR)))
    if not configured_dir.is_absolute():
        configured_dir = PROJECT_ROOT / configured_dir
    return configured_dir


@lru_cache(maxsize=1)
def get_metadata_store() -> Chroma:
    """Open Chroma without loading embeddings for filename/page metadata reads."""
    configured_dir = _chroma_directory()
    configured_dir.mkdir(parents=True, exist_ok=True)
    # Listing the paper library needs stored metadata only; it should not initialize
    # the local embedding model or delay unrelated UI tabs.
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=None,
        persist_directory=str(configured_dir),
    )


def owner_of(metadata: dict) -> str:
    """Documents indexed before ownership existed belong to the shared library."""
    return str(metadata.get("owner") or PUBLIC_OWNER)


def make_chunks(filename: str, page_texts: list[str]) -> list[Document]:
    """Split each PDF page independently so every chunk keeps its page citation."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        add_start_index=True,
    )
    page_documents = [
        Document(page_content=text, metadata={"source": filename, "page": page_number})
        for page_number, text in enumerate(page_texts, start=1)
        if text.strip()
    ]
    return splitter.split_documents(page_documents)


def replace_source_chunks(filename: str, chunks: list[Document], owner: str = PUBLIC_OWNER) -> None:
    """Replace an owner's earlier upload with that filename instead of duplicating it."""
    store = get_vector_store()
    uploaded_at = int(time.time())
    for doc in chunks:
        doc.metadata["owner"] = owner
        doc.metadata["uploaded_at"] = uploaded_at
    # Deterministic IDs make repeated imports reproducible and allow stale chunks to be removed.
    ids = [
        hashlib.sha256(
            f"{owner}\0{filename}\0{doc.metadata['page']}\0{doc.metadata['start_index']}\0"
            f"{doc.page_content}".encode("utf-8")
        ).hexdigest()
        for doc in chunks
    ]
    # Chroma's metadata filter is fixed by the app; filenames are values, never filter keys.
    if owner == PUBLIC_OWNER:
        store.delete(where={"source": filename})
    else:
        store.delete(where={"$and": [{"source": filename}, {"owner": owner}]})
    if chunks:
        store.add_documents(documents=chunks, ids=ids)
    _clear_caches()


def delete_expired_uploads(max_age_seconds: int, max_total_chunks: int) -> None:
    """Remove visitor uploads older than the age limit, then the oldest beyond the size cap."""
    store = get_metadata_store()
    stored = store.get(where={"owner": {"$ne": PUBLIC_OWNER}}, include=["metadatas"])
    ids, metadatas = stored.get("ids") or [], stored.get("metadatas") or []
    if not ids:
        return
    cutoff = time.time() - max_age_seconds
    rows = sorted(zip(ids, metadatas), key=lambda row: int(row[1].get("uploaded_at", 0)))
    expired = [doc_id for doc_id, meta in rows if int(meta.get("uploaded_at", 0)) < cutoff]
    remaining = [doc_id for doc_id, meta in rows if int(meta.get("uploaded_at", 0)) >= cutoff]
    overflow = max(0, len(remaining) - max_total_chunks)
    to_delete = expired + remaining[:overflow]
    if to_delete:
        store.delete(ids=to_delete)
        _clear_caches()


def _clear_caches() -> None:
    # BM25 reads a cached copy of Chroma's text, so clear it after any change.
    # Import lazily to keep the storage module independent from the retrieval module at startup.
    from app.services.retrieval import invalidate_retrieval_caches

    invalidate_retrieval_caches()


def list_indexed_sources() -> list[dict[str, object]]:
    """Summarize the filenames, page counts, and chunk counts visible to this request."""
    owners = visible_owners()
    stored = get_metadata_store().get(include=["metadatas"])
    papers: dict[tuple[str, str], dict[str, object]] = {}
    for metadata in stored.get("metadatas") or []:
        if not metadata:
            continue
        filename = str(metadata.get("source", "")).strip()
        owner = owner_of(metadata)
        if not filename or (owners is not None and owner not in owners):
            continue
        paper = papers.setdefault(
            (owner, filename),
            {"filename": filename, "pages": set(), "chunks": 0, "mine": owner != PUBLIC_OWNER},
        )
        paper["pages"].add(int(metadata.get("page", 1)))
        paper["chunks"] += 1

    # Serialize the page sets as counts and keep the library list stable between requests.
    return [
        {
            "filename": item["filename"],
            "pages": len(item["pages"]),
            "chunks": item["chunks"],
            "mine": item["mine"],
        }
        for item in sorted(papers.values(), key=lambda paper: str(paper["filename"]).casefold())
    ]
