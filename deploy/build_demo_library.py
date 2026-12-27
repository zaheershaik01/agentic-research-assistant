import shutil
import sys
from pathlib import Path

import chromadb
from chromadb.config import Settings

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from app.services.embeddings import OnnxEmbeddings
from app.visitor import PUBLIC_OWNER

SOURCE_DIR = PROJECT_ROOT / "data" / "chroma"
ALLOWLIST = PROJECT_ROOT / "deploy" / "demo_papers.txt"
COLLECTION_NAME = "research_documents"
BATCH = 500


def build(output_dir: Path) -> list[str]:
    allowed = [
        line.strip()
        for line in ALLOWLIST.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    settings = Settings(anonymized_telemetry=False)
    source = chromadb.PersistentClient(path=str(SOURCE_DIR), settings=settings).get_collection(COLLECTION_NAME)
    records = source.get(where={"source": {"$in": allowed}}, include=["documents", "metadatas"])
    metadatas = [{**meta, "owner": PUBLIC_OWNER} for meta in records["metadatas"]]

    if output_dir.exists():
        shutil.rmtree(output_dir)
    target = chromadb.PersistentClient(path=str(output_dir), settings=settings).create_collection(
        COLLECTION_NAME, metadata=source.metadata
    )
    embedder = OnnxEmbeddings()
    for start in range(0, len(records["ids"]), BATCH):
        end = start + BATCH
        target.add(
            ids=records["ids"][start:end],
            embeddings=embedder.embed_documents(records["documents"][start:end]),
            documents=records["documents"][start:end],
            metadatas=metadatas[start:end],
        )

    kept = sorted({meta["source"] for meta in records["metadatas"]})
    missing = sorted(set(allowed) - set(kept))
    if missing:
        raise SystemExit(f"These allowlisted papers are not in the local library: {missing}")
    return kept


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python deploy/build_demo_library.py <output-directory>")
    papers = build(Path(sys.argv[1]).resolve())
    print(f"Demo library built with {len(papers)} papers:")
    for name in papers:
        print(f"  - {name}")
