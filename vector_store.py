import hashlib
from datetime import datetime, timezone
from pathlib import Path
import chromadb

from embedding import EMBEDDING_MODEL

THIS_DIR = Path(__file__).resolve().parent
CHROMA_DIR = THIS_DIR / "chroma"      # where Chroma keeps its files
CHROMA_DIR.mkdir(parents=True, exist_ok=True)  # create chroma/ at startup if it doesn't exist
COLLECTION_NAME = "documents"

_collection = None

def get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection

def make_doc_id(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]

def upsert_chunks(
        doc_id:str,
        file_name:str,
        chunks:list[str],
        embeddings: list[list[float]],
        ) -> int:
    if len(chunks) != len(embeddings):
        raise ValueError(f"{len(chunks)} chunks but only {len(embeddings)} embeddings")

    collection = get_collection()

    collection.delete(where={"doc_id":doc_id})

    ingested_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    file_type = Path(file_name).suffix.lower().lstrip(".")
    ids = []
    metadatas = []
    
    for i in range(len(chunks)):
        ids.append(f"{doc_id}-{i}")
        metadatas.append({
            "doc_id": doc_id,
            "file_name": file_name,
            "file_type": file_type,
            "chunk_index": i,
            "chunk_count": len(chunks),
            "embedding_model": EMBEDDING_MODEL,
            "ingested_at": ingested_at,
        })

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=chunks,
        metadatas=metadatas,
    )
    return len(ids)

def search(query_embedding: list[float], top_k: int = 4) -> list[dict]:
    collection = get_collection()
    total = collection.count()
    if total == 0:
        return []

    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total),
        include=["documents", "metadatas", "distances"],
    )

    matches = []
    for text, meta, distance in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        matches.append({
            "text":text,
            "file_name": meta["file_name"],
            "doc_id": meta["doc_id"],
            "chunk_index":meta["chunk_index"],
            "score": round(1 - distance,4)
        })
    return matches