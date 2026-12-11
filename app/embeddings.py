"""Reusable corpus, embedding, chunking, and Chroma helpers for Part D retrieval."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HELP_CENTER_PATH = PROJECT_ROOT / "data" / "help_center.json"
PERSIST_DIRECTORY = PROJECT_ROOT / "vector_store" / "partd_policy_index"
COLLECTION_NAME = "zomato_help_center_policy"
EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
EXPECTED_DOCUMENTS = 18
EXPECTED_DIMENSION = 384
NORM_ATOL = 1e-6
SIMILARITY_ATOL = 1e-5


def load_policy_corpus(source_path: str | Path = HELP_CENTER_PATH) -> list[dict[str, str]]:
    """Load and validate policy records, retaining original IDs and text verbatim."""
    path = Path(source_path)
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or len(records) != EXPECTED_DOCUMENTS:
        raise AssertionError(f"Expected exactly {EXPECTED_DOCUMENTS} policy documents")
    corpus: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for record in records:
        if not isinstance(record, dict) or "doc_id" not in record or "text" not in record:
            raise ValueError("Each policy record must contain doc_id and text")
        doc_id = record["doc_id"]
        text = record["text"]
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError("Policy document IDs must be non-empty strings")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Policy text must be non-empty for {doc_id!r}")
        if doc_id in seen_ids:
            raise ValueError(f"Duplicate policy document ID: {doc_id}")
        seen_ids.add(doc_id)
        match = re.match(r"^ZPOL-([A-Za-z]{2})-", doc_id)
        if not match:
            raise ValueError(f"Could not extract two-letter category from {doc_id!r}")
        category = match.group(1).upper()
        corpus.append(
            {
                "doc_id": doc_id,
                "text": text,
                "indexed_text": f"{doc_id}: {text}",
                "category": category,
            }
        )
    return corpus


def verify_recursive_chunks(
    corpus: list[dict[str, str]], chunk_size: int = 300, chunk_overlap: int = 0
) -> dict[str, Any]:
    """Split raw text and indexed strings independently and verify unchanged single chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    raw_max = max(len(record["text"]) for record in corpus)
    indexed_max = max(len(record["indexed_text"]) for record in corpus)
    raw_chunks = [splitter.split_text(record["text"]) for record in corpus]
    indexed_chunks = [splitter.split_text(record["indexed_text"]) for record in corpus]
    if any(chunks != [record["text"]] for chunks, record in zip(raw_chunks, corpus)):
        raise AssertionError("A raw policy did not remain one unchanged chunk")
    if any(chunks != [record["indexed_text"]] for chunks, record in zip(indexed_chunks, corpus)):
        raise AssertionError("An indexed policy did not remain one unchanged chunk")
    return {
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "max_raw_length": raw_max,
        "max_indexed_length": indexed_max,
        "raw_chunk_count": sum(len(chunks) for chunks in raw_chunks),
        "indexed_chunk_count": sum(len(chunks) for chunks in indexed_chunks),
        "raw_chunks": raw_chunks,
        "indexed_chunks": indexed_chunks,
    }


@lru_cache(maxsize=1)
def load_embedding_model() -> SentenceTransformer:
    """Load the cached MiniLM model on CPU once, without network access."""
    return SentenceTransformer(
        EMBEDDING_MODEL_ID,
        device="cpu",
        model_kwargs={"local_files_only": True},
        tokenizer_kwargs={"local_files_only": True},
    )


def validate_normalized_vectors(vectors: np.ndarray, expected_shape: tuple[int, ...]) -> float:
    """Assert vector shape, finite entries, and unit L2 norms; return max norm deviation."""
    array = np.asarray(vectors, dtype=np.float32)
    if array.shape != expected_shape:
        raise AssertionError(f"Expected embedding shape {expected_shape}; found {array.shape}")
    if not np.isfinite(array).all():
        raise AssertionError("Embedding vectors contain non-finite values")
    norms = np.linalg.norm(array, axis=-1)
    deviation = float(np.max(np.abs(norms - 1.0)))
    if not np.allclose(norms, 1.0, atol=NORM_ATOL, rtol=0.0):
        raise AssertionError(f"Unit-norm validation failed; max deviation={deviation:.3e}")
    return deviation


def embed_documents(
    corpus: list[dict[str, str]], model: SentenceTransformer | None = None
) -> np.ndarray:
    """Encode all indexed strings together and L2-normalize each document vector."""
    encoder = model or load_embedding_model()
    texts = [record["indexed_text"] for record in corpus]
    vectors = encoder.encode(
        texts,
        batch_size=len(texts),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    array = np.asarray(vectors, dtype=np.float32)
    validate_normalized_vectors(array, (len(corpus), EXPECTED_DIMENSION))
    return array


def embed_query(query: str, model: SentenceTransformer | None = None) -> np.ndarray:
    """Encode and normalize one query using the same cached model."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query text must be non-empty")
    encoder = model or load_embedding_model()
    vector = encoder.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    array = np.asarray(vector, dtype=np.float32)
    validate_normalized_vectors(array, (1, EXPECTED_DIMENSION))
    return array[0]


def collection_cosine_space(collection: Any) -> str | None:
    """Read the persisted Chroma HNSW distance configuration across dict/model forms."""
    configuration = collection.configuration
    if hasattr(configuration, "model_dump"):
        configuration = configuration.model_dump()
    elif hasattr(configuration, "dict"):
        configuration = configuration.dict()
    if isinstance(configuration, dict):
        hnsw = configuration.get("hnsw", {})
        if hasattr(hnsw, "model_dump"):
            hnsw = hnsw.model_dump()
        elif hasattr(hnsw, "dict"):
            hnsw = hnsw.dict()
        if isinstance(hnsw, dict):
            return hnsw.get("space")
        return getattr(hnsw, "space", None)
    hnsw = getattr(configuration, "hnsw", None)
    return getattr(hnsw, "space", None)


def rebuild_policy_collection(
    corpus: list[dict[str, str]],
    embeddings: np.ndarray,
    persist_directory: str | Path = PERSIST_DIRECTORY,
) -> Any:
    """Replace only this project's named collection and store supplied embeddings."""
    vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.shape != (len(corpus), EXPECTED_DIMENSION):
        raise AssertionError("Embedding matrix has an unexpected shape")
    path = Path(persist_directory)
    path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(path))
    existing = client.list_collections()
    existing_names = {item if isinstance(item, str) else item.name for item in existing}
    if COLLECTION_NAME in existing_names:
        client.delete_collection(name=COLLECTION_NAME)
    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
    )
    collection.add(
        ids=[record["doc_id"] for record in corpus],
        documents=[record["indexed_text"] for record in corpus],
        metadatas=[{"category": record["category"]} for record in corpus],
        embeddings=vectors.tolist(),
    )
    return collection


def reopen_and_validate_collection(
    corpus: list[dict[str, str]],
    expected_embeddings: np.ndarray,
    persist_directory: str | Path = PERSIST_DIRECTORY,
) -> tuple[Any, dict[str, np.ndarray]]:
    """Reopen persisted data and verify count, records, vectors, and cosine configuration."""
    client = chromadb.PersistentClient(path=str(Path(persist_directory)))
    collection = client.get_collection(name=COLLECTION_NAME, embedding_function=None)
    if collection.count() != len(corpus):
        raise AssertionError(f"Persisted collection count is {collection.count()}, expected {len(corpus)}")
    if collection_cosine_space(collection) != "cosine":
        raise AssertionError("Persisted Chroma collection is not configured for cosine distance")
    stored = collection.get(include=["documents", "metadatas", "embeddings"])
    expected = {record["doc_id"]: record for record in corpus}
    if set(stored["ids"]) != set(expected):
        raise AssertionError("Persisted document IDs do not match the source corpus")
    expected_matrix = np.asarray(expected_embeddings, dtype=np.float32)
    vectors_by_id: dict[str, np.ndarray] = {}
    for index, doc_id in enumerate(stored["ids"]):
        record = expected[doc_id]
        if stored["documents"][index] != record["indexed_text"]:
            raise AssertionError(f"Stored document text changed for {doc_id}")
        if stored["metadatas"][index] != {"category": record["category"]}:
            raise AssertionError(f"Stored category metadata changed for {doc_id}")
        vector = np.asarray(stored["embeddings"][index], dtype=np.float32)
        source_index = next(i for i, item in enumerate(corpus) if item["doc_id"] == doc_id)
        if not np.allclose(vector, expected_matrix[source_index], atol=1e-6, rtol=0.0):
            raise AssertionError(f"Stored embedding changed for {doc_id}")
        vectors_by_id[doc_id] = vector
    validate_normalized_vectors(np.stack(list(vectors_by_id.values())), (len(corpus), EXPECTED_DIMENSION))
    return collection, vectors_by_id



def open_verified_policy_collection(
    corpus: list[dict[str, str]],
    persist_directory: str | Path = PERSIST_DIRECTORY,
) -> tuple[Any, dict[str, np.ndarray]]:
    """Open existing persisted data without recomputing document embeddings."""
    client = chromadb.PersistentClient(path=str(Path(persist_directory)))
    collection = client.get_collection(name=COLLECTION_NAME, embedding_function=None)
    if collection.count() != len(corpus):
        raise AssertionError(
            f"Persisted collection count is {collection.count()}, expected {len(corpus)}"
        )
    if collection_cosine_space(collection) != "cosine":
        raise AssertionError("Persisted Chroma collection is not configured for cosine distance")
    stored = collection.get(include=["documents", "metadatas", "embeddings"])
    expected = {record["doc_id"]: record for record in corpus}
    if len(stored["ids"]) != len(corpus) or set(stored["ids"]) != set(expected):
        raise AssertionError("Persisted document IDs do not match the source corpus")
    if len(set(stored["ids"])) != len(stored["ids"]):
        raise AssertionError("Persisted collection contains duplicate IDs")

    vectors_by_id: dict[str, np.ndarray] = {}
    for index, doc_id in enumerate(stored["ids"]):
        record = expected[doc_id]
        if stored["documents"][index] != record["indexed_text"]:
            raise AssertionError(f"Stored indexed string changed for {doc_id}")
        if stored["metadatas"][index] != {"category": record["category"]}:
            raise AssertionError(f"Stored category metadata changed for {doc_id}")
        vector = np.asarray(stored["embeddings"][index], dtype=np.float32)
        if vector.shape != (EXPECTED_DIMENSION,) or not np.isfinite(vector).all():
            raise AssertionError(f"Stored embedding is invalid for {doc_id}")
        vectors_by_id[doc_id] = vector
    ordered = np.stack([vectors_by_id[item["doc_id"]] for item in corpus])
    validate_normalized_vectors(ordered, (len(corpus), EXPECTED_DIMENSION))
    return collection, vectors_by_id
