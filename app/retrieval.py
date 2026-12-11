"""Reusable retrieval strategies for Part D Steps 3, 4, and 6."""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Sequence

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from app.embeddings import (
    EXPECTED_DIMENSION,
    embed_query,
    load_embedding_model,
    validate_normalized_vectors,
)

CROSS_ENCODER_MODEL_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60
MAX_CANDIDATES = 10
CROSS_ENCODER_BATCH_SIZE = 16


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def assert_tokenizer_contract() -> None:
    if tokenize("ZPOL-GC-04") != ["zpol", "gc", "04"]:
        raise AssertionError("BM25 tokenizer contract failed")


def build_bm25_index(corpus: Sequence[dict[str, str]]) -> BM25Okapi:
    if not corpus:
        raise ValueError("Cannot build BM25 over an empty corpus")
    return BM25Okapi([tokenize(row["indexed_text"]) for row in corpus])


def encode_question_batch(questions: Sequence[str], model: Any | None = None) -> np.ndarray:
    if not questions:
        raise ValueError("Question batch must not be empty")
    encoder = model or load_embedding_model()
    values = encoder.encode(
        list(questions),
        batch_size=len(questions),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    result = np.asarray(values, dtype=np.float32)
    validate_normalized_vectors(result, (len(questions), EXPECTED_DIMENSION))
    return result


def dense_retrieve_batch(
    query_embeddings: np.ndarray,
    collection: Any,
    corpus: Sequence[dict[str, str]],
    top_k: int = MAX_CANDIDATES,
) -> list[list[dict[str, Any]]]:
    queries = np.asarray(query_embeddings, dtype=np.float32)
    if queries.ndim != 2 or queries.shape[1] != EXPECTED_DIMENSION:
        raise ValueError(f"Expected query embeddings with dimension {EXPECTED_DIMENSION}")
    validate_normalized_vectors(queries, (len(queries), EXPECTED_DIMENSION))
    if not 1 <= top_k <= MAX_CANDIDATES:
        raise ValueError("top_k must be between 1 and 10")
    expected = {row["doc_id"]: row for row in corpus}
    response = collection.query(
        query_embeddings=queries.tolist(),
        n_results=len(expected),
        include=["documents", "distances"],
    )
    output = []
    for ids, documents, distances in zip(
        response["ids"], response["documents"], response["distances"]
    ):
        candidates = []
        for doc_id, document, raw_distance in zip(ids, documents, distances):
            if doc_id not in expected or document != expected[doc_id]["indexed_text"]:
                raise AssertionError("Dense retrieval returned an unknown or changed policy")
            distance = float(raw_distance)
            similarity = 1.0 - distance
            if not np.isfinite(similarity):
                raise AssertionError("Dense retrieval returned a non-finite score")
            candidates.append({
                "doc_id": doc_id, "document": document,
                "score": similarity, "similarity": similarity,
            })
        candidates.sort(key=lambda row: (-row["similarity"], row["doc_id"]))
        selected = candidates[:top_k]
        for rank, row in enumerate(selected, start=1):
            row["rank"] = rank
        output.append(selected)
    if len(output) != len(queries):
        raise AssertionError("Dense retrieval returned the wrong number of query rows")
    return output


def dense_retrieve(
    question: str,
    collection: Any,
    corpus: Sequence[dict[str, str]],
    model: Any | None = None,
    top_k: int = MAX_CANDIDATES,
) -> list[dict[str, Any]]:
    vector = embed_query(question, model=model)
    return dense_retrieve_batch(vector.reshape(1, -1), collection, corpus, top_k)[0]


def bm25_retrieve(
    question: str,
    index: BM25Okapi,
    corpus: Sequence[dict[str, str]],
    top_k: int = MAX_CANDIDATES,
) -> list[dict[str, Any]]:
    if not 1 <= top_k <= MAX_CANDIDATES:
        raise ValueError("top_k must be between 1 and 10")
    scores = np.asarray(index.get_scores(tokenize(question)), dtype=np.float64)
    if scores.shape != (len(corpus),) or not np.isfinite(scores).all():
        raise AssertionError("BM25 returned malformed scores")
    rows = [
        {"doc_id": row["doc_id"], "document": row["indexed_text"], "score": float(scores[i])}
        for i, row in enumerate(corpus) if scores[i] > 0.0
    ]
    rows.sort(key=lambda row: (-row["score"], row["doc_id"]))
    rows = rows[:top_k]
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    if any(row["score"] <= 0.0 for row in rows):
        raise AssertionError("BM25 returned a non-positive score")
    return rows


def reciprocal_rank_fusion(
    dense_results: Sequence[dict[str, Any]],
    bm25_results: Sequence[dict[str, Any]],
    k: int = RRF_K,
    top_k: int = MAX_CANDIDATES,
) -> list[dict[str, Any]]:
    if k != RRF_K:
        raise ValueError(f"RRF k must equal {RRF_K}")
    if not 1 <= top_k <= MAX_CANDIDATES:
        raise ValueError("top_k must be between 1 and 10")
    scores: dict[str, float] = {}
    documents: dict[str, str] = {}
    for ranking in (dense_results, bm25_results):
        ids = [row["doc_id"] for row in ranking]
        if len(ids) != len(set(ids)):
            raise AssertionError("RRF input contains duplicate IDs")
        for rank, row in enumerate(ranking, start=1):
            if row.get("rank") != rank:
                raise AssertionError("RRF requires consecutive one-based ranks")
            doc_id = row["doc_id"]
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            documents.setdefault(doc_id, row["document"])
    fused = [
        {"doc_id": doc_id, "document": documents[doc_id], "score": score, "rrf_score": score}
        for doc_id, score in scores.items()
    ]
    fused.sort(key=lambda row: (-row["rrf_score"], row["doc_id"]))
    fused = fused[:top_k]
    for rank, row in enumerate(fused, start=1):
        row["rank"] = rank
    return fused


def verify_rrf_example() -> None:
    dense = [
        {"doc_id": "A", "document": "A", "rank": 1},
        {"doc_id": "B", "document": "B", "rank": 2},
    ]
    bm25 = [
        {"doc_id": "B", "document": "B", "rank": 1},
        {"doc_id": "C", "document": "C", "rank": 2},
    ]
    result = reciprocal_rank_fusion(dense, bm25)
    expected = {"A": 1 / 61, "B": 1 / 62 + 1 / 61, "C": 1 / 62}
    if [row["doc_id"] for row in result] != ["B", "A", "C"]:
        raise AssertionError("RRF deterministic order check failed")
    for row in result:
        if not np.isclose(row["rrf_score"], expected[row["doc_id"]], atol=1e-15, rtol=0.0):
            raise AssertionError("RRF deterministic score check failed")


@lru_cache(maxsize=1)
def load_cross_encoder() -> CrossEncoder:
    return CrossEncoder(
        CROSS_ENCODER_MODEL_ID,
        device="cpu",
        local_files_only=True,
        activation_fn=torch.nn.Identity(),
    )


def rerank_cross_encoder(
    question: str,
    candidates: Sequence[dict[str, Any]],
    cross_encoder: CrossEncoder | None = None,
    batch_size: int = CROSS_ENCODER_BATCH_SIZE,
) -> list[dict[str, Any]]:
    if not candidates:
        return []
    before = [row["doc_id"] for row in candidates]
    if len(before) != len(set(before)):
        raise AssertionError("Hybrid candidates contain duplicate IDs")
    model = cross_encoder or load_cross_encoder()
    pairs = [(question, row["document"]) for row in candidates]
    scores = np.asarray(
        model.predict(pairs, batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True),
        dtype=np.float64,
    ).reshape(-1)
    if scores.shape != (len(candidates),) or not np.isfinite(scores).all():
        raise AssertionError("Cross-encoder returned malformed scores")
    result = [{**row, "cross_encoder_score": float(score)} for row, score in zip(candidates, scores)]
    result.sort(key=lambda row: (-row["cross_encoder_score"], row["doc_id"]))
    for rank, row in enumerate(result, start=1):
        row["rank"] = rank
    if len(result) != len(candidates) or {row["doc_id"] for row in result} != set(before):
        raise AssertionError("Cross-encoder changed the hybrid candidate set")
    return result
