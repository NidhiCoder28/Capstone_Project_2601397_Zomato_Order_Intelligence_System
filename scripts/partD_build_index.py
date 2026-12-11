"""Part D Step 2: build and verify the persistent policy retrieval index."""
from __future__ import annotations

import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.embeddings import (  # noqa: E402
    COLLECTION_NAME,
    EMBEDDING_MODEL_ID,
    PERSIST_DIRECTORY,
    SIMILARITY_ATOL,
    embed_documents,
    embed_query,
    load_embedding_model,
    load_policy_corpus,
    rebuild_policy_collection,
    reopen_and_validate_collection,
    verify_recursive_chunks,
)


REPORT_PATH = ROOT / "reports" / "partD_support_assistant.md"
STEP2_HEADING = "## Step 2: Retrieval Index"
REFUND_QUERY = (
    "My order was cancelled before the restaurant accepted it. "
    "How long until the refund reaches my original payment method?"
)


def markdown_cell(value: Any) -> str:
    """Keep report table cells on one row."""
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", "<br>")


def update_report_section(section: str) -> None:
    """Replace only Step 2, retaining Step 1 and all other report sections."""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.exists() else ""
    matches = list(re.finditer(r"(?m)^## Step 2: Retrieval Index\s*$", existing))
    if len(matches) > 1:
        raise ValueError("Report contains duplicate Step 2 sections; refusing to rewrite")
    if matches:
        start = matches[0].start()
        next_heading = re.search(r"(?m)^## ", existing[matches[0].end():])
        end = matches[0].end() + next_heading.start() if next_heading else len(existing)
        updated = existing[:start] + section.rstrip() + "\n\n" + existing[end:].lstrip("\r\n")
    else:
        updated = existing.rstrip() + "\n\n" + section.rstrip() + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8", newline="")


def refund_category(corpus: list[dict[str, str]]) -> str:
    """Infer the refund code from refund-related source policy text."""
    codes = {
        record["category"]
        for record in corpus
        if re.search(r"\brefund", record["text"], flags=re.IGNORECASE)
    }
    if len(codes) != 1:
        raise AssertionError(f"Expected one corpus-derived refund code; found {sorted(codes)}")
    return next(iter(codes))


def render_report(
    corpus: list[dict[str, str]],
    chunk_info: dict[str, Any],
    document_embeddings: np.ndarray,
    query_embedding: np.ndarray,
    max_norm_deviation: float,
    category: str,
    query: str,
    results: list[dict[str, Any]],
    persist_count: int,
    duration_seconds: float,
) -> str:
    lines = [
        STEP2_HEADING,
        "",
        f"Corpus source: data/help_center.json; documents={len(corpus)}.",
        "Indexed document format: doc_id + colon + one space + original policy text; source IDs and texts preserved.",
        f"Embedding model: {EMBEDDING_MODEL_ID} on CPU; document shape={document_embeddings.shape}; query shape={query_embedding.shape}.",
        f"Normalization: document and query vectors finite and L2-normalized; atol=1e-6, rtol=0; maximum unit-norm deviation={max_norm_deviation:.3e}.",
        f"Character lengths: maximum raw policy text={chunk_info['max_raw_length']}; maximum indexed string={chunk_info['max_indexed_length']}.",
        f"Recursive splitter: chunk_size={chunk_info['chunk_size']}, chunk_overlap={chunk_info['chunk_overlap']}; raw chunks={chunk_info['raw_chunk_count']}; indexed chunks={chunk_info['indexed_chunk_count']}.",
        "Each short, self-contained policy remained exactly one unchanged chunk in both forms. Splitting would separate a condition from its policy action or exception and weaken retrieval context.",
        f"ChromaDB persistence path: {PERSIST_DIRECTORY}; collection={COLLECTION_NAME}; distance configuration=cosine; reopened persisted count={persist_count}.",
        f"Metadata-filtered query (category={category}): {markdown_cell(query)}",
        "",
        "| Document ID | Indexed text | Category | Cosine distance | Cosine similarity |",
        "|---|---|---|---:|---:|",
    ]
    for result in results:
        lines.append(
            f"| {markdown_cell(result['doc_id'])} | {markdown_cell(result['document'])} | "
            f"{markdown_cell(result['category'])} | {result['distance']:.8f} | {result['similarity']:.8f} |"
        )
    lines.extend(
        [
            "",
            "Cosine conversion: similarity = 1 - distance for this cosine-configured collection. With squared Euclidean distance and unit vectors, the equivalent conversion would be similarity = 1 - distance/2.",
            f"Independent similarity check: each returned value matched the NumPy dot product of normalized query and persisted document vectors within atol={SIMILARITY_ATOL:g}, rtol=0.",
            r"Rebuild command: & $py scripts\partD_build_index.py",
            f"Validation: PASS; elapsed execution time={duration_seconds:.2f} seconds.",
        ]
    )
    return "\n".join(lines)


def run() -> None:
    start = time.perf_counter()
    print("[1/4] Loading and validating policy corpus and chunks...", flush=True)
    corpus = load_policy_corpus()
    chunk_info = verify_recursive_chunks(corpus, chunk_size=300, chunk_overlap=0)

    print("[2/4] Loading cached MiniLM model and embedding all documents...", flush=True)
    try:
        model = load_embedding_model()
    except Exception as exc:
        raise RuntimeError(
            "The local embedding model could not be loaded. Stopped without downloading "
            "or switching to TF-IDF; approval is required before using a fallback."
        ) from exc
    document_embeddings = embed_documents(corpus, model=model)
    document_norms = np.linalg.norm(document_embeddings, axis=1)
    document_norm_deviation = float(np.max(np.abs(document_norms - 1.0)))

    print("[3/4] Rebuilding and reopening the dedicated cosine Chroma collection...", flush=True)
    rebuild_policy_collection(corpus, document_embeddings, PERSIST_DIRECTORY)
    collection, stored_vectors = reopen_and_validate_collection(
        corpus, document_embeddings, PERSIST_DIRECTORY
    )
    persisted_count = int(collection.count())

    print("[4/4] Running refund-filtered query and validating similarities...", flush=True)
    category = refund_category(corpus)
    query_embedding = embed_query(REFUND_QUERY, model=model)
    query_norm_deviation = float(abs(np.linalg.norm(query_embedding) - 1.0))
    max_norm_deviation = max(document_norm_deviation, query_norm_deviation)
    if not math.isclose(float(np.linalg.norm(query_embedding)), 1.0, abs_tol=1e-6, rel_tol=0.0):
        raise AssertionError("Query embedding is not unit-normalized")

    query_result = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=min(3, persisted_count),
        where={"category": category},
        include=["documents", "metadatas", "distances"],
    )
    result_ids = query_result["ids"][0]
    result_documents = query_result["documents"][0]
    result_metadata = query_result["metadatas"][0]
    result_distances = query_result["distances"][0]
    results: list[dict[str, Any]] = []
    for doc_id, document, metadata, raw_distance in zip(
        result_ids, result_documents, result_metadata, result_distances
    ):
        distance = float(raw_distance)
        similarity = 1.0 - distance
        if metadata.get("category") != category:
            raise AssertionError("Metadata filter returned a document from another category")
        if not math.isfinite(distance) or not math.isfinite(similarity):
            raise AssertionError("Query returned a non-finite cosine value")
        if not -1e-6 <= similarity <= 1.0 + 1e-6:
            raise AssertionError(f"Cosine similarity outside expected range: {similarity}")
        independent = float(np.dot(query_embedding, stored_vectors[doc_id]))
        if not np.isclose(similarity, independent, atol=SIMILARITY_ATOL, rtol=0.0):
            raise AssertionError(
                f"Chroma/NumPy similarity mismatch for {doc_id}: {similarity} vs {independent}"
            )
        results.append(
            {
                "doc_id": doc_id,
                "document": document,
                "category": metadata["category"],
                "distance": distance,
                "similarity": similarity,
            }
        )
    if not results or len(results) > 3:
        raise AssertionError("Refund query must return between one and three matching policies")
    if len(results) != len(result_ids):
        raise AssertionError("Query result fields have inconsistent lengths")
    for result in results:
        source = next(item for item in corpus if item["doc_id"] == result["doc_id"])
        if result["document"] != source["indexed_text"]:
            raise AssertionError(f"Query returned changed indexed text for {result['doc_id']}")

    duration_seconds = time.perf_counter() - start
    section = render_report(
        corpus,
        chunk_info,
        document_embeddings,
        query_embedding,
        max_norm_deviation,
        category,
        REFUND_QUERY,
        results,
        persisted_count,
        duration_seconds,
    )
    update_report_section(section)

    print(f"Embedding backend: {EMBEDDING_MODEL_ID} on CPU; one cached local model", flush=True)
    print(f"Corpus count: {len(corpus)}", flush=True)
    print(f"Maximum raw/indexed lengths: {chunk_info['max_raw_length']} / {chunk_info['max_indexed_length']}", flush=True)
    print(f"Raw/indexed chunk counts: {chunk_info['raw_chunk_count']} / {chunk_info['indexed_chunk_count']}", flush=True)
    print(f"Document/query embedding shapes: {document_embeddings.shape} / {query_embedding.shape}", flush=True)
    print(f"Maximum unit-norm deviation: {max_norm_deviation:.3e}", flush=True)
    print("ChromaDB distance metric: cosine", flush=True)
    print(f"Persisted collection count: {persisted_count}", flush=True)
    print(f"Refund query ({category}): {REFUND_QUERY}", flush=True)
    for item in results:
        print(
            f"{item['doc_id']} | category={item['category']} | distance={item['distance']:.8f} "
            f"| similarity={item['similarity']:.8f} | {item['document']}",
            flush=True,
        )
    print(f"Total execution time: {duration_seconds:.2f} seconds", flush=True)
    print("Validation: PASS", flush=True)
    print(f"Report: {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    started = time.perf_counter()
    try:
        run()
    except Exception as exc:
        elapsed = time.perf_counter() - started
        print(f"Total execution time before failure: {elapsed:.2f} seconds", flush=True)
        print(f"Validation: FAIL ({exc})", flush=True)
        raise
