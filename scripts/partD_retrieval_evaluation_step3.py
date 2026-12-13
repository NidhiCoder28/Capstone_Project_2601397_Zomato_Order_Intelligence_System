"""Part D Step 3: evaluate four retrieval strategies on the golden set."""
from __future__ import annotations

import hashlib
import json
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
    EMBEDDING_MODEL_ID, EXPECTED_DIMENSION, HELP_CENTER_PATH, PERSIST_DIRECTORY,
    load_embedding_model, load_policy_corpus, open_verified_policy_collection,
    validate_normalized_vectors,
)
from app.retrieval import (  # noqa: E402
    CROSS_ENCODER_BATCH_SIZE, CROSS_ENCODER_MODEL_ID, MAX_CANDIDATES, RRF_K,
    assert_tokenizer_contract, bm25_retrieve, build_bm25_index,
    dense_retrieve_batch, encode_question_batch, load_cross_encoder,
    reciprocal_rank_fusion, rerank_cross_encoder, tokenize, verify_rrf_example,
)

GOLDEN_SET_PATH = ROOT / "data" / "golden_set.json"
REPORT_PATH = ROOT / "reports" / "partD_support_assistant.md"
DENSE_SCORE_PATH = ROOT / "models" / "partD_dense_similarity_scores_step3.json"
DENSE_SCORE_RECHECK_PATH = ROOT / "models" / "partD_dense_similarity_scores_step3_recheck.json"
RANK_ARTIFACT_PATH = ROOT / "models" / "partD_retrieval_rank_table_step3.json"
HISTORICAL_BASELINE = {
    "Dense": {"hit_count": 13, "hit_rate": 0.812500, "mrr": 0.810417, "misses": 0},
    "BM25": {"hit_count": 12, "hit_rate": 0.750000, "mrr": 0.622396, "misses": 3},
    "Hybrid RRF": {"hit_count": 14, "hit_rate": 0.875000, "mrr": 0.743924, "misses": 0},
    "Cross-encoder reranking": {"hit_count": 14, "hit_rate": 0.875000, "mrr": 0.861979, "misses": 0},
}
STEP3_HEADING = "## Step 3: Retrieval Strategies and Measurement"
STRATEGIES = ("Dense", "BM25", "Hybrid RRF", "Cross-encoder reranking")
OVERHEAD_ORDER = {"BM25": 0, "Dense": 1, "Hybrid RRF": 2, "Cross-encoder reranking": 3}


def markdown_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", "<br>")


def load_golden_questions(corpus: list[dict[str, str]]) -> list[dict[str, str]]:
    rows = json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) != 16:
        raise AssertionError("Expected exactly 16 golden questions")
    corpus_ids = {row["doc_id"] for row in corpus}
    questions = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("question"), str):
            raise ValueError("Golden rows must contain question and expected_doc_id")
        expected = row.get("expected_doc_id")
        if not row["question"].strip() or not isinstance(expected, str) or expected not in corpus_ids:
            raise AssertionError(f"Invalid question or missing expected document: {expected!r}")
        questions.append({"question": row["question"], "expected_doc_id": expected})
    return questions


def validate_ranking(results: list[dict[str, Any]], corpus_ids: set[str], method: str) -> None:
    ids = [row["doc_id"] for row in results]
    if len(ids) != len(set(ids)) or len(ids) > MAX_CANDIDATES or not set(ids) <= corpus_ids:
        raise AssertionError(f"{method} returned duplicate, unknown, or excessive IDs")
    for rank, row in enumerate(results, start=1):
        if row.get("rank") != rank or not 1 <= rank <= 10:
            raise AssertionError(f"{method} contains invalid one-based ranks")
        if not row.get("document"):
            raise AssertionError(f"{method} returned empty document text")
        if method == "BM25" and not float(row["score"]) > 0.0:
            raise AssertionError("BM25 returned a non-positive score")


def build_rank_table(questions, all_results) -> list[dict[str, Any]]:
    table = []
    for i, question in enumerate(questions):
        row = {"question_no": i + 1, "question": question["question"],
               "expected_doc_id": question["expected_doc_id"]}
        for strategy in STRATEGIES:
            row[strategy] = next(
                (item["rank"] for item in all_results[strategy][i]
                 if item["doc_id"] == question["expected_doc_id"]),
                None,
            )
        table.append(row)
    return table


def calculate_metrics(rank_rows) -> dict[str, dict[str, float | int]]:
    count = len(rank_rows)
    result = {}
    for strategy in STRATEGIES:
        ranks = [row[strategy] for row in rank_rows]
        hits = sum(rank is not None and rank <= 3 for rank in ranks)
        result[strategy] = {
            "hit_count": hits,
            "hit_rate": hits / count,
            "mrr": sum(0.0 if rank is None else 1.0 / rank for rank in ranks) / count,
            "misses": sum(rank is None for rank in ranks),
        }
    return result


def verify_metrics_independently(rank_rows, metrics) -> None:
    for strategy in STRATEGIES:
        ranks = [row[strategy] for row in rank_rows]
        n = len(rank_rows)
        hits = sum(rank is not None and 1 <= rank <= 3 for rank in ranks)
        mrr = sum(1.0 / rank if rank is not None and 1 <= rank <= 10 else 0.0
                  for rank in ranks) / n
        misses = sum(rank is None for rank in ranks)
        if hits != metrics[strategy]["hit_count"] or misses != metrics[strategy]["misses"]:
            raise AssertionError(f"{strategy} summary counts disagree with rank table")
        if not math.isclose(hits / n, metrics[strategy]["hit_rate"], abs_tol=1e-12, rel_tol=0.0):
            raise AssertionError(f"{strategy} Hit Rate@3 disagrees with rank table")
        if not math.isclose(mrr, metrics[strategy]["mrr"], abs_tol=1e-12, rel_tol=0.0):
            raise AssertionError(f"{strategy} MRR@10 disagrees with rank table")


def select_failure_cases(rank_rows) -> list[int]:
    failed = [
        i for i, row in enumerate(rank_rows)
        if any(row[name] is None or row[name] > 3 for name in STRATEGIES)
    ]
    if len(failed) >= 2:
        failed.sort(key=lambda i: (
            -sum(rank_rows[i][name] is None or rank_rows[i][name] > 3 for name in STRATEGIES),
            -max(11 if rank_rows[i][name] is None else rank_rows[i][name] for name in STRATEGIES),
            i,
        ))
        return failed[:2]
    remaining = [i for i in range(len(rank_rows)) if i not in failed]
    remaining.sort(key=lambda i: (
        -min(11 if rank_rows[i][name] is None else rank_rows[i][name] for name in STRATEGIES), i
    ))
    return (failed + remaining)[:2]



def failure_analysis(case_indices, questions, rank_rows, all_results, corpus_by_id) -> list[str]:
    blocks = []
    for i in case_indices:
        row = rank_rows[i]
        expected_id = row["expected_doc_id"]
        question = questions[i]["question"]
        expected_text = corpus_by_id[expected_id]["text"]
        is_failure = any(row[name] is None or row[name] > 3 for name in STRATEGIES)
        query_terms = set(tokenize(question))
        policy_terms = set(tokenize(expected_text))
        shared = sorted(query_terms & policy_terms)
        question_only = sorted(query_terms - policy_terms)
        lines = [
            f"**Question {i + 1} ({'outside-top-3 case' if is_failure else 'lowest-ranked case'}):** {markdown_cell(question)}",
            f"Expected policy: {expected_id} — {markdown_cell(expected_text)}",
            "Expected-document ranks: " + "; ".join(
                f"{name}={row[name] if row[name] is not None else 'miss'}" for name in STRATEGIES
            ),
        ]
        for strategy in STRATEGIES:
            top = all_results[strategy][i][:3]
            found = ", ".join(f"{item['doc_id']}@{item['rank']}" for item in top) or "(no results)"
            lines.append(f"{strategy} top results: {found}")
        lines.append(
            "Token evidence (descriptive, not causal): shared terms="
            + (", ".join(shared) if shared else "none")
            + "; question terms absent from expected policy="
            + (", ".join(question_only) if question_only else "none")
            + "."
        )
        fixes = [name for name in STRATEGIES if row[name] is not None and row[name] <= 3]
        if fixes:
            lines.append("Strategies placing the expected policy in top 3: " + ", ".join(fixes) + ".")
        else:
            lines.append(
                "No strategy places the expected policy in top 3; query rewriting or a curated alias list may help."
            )
        blocks.append("\n".join(lines))
    return blocks


def propose_best_retriever(metrics) -> str:
    return sorted(
        STRATEGIES,
        key=lambda name: (
            -int(metrics[name]["hit_count"]),
            -float(metrics[name]["mrr"]),
            OVERHEAD_ORDER[name],
        ),
    )[0]


def render_report(corpus_count, questions, rank_rows, metrics, failures, proposed, elapsed) -> str:
    lines = [
        STEP3_HEADING,
        "",
        f"Corpus: {corpus_count} indexed policies; golden questions: {len(questions)} in source order.",
        f"Dense model: {EMBEDDING_MODEL_ID}; batch-normalized queries; cosine similarity = 1 - Chroma cosine distance.",
        f"BM25: rank-bm25==0.2.2; tokenizer=re.findall(r\"[a-z0-9]+\", text.lower()); strictly positive scores only; top 10.",
        f"Hybrid: RRF k={RRF_K}, one-based ranks; score=1/(60+dense_rank)+1/(60+BM25_rank); top 10 of the union, no raw-score mixing.",
        f"Cross-encoder: {CROSS_ENCODER_MODEL_ID}, cached local CPU model; raw relevance logits, not cosine similarities or probabilities; reranks only hybrid candidates in batches of {CROSS_ENCODER_BATCH_SIZE}.",
        "",
        "| # | Question | Expected ID | Dense rank | BM25 rank | Hybrid rank | Cross-encoder rank |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for row in rank_rows:
        ranks = " | ".join(str(row[name]) if row[name] is not None else "miss" for name in STRATEGIES)
        lines.append(
            f"| {row['question_no']} | {markdown_cell(row['question'])} | {row['expected_doc_id']} | {ranks} |"
        )
    lines.extend([
        "",
        "| Strategy | Hit@3 count / 16 | Hit Rate@3 | MRR@10 | Miss count |",
        "|---|---:|---:|---:|---:|",
    ])
    for name in STRATEGIES:
        metric = metrics[name]
        lines.append(
            f"| {name} | {metric['hit_count']} / 16 | {metric['hit_rate']:.6f} | "
            f"{metric['mrr']:.6f} | {metric['misses']} |"
        )
    lines.extend([
        "",
        f"Historical baseline comparison (Hit@3, MRR@10, misses): {all(row['matches'] for row in historical_baseline_comparison(metrics).values())}. Actual metrics are always retained.",
        "Failure analysis:",
        "",
        "\n\n".join(failures),
        "",
        "Previously approved Step 4 retriever: Cross-encoder reranking. This targeted run does not tune or reselect the retriever.",
        "Recheck dense top-10 scores are saved separately; historical Step 4 dense artifact remains unchanged.",
        f"Execution time: {elapsed:.2f} seconds. No fallback used.",
        "Validation: PASS; all four strategies cover the same 16 questions, rank-table metrics independently match the summary, and expected IDs are used only for evaluation.",
    ])
    return "\n".join(lines)


def update_report_section(section: str) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.exists() else ""
    matches = list(re.finditer(r"(?m)^## Step 3: Retrieval Strategies and Measurement\s*$", existing))
    if len(matches) > 1:
        raise ValueError("Duplicate Step 3 sections found; refusing to rewrite")
    if matches:
        start = matches[0].start()
        following = re.search(r"(?m)^## ", existing[matches[0].end():])
        end = matches[0].end() + following.start() if following else len(existing)
        updated = existing[:start] + section.rstrip() + "\n\n" + existing[end:].lstrip("\r\n")
    else:
        updated = existing.rstrip() + "\n\n" + section.rstrip() + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8", newline="")


def save_dense_scores(questions, dense_results, output_path: Path = DENSE_SCORE_PATH) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": EMBEDDING_MODEL_ID,
        "metric": "cosine_similarity",
        "questions": [
            {
                "question_no": i + 1,
                "question": questions[i]["question"],
                "top10": [
                    {"rank": result["rank"], "doc_id": result["doc_id"],
                     "similarity": float(result["similarity"])}
                    for result in ranking
                ],
            }
            for i, ranking in enumerate(dense_results)
        ],
    }
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )



def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def historical_baseline_comparison(metrics) -> dict[str, Any]:
    comparison = {}
    for name in STRATEGIES:
        actual = metrics[name]
        expected = HISTORICAL_BASELINE[name]
        comparison[name] = {
            "matches": (
                actual["hit_count"] == expected["hit_count"]
                and actual["misses"] == expected["misses"]
                and math.isclose(actual["hit_rate"], expected["hit_rate"], rel_tol=0.0, abs_tol=1e-6)
                and math.isclose(actual["mrr"], expected["mrr"], rel_tol=0.0, abs_tol=1e-6)
            ),
            "historical": expected,
            "actual": actual,
        }
    return comparison


def save_rank_artifact(questions, rank_rows, metrics, elapsed: float) -> Path:
    comparison = historical_baseline_comparison(metrics)
    payload = {
        "schema_version": 1,
        "step": "Part D Step 3 targeted retrieval reevaluation",
        "model_ids": {"embedding": EMBEDDING_MODEL_ID, "cross_encoder": CROSS_ENCODER_MODEL_ID},
        "configuration": {
            "question_count": 16,
            "max_candidates": MAX_CANDIDATES,
            "rrf_k": RRF_K,
            "bm25_positive_scores_only": True,
            "cross_encoder_candidate_source": "hybrid RRF top 10",
            "cross_encoder_batch_size": CROSS_ENCODER_BATCH_SIZE,
            "dense_score_artifact": str(DENSE_SCORE_RECHECK_PATH.relative_to(ROOT)),
        },
        "source_sha256": {
            "golden_set": sha256_file(GOLDEN_SET_PATH),
            "help_center": sha256_file(HELP_CENTER_PATH),
            "retrieval_script": sha256_file(Path(__file__).resolve()),
            "retrieval_module": sha256_file(ROOT / "app" / "retrieval.py"),
            "embedding_module": sha256_file(ROOT / "app" / "embeddings.py"),
        },
        "dense_score_artifact_sha256": sha256_file(DENSE_SCORE_RECHECK_PATH),
        "rank_rows": rank_rows,
        "metrics": metrics,
        "historical_baseline": HISTORICAL_BASELINE,
        "historical_baseline_comparison": comparison,
        "all_historical_metrics_match": all(row["matches"] for row in comparison.values()),
        "runtime_seconds": float(elapsed),
    }
    RANK_ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = RANK_ARTIFACT_PATH.with_suffix(RANK_ARTIFACT_PATH.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(RANK_ARTIFACT_PATH)
    return RANK_ARTIFACT_PATH

def run() -> None:
    started = time.perf_counter()
    print("[1/7] Validating corpus, golden set, and existing Step 2 index...", flush=True)
    corpus = load_policy_corpus(HELP_CENTER_PATH)
    collection, stored_vectors = open_verified_policy_collection(corpus, PERSIST_DIRECTORY)
    corpus_ids = {row["doc_id"] for row in corpus}
    corpus_by_id = {row["doc_id"]: row for row in corpus}
    document_vectors = np.stack([stored_vectors[row["doc_id"]] for row in corpus])
    if document_vectors.shape != (len(corpus), EXPECTED_DIMENSION):
        raise AssertionError("Persisted document embedding matrix has wrong dimensions")
    questions = load_golden_questions(corpus)
    verify_rrf_example()
    assert_tokenizer_contract()

    print("[2/7] Batch-encoding 16 golden questions and running dense retrieval...", flush=True)
    model = load_embedding_model()
    query_vectors = encode_question_batch([row["question"] for row in questions], model=model)
    if query_vectors.shape != (16, EXPECTED_DIMENSION):
        raise AssertionError("Expected a (16, 384) query embedding matrix")
    dense = dense_retrieve_batch(query_vectors, collection, corpus, top_k=MAX_CANDIDATES)

    print("[3/7] Building one BM25 index and retrieving positive-score matches...", flush=True)
    bm25_index = build_bm25_index(corpus)
    bm25 = [
        bm25_retrieve(row["question"], bm25_index, corpus, top_k=MAX_CANDIDATES)
        for row in questions
    ]

    print("[4/7] Fusing dense and BM25 rankings with RRF...", flush=True)
    hybrid = [
        reciprocal_rank_fusion(dense[i], bm25[i], k=RRF_K, top_k=MAX_CANDIDATES)
        for i in range(len(questions))
    ]

    print("[5/7] Loading cached CPU cross-encoder...", flush=True)
    try:
        cross_encoder = load_cross_encoder()
    except Exception as exc:
        raise RuntimeError(
            "Cross-encoder could not load from local cache. No download or fallback was attempted; "
            "approval is required before choosing a fallback."
        ) from exc

    print("[6/7] Reranking hybrid candidates and calculating metrics...", flush=True)
    reranked = []
    for i, row in enumerate(questions):
        print(f"  Cross-encoder question {i + 1}/16", flush=True)
        reranked.append(
            rerank_cross_encoder(
                row["question"], hybrid[i], cross_encoder=cross_encoder,
                batch_size=CROSS_ENCODER_BATCH_SIZE,
            )
        )

    all_results = {
        "Dense": dense,
        "BM25": bm25,
        "Hybrid RRF": hybrid,
        "Cross-encoder reranking": reranked,
    }
    if any(len(all_results[name]) != 16 for name in STRATEGIES):
        raise AssertionError("All four retrieval strategies must evaluate all 16 questions")
    for name in STRATEGIES:
        for ranking in all_results[name]:
            validate_ranking(ranking, corpus_ids, name)
    for i in range(16):
        before = [row["doc_id"] for row in hybrid[i]]
        after = [row["doc_id"] for row in reranked[i]]
        if len(before) != len(after) or set(before) != set(after):
            raise AssertionError("Cross-encoder changed candidate IDs or candidate count")

    rank_rows = build_rank_table(questions, all_results)
    for row in rank_rows:
        for name in STRATEGIES:
            rank = row[name]
            if rank is not None and (not isinstance(rank, int) or not 1 <= rank <= 10):
                raise AssertionError("Recorded rank must be an integer from 1 to 10 or miss")
    metrics = calculate_metrics(rank_rows)
    verify_metrics_independently(rank_rows, metrics)
    for name in STRATEGIES:
        if not 0.0 <= metrics[name]["hit_rate"] <= 1.0:
            raise AssertionError("Hit Rate@3 is outside [0, 1]")
        if not 0.0 <= metrics[name]["mrr"] <= 1.0:
            raise AssertionError("MRR@10 is outside [0, 1]")

    failures = failure_analysis(
        select_failure_cases(rank_rows), questions, rank_rows, all_results, corpus_by_id
    )
    proposed = propose_best_retriever(metrics)
    save_dense_scores(questions, dense, DENSE_SCORE_RECHECK_PATH)
    elapsed = time.perf_counter() - started
    rank_artifact_path = save_rank_artifact(questions, rank_rows, metrics, elapsed)
    report = render_report(len(corpus), questions, rank_rows, metrics, failures, proposed, elapsed)

    print("[7/7] Writing actual metrics, failure analysis, and dense-score reuse artifact...", flush=True)
    update_report_section(report)

    print(f"Corpus count: {len(corpus)}; golden-question count: {len(questions)}", flush=True)
    print(f"Embedding model: {EMBEDDING_MODEL_ID}; cross-encoder: {CROSS_ENCODER_MODEL_ID} (cached CPU)", flush=True)
    print(f"BM25 tokenizer validation: PASS ({tokenize('ZPOL-GC-04')})", flush=True)
    print("Strategy | Hit@3 count | Hit Rate@3 | MRR@10 | Misses", flush=True)
    for name in STRATEGIES:
        metric = metrics[name]
        print(
            f"{name} | {metric['hit_count']}/16 | {metric['hit_rate']:.6f} | "
            f"{metric['mrr']:.6f} | {metric['misses']}",
            flush=True,
        )
    print("Failure cases:", flush=True)
    for i, block in zip(select_failure_cases(rank_rows), failures):
        rank_text = ", ".join(
            f"{name}={rank_rows[i][name] if rank_rows[i][name] is not None else 'miss'}"
            for name in STRATEGIES
        )
        print(
            f"Q{i + 1}: expected {rank_rows[i]['expected_doc_id']}; {rank_text}; "
            f"terms={block.splitlines()[-2]}",
            flush=True,
        )
    print("Previously approved retriever: Cross-encoder reranking (unchanged).", flush=True)
    print(f"Historical baseline comparison: {all(row['matches'] for row in historical_baseline_comparison(metrics).values())}", flush=True)
    print(f"Rank table artifact: {rank_artifact_path}", flush=True)
    print(f"Recheck dense score artifact: {DENSE_SCORE_RECHECK_PATH}", flush=True)
    print(f"Historical dense artifact preserved: {DENSE_SCORE_PATH}", flush=True)
    print(f"Execution time: {time.perf_counter() - started:.2f} seconds", flush=True)
    print("Validation: PASS", flush=True)
    print(f"Dense score artifact: {DENSE_SCORE_PATH}", flush=True)
    print(f"Report: {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    start_time = time.perf_counter()
    try:
        run()
    except Exception as exc:
        print(f"Execution time before failure: {time.perf_counter() - start_time:.2f} seconds", flush=True)
        print(f"Validation: FAIL ({exc})", flush=True)
        raise


