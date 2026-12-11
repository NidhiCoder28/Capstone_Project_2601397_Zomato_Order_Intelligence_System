# Part D: Support Assistant

TODO: report triage, retrieval, guardrail, and assistant evaluation results.

## Step 1: Prompt-engineered ticket triage

Backend: Qwen/Qwen2.5-0.5B-Instruct via Transformers, cached local files only, CPU, float32, low_cpu_mem_usage=True, greedy decoding (do_sample=False). Model ID: Qwen/Qwen2.5-0.5B-Instruct.
Evaluation sample: 100 tickets from tickets.sample(100, random_state=42); both prompts used the same ticket IDs in the same order.
Few-shot examples: 6; category coverage: account, delivery_delay, food_quality, payment_failure, refund, wrong_item; exact-text overlap with evaluation: 0 (assertion passed).
Smoke test: passed strict JSON validation before the 200 evaluation inferences; one ticket at a time; no retries.
Smoke test category: payment_failure. Decoding: greedy, do_sample=False, max_new_tokens=64; tokenizer/model loaded once on CPU from cached local files.

| Prompt | Correct | Accuracy (n=100) | Invalid outputs | Invalid rate | Invalid error types |
|---|---:|---:|---:|---:|---|
| Zero-shot | 58 | 0.5800 | 0 | 0.0000 | {} |
| Few-shot | 71 | 0.7100 | 0 | 0.0000 | {} |

Interpretation: Few-shot examples raised overall accuracy by 13 percentage points without producing invalid outputs. They improved results for account, delivery_delay, payment_failure and wrong_item, while food_quality and refund recall declined, so the overall gain came with class-level tradeoffs.

| Category | Zero-shot precision | Zero-shot recall | Few-shot precision | Few-shot recall |
|---|---:|---:|---:|---:|
| account | 0.7143 | 0.3846 | 1.0000 | 0.4615 |
| delivery_delay | 0.0000 | 0.0000 | 1.0000 | 0.2222 |
| food_quality | 1.0000 | 0.8667 | 1.0000 | 0.7333 |
| payment_failure | 0.4800 | 0.5217 | 0.7931 | 1.0000 |
| refund | 1.0000 | 0.8462 | 1.0000 | 0.6923 |
| wrong_item | 0.3864 | 0.9444 | 0.4390 | 1.0000 |

### Zero-shot confusion matrix (valid predictions only)

| Actual \\ Predicted | account | delivery_delay | food_quality | payment_failure | refund | wrong_item |
|---|---|---|---|---|---|---|
| account | 5 | 0 | 0 | 7 | 0 | 1 |
| delivery_delay | 0 | 0 | 0 | 3 | 0 | 15 |
| food_quality | 0 | 0 | 13 | 0 | 0 | 2 |
| payment_failure | 2 | 0 | 0 | 12 | 0 | 9 |
| refund | 0 | 0 | 0 | 2 | 11 | 0 |
| wrong_item | 0 | 0 | 0 | 1 | 0 | 17 |

### Few-shot confusion matrix (valid predictions only)

| Actual \\ Predicted | account | delivery_delay | food_quality | payment_failure | refund | wrong_item |
|---|---|---|---|---|---|---|
| account | 6 | 0 | 0 | 1 | 0 | 6 |
| delivery_delay | 0 | 4 | 0 | 5 | 0 | 9 |
| food_quality | 0 | 0 | 11 | 0 | 0 | 4 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| refund | 0 | 0 | 0 | 0 | 9 | 4 |
| wrong_item | 0 | 0 | 0 | 0 | 0 | 18 |

Verification: PASS. For each prompt, valid + invalid predictions = 100; confusion-matrix sum + invalid = 100; accuracy uses 100 as denominator; per-class recall uses all actual tickets of that class, including invalid outputs as misses; all metrics are finite and within [0, 1].
Report generated from actual model outputs. Invalid outputs remain incorrect and are not repaired or retried.

## Step 2: Retrieval Index

Corpus source: data/help_center.json; documents=18.
Indexed document format: doc_id + colon + one space + original policy text; source IDs and texts preserved.
Embedding model: sentence-transformers/all-MiniLM-L6-v2 on CPU; document shape=(18, 384); query shape=(384,).
Normalization: document and query vectors finite and L2-normalized; atol=1e-6, rtol=0; maximum unit-norm deviation=1.192e-07.
Character lengths: maximum raw policy text=130; maximum indexed string=142.
Recursive splitter: chunk_size=300, chunk_overlap=0; raw chunks=18; indexed chunks=18.
Each short, self-contained policy remained exactly one unchanged chunk in both forms. Splitting would separate a condition from its policy action or exception and weaken retrieval context.
ChromaDB persistence path: C:\Users\vikas\OneDrive\Desktop\Capstone-Project---2601397--Zomato-Order-Intelligence-System\vector_store\partd_policy_index; collection=zomato_help_center_policy; distance configuration=cosine; reopened persisted count=18.
Metadata-filtered query (category=RF): My order was cancelled before the restaurant accepted it. How long until the refund reaches my original payment method?

| Document ID | Indexed text | Category | Cosine distance | Cosine similarity |
|---|---|---|---:|---:|
| ZPOL-RF-02 | ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. | RF | 0.25562435 | 0.74437565 |
| ZPOL-RF-03 | ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value. | RF | 0.46638960 | 0.53361040 |
| ZPOL-RF-01 | ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app. | RF | 0.48250765 | 0.51749235 |

Cosine conversion: similarity = 1 - distance for this cosine-configured collection. With squared Euclidean distance and unit vectors, the equivalent conversion would be similarity = 1 - distance/2.
Independent similarity check: each returned value matched the NumPy dot product of normalized query and persisted document vectors within atol=1e-05, rtol=0.
Rebuild command: & $py scripts\partD_build_index.py
Validation: PASS; elapsed execution time=9.23 seconds.
Non-fatal warning: sentence-transformers==5.7.0 emitted its tokenizer_kwargs to processor_kwargs deprecation warning; the installed library was not modified or upgraded.

## Step 3: Retrieval Strategies and Measurement

Corpus: 18 indexed policies; golden questions: 16 in source order.
Dense model: sentence-transformers/all-MiniLM-L6-v2; batch-normalized queries; cosine similarity = 1 - Chroma cosine distance.
BM25: rank-bm25==0.2.2; tokenizer=re.findall(r"[a-z0-9]+", text.lower()); strictly positive scores only; top 10.
Hybrid: RRF k=60, one-based ranks; score=1/(60+dense_rank)+1/(60+BM25_rank); top 10 of the union, no raw-score mixing.
Cross-encoder: cross-encoder/ms-marco-MiniLM-L-6-v2, cached local CPU model; raw relevance logits, not cosine similarities or probabilities; reranks only hybrid candidates in batches of 16.

| # | Question | Expected ID | Dense rank | BM25 rank | Hybrid rank | Cross-encoder rank |
|---:|---|---|---:|---:|---:|---:|
| 1 | I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | 2 | 8 | 3 | 8 |
| 2 | How long until my cancelled order's money comes back? | ZPOL-RF-02 | 1 | 3 | 2 | 1 |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| 4 | My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | 5 | miss | 9 | 6 |
| 6 | UPI debited my bank but there is no order in the app | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| 8 | I want all my personal data erased | ZPOL-AC-01 | 1 | miss | 1 | 1 |
| 9 | How can I change the mobile number linked to my profile? | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | The dal was spoiled, until when can I complain? | ZPOL-QL-01 | 1 | miss | 8 | 1 |
| 11 | I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| 12 | I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | What does ZPOL-GC-04 say? | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| 14 | Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | On which weekday do partners receive payouts? | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

| Strategy | Hit@3 count / 16 | Hit Rate@3 | MRR@10 | Miss count |
|---|---:|---:|---:|---:|
| Dense | 13 / 16 | 0.812500 | 0.810417 | 0 |
| BM25 | 12 / 16 | 0.750000 | 0.622396 | 3 |
| Hybrid RRF | 14 / 16 | 0.875000 | 0.743924 | 0 |
| Cross-encoder reranking | 14 / 16 | 0.875000 | 0.861979 | 0 |

Failure analysis:

**Question 5 (outside-top-3 case):** The delivery partner is not picking up calls
Expected policy: ZPOL-DL-02 — If the rider cannot be reached for 10 minutes, support re-assigns the order to a new rider and informs the customer.
Expected-document ranks: Dense=5; BM25=miss; Hybrid RRF=9; Cross-encoder reranking=6
Dense top results: ZPOL-SF-01@1, ZPOL-PY-02@2, ZPOL-SF-02@3
BM25 top results: ZPOL-PY-02@1, ZPOL-PY-01@2, ZPOL-PR-01@3
Hybrid RRF top results: ZPOL-PY-02@1, ZPOL-SF-01@2, ZPOL-QL-01@3
Cross-encoder reranking top results: ZPOL-PY-02@1, ZPOL-SF-02@2, ZPOL-SF-01@3
Token evidence (descriptive, not causal): shared terms=the; question terms absent from expected policy=calls, delivery, is, not, partner, picking, up.
No strategy places the expected policy in top 3; query rewriting or a curated alias list may help.

**Question 10 (outside-top-3 case):** The dal was spoiled, until when can I complain?
Expected policy: ZPOL-QL-01 — Food quality complaints must be raised within 2 hours of delivery with a written description of the problem.
Expected-document ranks: Dense=1; BM25=miss; Hybrid RRF=8; Cross-encoder reranking=1
Dense top results: ZPOL-QL-01@1, ZPOL-RF-03@2, ZPOL-RF-01@3
BM25 top results: ZPOL-PY-01@1, ZPOL-RF-01@2, ZPOL-QL-02@3
Hybrid RRF top results: ZPOL-RF-01@1, ZPOL-QL-02@2, ZPOL-PR-01@3
Cross-encoder reranking top results: ZPOL-QL-01@1, ZPOL-RF-02@2, ZPOL-RP-07@3
Token evidence (descriptive, not causal): shared terms=the; question terms absent from expected policy=can, complain, dal, i, spoiled, until, was, when.
Strategies placing the expected policy in top 3: Dense, Cross-encoder reranking.

Proposed Step 4 retriever: Cross-encoder reranking; pending user approval. Selection prioritizes Hit Rate@3, then MRR@10, then lower computational overhead.
Dense top-10 cosine scores for Step 4 reuse: models/partD_dense_similarity_scores_step3.json.
Execution time: 10.64 seconds. No fallback used.
Validation: PASS; all four strategies cover the same 16 questions, rank-table metrics independently match the summary, and expected IDs are used only for evaluation.
