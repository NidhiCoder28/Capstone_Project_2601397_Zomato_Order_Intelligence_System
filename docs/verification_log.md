# Verification Log`r`n`r`nRecord exact commands and actual outputs here. Do not claim checks passed until they have been run.

## Synthetic data generator

Command, run from the repository root:

```powershell
.\.venv\Scripts\python.exe data/generate_data.py
```

Observed output:

```text
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
```

The supplied generator was copied from the capstone document unchanged. It created the six CSV files and two JSON files described in the brief under `data/`.

## Part C Task 1: Customer segmentation

Manual VS Code execution: PASS
Command: & $py scripts\partC_customer_segmentation_step1.py
Observed: 1,800 customer rows; StandardScaler features monthly_orders, avg_order_value_inr, promo_share, late_night_share; KMeans K=2–7, n_init=10, random_state=42; six finite WCSS and exact Dunn rows; all clusters nonempty. Joblib physical-core warning was non-fatal.
Actual metrics (WCSS / exact Dunn / minimum cluster size):
| K | WCSS | Exact Dunn | Minimum cluster size |
|---:|---:|---:|---:|
| 2 | 3587.042519 | 0.174048 | 842 |
| 3 | 900.642647 | 0.334182 | 338 |
| 4 | 811.790502 | 0.010842 | 338 |
| 5 | 741.751326 | 0.013770 | 296 |
| 6 | 702.148664 | 0.028165 | 235 |
| 7 | 667.213076 | 0.028165 | 171 |

Elbow evidence K=3; maximum exact Dunn K=3 (0.334182). Approved K=3. Personal justification is reserved for the user. Detailed report: reports/partC_customer_intelligence.md.
Step 2 dependencies: use K=3 and the Task 1 standardized feature order/reusable functions; retain the manual justification from the user.
## Part C Task 2: Segment profiles and PCA

Manual VS Code execution: PASS (user-confirmed).
Command: `& $py scripts\partC_segment_profiles_pca_step2.py`
Observed results: 1,800 customers, three nonempty segments; counts sum to 1,800. Approved K=3 reused from Step 1 with matching WCSS 900.642647. StandardScaler feature order inherited from Step 1: monthly_orders, avg_order_value_inr, promo_share, late_night_share. PCA ratios PC1–PC4: 0.534105, 0.404573, 0.033699, 0.027622; three components retain at least 95% variance. Actual segment profiles, approved business names/actions, centroid coordinates and limitation are recorded in `reports/partC_customer_intelligence.md`.
Non-fatal warning reported by user: `UserWarning: X has feature names, but StandardScaler was fitted without feature names`.
## Part C Step 3: Order anomaly detection

Manual VS Code execution: PASS (user-confirmed; numerical results verified and accepted).
Command: & $py scripts\partC_anomaly_detection_step3.py
Combined cleaned pre-imputation train/test data: 11,960 unique retained order IDs. The five numeric features were median-imputed together. Isolation Forest used exactly items, order_value_inr, distance_km, prep_time_min, rider_load with contamination=0.01 and random_state=42. Truth labels were loaded after fitting and used only for evaluation.
| Method | Flagged | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Z-score (|z| > 3) | 120 | 120 | 0 | 0 | 11840 | 1.000000 | 1.000000 | 1.000000 |
| IQR (1.5 × IQR) | 156 | 120 | 36 | 0 | 11804 | 0.769231 | 1.000000 | 0.869565 |
| Isolation Forest | 120 | 119 | 1 | 1 | 11839 | 0.991667 | 0.991667 | 0.991667 |

Reusable Step 4 functions: load_clean_orders, prepare_anomaly_features, fit_isolation_forest, and evaluate_flags in scripts/partC_anomaly_detection_step3.py. Deployment recommendation is deferred until Step 4.
## Part C Step 4: Anomaly sensitivity and deployment recommendation

Manual VS Code execution: PASS (user-confirmed; numerical results verified).
Validation: 11,960 unique retained orders; 120 truth anomalies; Step 3 preprocessing, five features, combined median imputation, truth alignment and evaluation reused. Truth was not used during fitting. Contamination=0.01 reproduced Step 3 counts and metrics.
| Contamination | Flagged | TP | FP | FN | TN | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 60 | 60 | 0 | 60 | 11840 | 1.000000 | 0.500000 | 0.666667 |
| 0.01 | 120 | 119 | 1 | 1 | 11839 | 0.991667 | 0.991667 | 0.991667 |
| 0.02 | 240 | 120 | 120 | 0 | 11720 | 0.500000 | 1.000000 | 0.666667 |

Part A order_value_inr skewness: 11.179683 before log1p, 0.580436 after, on 9,568 training rows. Step 3 Z-score results remain unchanged at precision/recall/F1=1.000000. The user-approved recommendation follows.
Z-score achieved 100% precision, recall and F1; Isolation Forest at 0.01 achieved 99.17% for all three. I prefer Isolation Forest’s five-feature view (item quantity, order value, distance, preparation time and rider load) for flagging unusual basket or delivery conditions even at ordinary order values; Z-score uses order value alone. Part A reports strong positive order-value skew (11.179683). Extreme values risk masking anomalies: mean/SD rise from normal-only 758.641/432.479 to 1,019.228/2,721.371. Z-score is perfect here because normal max is 2,738 and anomaly minimum is 14,264, with no overlap. At 0.005 IF misses 60; at 0.02 it yields 120 false positives. At 0.01 it has one false positive and one miss. My production preference is reasoned, not proven; validate on representative live data.

## Part C Step 5: Item-based collaborative filtering

Manual VS Code execution: user-confirmed successful; numerical results verified.
Matrix: 2,996 × 80; 19,694 observed ratings; sparsity=91.7832%. Seed-42 20% rating holdout: global-mean RMSE=1.175105; item-based RMSE=1.005450; relative improvement=14.44%. Fallback counts: user mean=573; global mean=10.
| User | Top-five restaurant IDs |
|---:|---|
| 1 | 71, 58, 56, 46, 6 |
| 2 | 42, 68, 10, 8, 59 |
| 3 | 1, 11, 12, 13, 14 (predicted rating 4.000000 each) |

Approved sparsity-based interpretation:The matrix is 91.7832% sparse (8.2168% observed). On the same held-out ratings, item-based collaborative filtering RMSE was 1.005450 versus 1.175105 for the global-mean baseline, a 14.44% reduction. This supports the item-based predictor on this split despite sparse observations; it is evidence from a synthetic rating panel, not proof of live performance.


## Part D Step 1: Prompt-engineered ticket triage

Status: PASS (manual execution confirmed; Step 1 acceptance checks verified).
Backend: Qwen/Qwen2.5-0.5B-Instruct, cached local files, CPU, float32, one model/tokenizer load, deterministic greedy decoding. Smoke test passed before evaluation. Both prompts used the same 100 tickets sampled with random_state=42; six examples had zero exact-text overlap. Zero-shot accuracy=0.5800 (58/100), invalid=0/100. Few-shot accuracy=0.7100 (71/100), invalid=0/100; improvement +13 percentage points. Confusion matrices each sum to 100; metric calculations verified. Warning-only API cleanup followed the run; one-ticket smoke test pending. Details: reports/partD_support_assistant.md.
Command: & $py scripts\partD_ticket_triage_step1.py

## Part D Step 2: Retrieval Index
Status: PASS (user-run; actual output reviewed; no rerun performed).
Command: & $py scripts\partD_build_index.py
Backend: sentence-transformers/all-MiniLM-L6-v2, CPU, cached local model. Corpus=18; maximum raw/indexed lengths=130/142; chunk counts=18/18; chunk_size=300; overlap=0.
Document embeddings=(18, 384); query embedding=(384,); maximum unit-norm deviation=1.192e-07. ChromaDB cosine collection reopened with count=18.
Refund metadata filter=RF. Results: ZPOL-RF-02 similarity 0.74437565; ZPOL-RF-03 0.53361040; ZPOL-RF-01 0.51749235. NumPy dot-product verification passed; report contains full indexed text and distances.
Elapsed time=9.23 seconds. Validation=PASS.
Non-fatal warning originated from sentence-transformers==5.7.0 deprecated-argument handler: tokenizer_kwargs is renamed to processor_kwargs. Installed library was not modified or upgraded. See reports/partD_support_assistant.md.

## Part D Step 3: Retrieval Strategies and Measurement
Status: PASS for the user-run evaluation and recorded metrics; user confirmed the successful run used the project .venv.
Reported command: & $py scripts\partD_retrieval_evaluation_step3.py. The initial failed path attempt invoked the Codex runtime; the successful evaluation used the project .venv, as the user confirmed. For future reproducible runs use & .\.venv\Scripts\python.exe scripts\partD_retrieval_evaluation_step3.py.
Corpus=18; golden questions=16; CPU backends: sentence-transformers/all-MiniLM-L6-v2 and cached cross-encoder/ms-marco-MiniLM-L-6-v2. Runtime=10.64 seconds; validation PASS.
| Strategy | Hit@3 | MRR@10 | Misses |
|---|---:|---:|---:|
| Dense | 13/16 (0.812500) | 0.810417 | 0 |
| BM25 | 12/16 (0.750000) | 0.622396 | 3 |
| Hybrid RRF | 14/16 (0.875000) | 0.743924 | 0 |
| Cross-encoder reranking | 14/16 (0.875000) | 0.861979 | 0 |
Q5 and Q10 analyses are recorded in the Step 3 report. Token evidence is descriptive and not presented as causal.
Dense-score artifact: models/partD_dense_similarity_scores_step3.json (16 ordered questions, top-10 dense cosine scores each).
Proposed best retriever: cross-encoder reranking, pending user approval and personal interpretation.
Non-fatal tokenizer_kwargs deprecation came from the installed Sentence Transformers package; no library upgrade or modification.
