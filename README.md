# Zomato Order Intelligence Platform

A reproducible, production-minded capstone for a **fictional food-delivery platform**. This repository is intended to build an end-to-end order intelligence system from the synthetic data generator in `data/generate_data.py`. It is not affiliated with Zomato and uses no real Zomato data, policy, or systems.

## Project goals

The system will provide:

- A cleaned, audited dataset and reproducible train/test split.
- Delivery-time (ETA) regression and cancellation-risk classification, including a neural-network challenger and cost-based threshold selection.
- Customer segmentation, anomaly detection, and an item-based restaurant recommender.
- A support-ticket triage and policy-answer assistant with retrieval, input/output guardrails, and evaluation.
- A FastAPI service, Docker packaging, release gates, monitoring, drift checks, fairness analysis, privacy review, model cards, and verification logs.

All work is organized as one repository and should be completed in Parts A–E in order. Detailed acceptance criteria and grading instructions are in the supplied capstone brief; this README summarizes the intended project and workflow.

## Data and scope

Run `python data/generate_data.py` from the repository root. The supplied generator creates six CSV and two JSON source files. Part A must document cleaning and leakage decisions before later parts consume its split. Never treat the synthetic policies as actual company policies.

### Data dictionary

#### `orders.csv` (raw, deliberately dirty)

| Column | Meaning |
|---|---|
| `order_id` | Unique order identifier. |
| `customer_id` | Customer key that joins to `customers.csv`. |
| `restaurant_id` | Restaurant key that joins to `restaurants.csv`. |
| `order_ts` | Order timestamp stored in either `YYYY-MM-DD HH:MM` or `DD/MM/YYYY HH:MM` format. |
| `city` | City with inconsistent capitalization, whitespace, and the `Bangalore` spelling variant. |
| `items` | Number of items in the basket; deliberately includes impossible zero values and injected anomaly baskets. |
| `order_value_inr` | Basket value in Indian rupees; some values are text such as `INR 1,240`. |
| `distance_km` | Restaurant-to-customer distance in kilometres; includes missing and negative values. |
| `prep_time_min` | Kitchen preparation time in minutes; includes missing values. |
| `rider_load` | Number of orders already assigned to the rider; includes missing values. |
| `weather` | `clear`, `rain`, `heavy_rain`, or the text value `NA` for missing weather. |
| `payment_mode` | Payment type: UPI, card, cash on delivery, or wallet. |
| `promo_used` | Whether a promotion was used (`0` or `1`). |
| `delivery_time_min` | Delivery duration in minutes; Part B Stage 1 regression target. |
| `cancelled` | Cancellation label (`0` or `1`); Part B Stage 2 classification target. |
| `refund_issued` | Post-outcome refund indicator; leaky and must not be used as a prediction feature. |

#### Generated source files

| File | Description |
|---|---|
| `orders.csv` | 12,400 deliberately dirty order rows, with delivery-time and cancellation targets. |
| `restaurants.csv` | 240 restaurants with cuisine, rating, average preparation time, and price tier. |
| `customers.csv` | 1,800 customers with city and monthly-order, order-value, promotion, and late-night features. |
| `anomaly_truth.csv` | The 120 order IDs whose baskets were injected as anomalies for Part C evaluation. |
| `interactions.csv` | A separate user–restaurant rating panel for the Part C recommender; its user IDs are not customer IDs. |
| `tickets.csv` | 600 support tickets with text and one of six categories. |
| `help_center.json` | 18 synthetic policy documents, each with a document ID and policy text. |
| `golden_set.json` | 16 support-policy questions paired with their expected document IDs. |

#### Additional and derived data files

- `oos_questions.json`: Eight near-domain and far-domain questions used to evaluate out-of-scope refusals in Part D.
- `train.csv` and `test.csv`: The cleaned, reproducible Part A split shared by Part B models; created during Part A implementation.
- `train_imputed.csv` and `test_imputed.csv`: Imputed split outputs required by the brief; created during Part A implementation.
- `generate_data.py`: The unchanged generator that creates the eight source files listed above.
## Repository layout

```text
.
├── app/                         # FastAPI application and request schemas
├── data/
│   ├── generate_data.py         # Supplied synthetic data generator
│   ├── *.csv, *.json            # Generated inputs and derived datasets
│   └── train.csv, test.csv      # Part A split
├── docs/                        # Verification log, model cards, decisions
├── reports/                     # Part A–E analysis and results
├── guardrails/                  # Input, content, and output safety checks
├── mlops/                       # Release gates, metrics, and drift checks
├── models/                      # Saved pipelines, thresholds, and artifacts
├── prompts/                     # Assistant and judge prompts
├── scripts/                     # Reproducible part runners and index builder
├── src/                         # Reusable data, features, model, and retrieval code
├── tests/                       # Plain-Python verification checks
├── .dockerignore
├── .gitignore
├── Dockerfile
├── README.md
└── requirements.txt
```

Generated outputs, saved models and logs should follow the brief's commit rules. Keep local Chroma persistence and prediction logs out of version control as specified in `.gitignore`; provide scripts that can rebuild them.

## Environment

- Python 3.11 or 3.12.
- Install pinned dependencies from `requirements.txt`.
- PyTorch should use its CPU wheel to avoid pulling CUDA libraries on a CPU-only setup. On a slim Linux image, install `libgomp1` only if importing XGBoost requires it. On macOS, XGBoost may require the free OpenMP runtime (`libomp`).
- Part D should use a small local open-source model and local embeddings when the machine allows. The brief permits a deterministic LLM stub, TF-IDF retrieval stand-in, or unchanged rerank result when the specified local model/download is unavailable; document the choice here when made.
- No API keys or paid model services are required.

This is a target dependency set, not a claim that the current workspace has been installed or tested. Record any platform-specific stack adjustment here when implementation begins.

## Reproduction

Run commands from the repository root, using `PYTHONPATH=.` for project modules. The following is the intended end-to-end order; scripts and results are added as the corresponding parts are implemented. Each command should print a concise success/result summary, and the exact observed one-line output should be recorded here and in `docs/verification_log.md`.

1. Generate the deterministic raw data:
   ```bash
   python data/generate_data.py
   ```
   Observed output:

```text
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
```
2. Clean, audit, and split the orders (Part A):
   ```bash
   python -m scripts.partA_prepare_data
   ```
   Expected summary: `Part A data checks passed.`
3. Train and evaluate ETA, cancellation, and neural challenger models (Part B):
   ```bash
   python scripts/partB_eta_regression_runner_steps1_8.py
   ```
   Expected summary: `Part B model artifacts and evaluation reports saved.`
4. Run segmentation, anomaly detection, and recommendation (Part C):
   ```bash
   python -m scripts.partC_analytics
   ```
   Expected summary: `Part C reports saved.`
   Part C Task 1 customer segmentation (manual VS Code execution):
       Command: & $py scripts\partC_customer_segmentation_step1.py
   Result: PASS; 1,800 customers; six finite K/WCSS/exact-Dunn rows; elbow K=3; highest Dunn K=3 (0.334182); user-approved K=3. The Joblib core-count warning was non-fatal.
   Step 2 handoff: use approved K=3, the same four standardized features in the documented order, and reusable functions in scripts\partC_customer_segmentation_step1.py. Personal justification will be supplied by the user.
5. Build the persisted support retrieval index (Part D):
   ```bash
   python -m scripts.partD_build_index
   ```
   Expected summary: `Part D index checks passed.`
6. Evaluate the support assistant and guardrails:
   ```bash
   python -m scripts.partD_evaluate
   ```
   Expected summary: `Part D evaluation reports saved.`
7. Run release gates and responsible-AI checks (Part E):
   ```bash
   PYTHONPATH=. python -m mlops.pipeline_gates
   PYTHONPATH=. python -m scripts.partE_checks
   ```
   Expected summaries: `All release gates passed.` and `Part E checks completed.`
8. Verify API behavior and training/serving parity:
   ```bash
   PYTHONPATH=. python tests/api_checks.py
   ```
   Expected summary: `API checks passed.`
9. Start the service locally:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
      The current minimal API exposes / and /health so the service can start and report its status. The planned API endpoints are /info, /predict/eta, /predict/cancel-risk, and /support/ask; implement these as the corresponding project parts are completed. See app/ for request schemas.
10. Build and run the container when Docker is available:
    ```bash
    docker build -t zomato-order-intelligence .
    docker run --rm -p 8000:8000 zomato-order-intelligence
    ```

The Part A–E summaries below the generator are acceptance targets until their scripts are implemented and run. The generator output above is from the successful run recorded in `docs/verification_log.md`. Put commands, actual outputs, parity results, gate outcomes, monitoring samples, and any Docker/model fallback details in `docs/verification_log.md`.

### Part C Task 2: Segment profiles and PCA
Manual VS Code execution: PASS (user-confirmed).
Command: `& $py scripts\partC_segment_profiles_pca_step2.py`
Approved K=3 reused; 1,800 customers across three nonempty segments. PCA ratios: 0.534105, 0.404573, 0.033699, 0.027622; three components retain at least 95%. See `reports/partC_customer_intelligence.md` for actual profiles, approved names/actions, PC centroid coordinates, and PCA limitation.
Non-fatal warning reported: `UserWarning: X has feature names, but StandardScaler was fitted without feature names`. Personal K=3 justification remains for the user.
### Part C Step 3: Order anomaly detection
Manual VS Code execution: PASS (user-confirmed; numerical results verified and accepted).
Command: & $py scripts\partC_anomaly_detection_step3.py
The combined cleaned pre-imputation train/test data contained 11,960 unique orders. Required numeric features were median-imputed using the combined data. Z-score flagged 120 (TP=120; precision/recall/F1=1.000000); IQR flagged 156 (TP=120; precision=0.769231, recall=1.000000, F1=0.869565); Isolation Forest flagged 120 (TP=119; precision/recall/F1=0.991667). Truth labels were used only for evaluation. See reports/partC_customer_intelligence.md for the complete confusion counts and method settings. Deployment recommendation is deferred until Step 4.
### Part C Step 4: Anomaly sensitivity and deployment recommendation
Manual VS Code execution: PASS (user-confirmed; numerical results verified).
| Contamination | Flagged | TP | FP | FN | TN | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|| 0.005 | 60 | 60 | 0 | 60 | 11840 | 1.000000 | 0.500000 | 0.666667 |
| 0.01 | 120 | 119 | 1 | 1 | 11839 | 0.991667 | 0.991667 | 0.991667 |
| 0.02 | 240 | 120 | 120 | 0 | 11720 | 0.500000 | 1.000000 | 0.666667 |
Step 3 Z-score remains unchanged at F1=1.000000. Part A order_value_inr skewness was 11.179683. The accepted recommendation below treats Isolation Forest at 0.01 as a reasoned preference requiring validation on representative live data, not as proven superiority.
Z-score achieved 100% precision, recall and F1; Isolation Forest at 0.01 achieved 99.17% for all three. I prefer Isolation Forest’s five-feature view (item quantity, order value, distance, preparation time and rider load) for flagging unusual basket or delivery conditions even at ordinary order values; Z-score uses order value alone. Part A reports strong positive order-value skew (11.179683). Extreme values risk masking anomalies: mean/SD rise from normal-only 758.641/432.479 to 1,019.228/2,721.371. Z-score is perfect here because normal max is 2,738 and anomaly minimum is 14,264, with no overlap. At 0.005 IF misses 60; at 0.02 it yields 120 false positives. At 0.01 it has one false positive and one miss. My production preference is reasoned, not proven; validate on representative live data.

### Part C Step 5: Item-based collaborative filtering
Manual VS Code execution: user-confirmed successful; numerical results verified.
Full matrix: 2,996 users × 80 restaurants; 19,694 ratings; sparsity 91.7832%.
Same 20% held-out ratings, seed 42: global-mean RMSE 1.175105; item-based RMSE 1.005450; relative reduction 14.44%. Fallbacks: user mean 573, global mean 10.
Top five restaurant IDs: user 1: 71, 58, 56, 46, 6; user 2: 42, 68, 10, 8, 59; user 3: 1, 11, 12, 13, 14 (each predicted 4.000000). Full predicted ratings are in reports/partC_customer_intelligence.md.
Approved sparsity-based interpretation:The matrix is 91.7832% sparse (8.2168% observed). On the same held-out ratings, item-based collaborative filtering RMSE was 1.005450 versus 1.175105 for the global-mean baseline, a 14.44% reduction. This supports the item-based predictor on this split despite sparse observations; it is evidence from a synthetic rating panel, not proof of live performance.


### Part D Step 1: Prompt-engineered ticket triage
Manual execution: PASS (user-confirmed). Qwen/Qwen2.5-0.5B-Instruct ran from cached local files on CPU with float32 and greedy decoding. Smoke test passed; zero-shot accuracy was 0.5800 (58/100), few-shot accuracy 0.7100 (71/100), and invalid outputs were 0/100 for both. Six few-shot examples had zero text overlap with the seed-42 evaluation sample; validation passed. See reports/partD_support_assistant.md for per-class metrics and confusion matrices.
Interpretation: Few-shot examples raised overall accuracy by 13 percentage points without producing invalid outputs. They improved results for account, delivery_delay, payment_failure and wrong_item, while food_quality and refund recall declined, so the overall gain came with class-level tradeoffs.
Post-run compatibility cleanup: deprecated torch_dtype replaced with dtype; greedy generation now uses neutral sampling settings. One-ticket smoke test of these compatibility edits is pending.
Command: & $py scripts\partD_ticket_triage_step1.py

### Part D Step 2: Retrieval Index
Manual execution: PASS (user-run); elapsed time 9.23 seconds. Runner: scripts/partD_build_index.py.
Backend: sentence-transformers/all-MiniLM-L6-v2 on CPU from cached local files. Corpus: 18 policies; maximum raw/indexed lengths 130/142; raw/indexed chunk counts 18/18 with chunk_size=300 and chunk_overlap=0.
Embeddings: documents (18, 384), query (384,); maximum unit-norm deviation 1.192e-07. ChromaDB cosine index reopened with 18 records.
Refund filter category RF returned ZPOL-RF-02 (similarity 0.74437565), ZPOL-RF-03 (0.53361040), and ZPOL-RF-01 (0.51749235). Full query output and distances are in reports/partD_support_assistant.md.
Non-fatal warning: sentence-transformers==5.7.0 reported tokenizer_kwargs renamed to processor_kwargs; the installed library was not modified or upgraded.
Command: & $py scripts\partD_build_index.py

### Part D Step 3: Retrieval Strategies and Measurement
Manual execution: PASS; reported runtime 10.64 seconds. Corpus=18; golden questions=16.
| Strategy | Hit@3 | MRR@10 | Misses |
|---|---:|---:|---:|
| Dense | 13/16 (0.812500) | 0.810417 | 0 |
| BM25 | 12/16 (0.750000) | 0.622396 | 3 |
| Hybrid RRF | 14/16 (0.875000) | 0.743924 | 0 |
| Cross-encoder reranking | 14/16 (0.875000) | 0.861979 | 0 |
Q5 and Q10 failure analyses and full ranks are in reports/partD_support_assistant.md. Proposed Step 4 retriever: cross-encoder, pending user approval and personal interpretation.
Dense top-10 cosine scores for all 16 questions: models/partD_dense_similarity_scores_step3.json.
The report records a non-fatal Sentence Transformers tokenizer_kwargs deprecation warning. The command entered was & $py scripts\partD_retrieval_evaluation_step3.py; the successful run used the project .venv, as the user confirmed; the earlier Codex runtime invocation was the failed path attempt. Use the explicit project interpreter for future runs: & .\.venv\Scripts\python.exe scripts\partD_retrieval_evaluation_step3.py.
