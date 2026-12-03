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
   python -m scripts.partB_train_models
   ```
   Expected summary: `Part B model artifacts and evaluation reports saved.`
4. Run segmentation, anomaly detection, and recommendation (Part C):
   ```bash
   python -m scripts.partC_analytics
   ```
   Expected summary: `Part C reports saved.`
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
   The API exposes `/`, `/health`, `/info`, `/predict/eta`, `/predict/cancel-risk`, and `/support/ask`. Use valid Pydantic request bodies; see `app/` for schemas.
10. Build and run the container when Docker is available:
    ```bash
    docker build -t zomato-order-intelligence .
    docker run --rm -p 8000:8000 zomato-order-intelligence
    ```

The Part A–E summaries below the generator are acceptance targets until their scripts are implemented and run. The generator output above is from the successful run recorded in `docs/verification_log.md`. Put commands, actual outputs, parity results, gate outcomes, monitoring samples, and any Docker/model fallback details in `docs/verification_log.md`.

## Project schedule

The brief defines a 20-day sprint from **1 December 2026 to 20 December 2026**: Parts A (days 1–3), B (days 4–11), C (days 12–13), D (days 14–17), E (days 18–19), and a fresh-clone reproduction run on day 20. See [`docs/plan.md`](docs/plan.md) for tasks, checkpoints, and completion criteria.

## Responsible use and integrity

This is an educational synthetic-data exercise. Document assumptions, leakage prevention, model limitations, class imbalance, fairness results, privacy choices, and human oversight. Do not put personal data, secrets, or raw request bodies in prediction logs. AI assistance is permitted by the brief, but submitted work and analysis must be understood and explained by the project author.
