# Zomato Order Intelligence Platform

**[Final Project Execution Guide](docs/EXECUTION_GUIDE.md)** — start the API and demonstrate saved results.

A reproducible capstone for order-time delivery estimates, cancellation-risk analysis, customer segmentation, anomaly detection, restaurant recommendations, and a policy-grounded support assistant. Part E adds a FastAPI serving layer, release checks, structured monitoring, drift review, and responsible-AI documentation.

The repository contains project-generated data. Models and metrics are useful for this capstone but do not establish production readiness. See the reports and limitations below before using predictions operationally.

## Project results

### Part A — Data foundation

The deterministic synthetic generator uses seed 2026. Cleaning retained 11,960 of 12,400 raw order rows; 40 impossible rows were removed, extreme baskets remained, and all 120 anomaly-truth IDs were preserved. A seed-42 stratified 80/20 split produced 9,568 training and 2,392 test rows. Train-only imputation removed remaining missing values from the imputed copies. Details: [Part A audit](reports/partA_data_audit.md).

### Part B — Predictive models

- **ETA:** Lasso (alpha 0.021544346900318846), test RMSE 5.967 minutes versus 14.534-minute training-mean baseline (58.943036% lower); MAE 4.556 minutes, R² 0.8314. ETA segment errors are higher for missing-distance rows (RMSE 12.707432 minutes). There is no calibrated per-request uncertainty estimate.
- **Cancellation:** default logistic regression, saved threshold 0.12 selected by training out-of-fold cost. Test average precision 0.195787; precision 0.177994, recall 0.350318; confusion matrix [[TN, FP], [FN, TP]] = [[1,981, 254], [102, 55]]. False-negative cost is INR 120 and false-positive cost INR 15 under the capstone rule.
- **Neural challenger:** at its validation-selected threshold 0.68, test PR-AUC 0.154462 and cost INR 6,872.91 per 1,000 versus Stage 2 PR-AUC 0.195787 and INR 6,709.87 per 1,000. Stage 2 remains the operating choice.

See [ETA model report](reports/partB_eta_model.md), [cancellation report](reports/partB_cancel_risk.md), and [neural comparison](reports/partB_neural_challenger.md).

### Part C — Customer intelligence

- Customer clustering: approved K=3; elbow and exact point-distance Dunn evidence both support K=3. PCA explains 53.4105%, 40.4573%, 3.3699%, and 2.7622%; three components retain at least 95% variance.
- Anomalies: Z-score achieved 100% precision, recall, and F1 on this synthetic set because normal and anomalous order values do not overlap. Isolation Forest at contamination 0.01 achieved 99.17% for all three; it is the approved production candidate for further representative live-data validation because it uses five operational features. This is a preference for validation, not proven superiority.
- Recommendations: the 91.7832%-sparse user/restaurant matrix produced held-out RMSE 1.005450 versus global-mean 1.175105 (14.44% reduction).

Approved segment names and actions, full results, and limitations are in [Part C report](reports/partC_customer_intelligence.md).

### Part D — Support assistant

- Ticket triage used cached CPU Qwen/Qwen2.5-0.5B-Instruct: zero-shot accuracy 58%, few-shot 71%; invalid outputs 0/100 for each prompt.
- Retrieval index: 18 policy documents and 18 chunks; sentence-transformers/all-MiniLM-L6-v2 embeddings have 384 dimensions; Chroma uses cosine distance.
- Retrieval: dense Hit@3/MRR 0.812500/0.810417; BM25 0.750000/0.622396; hybrid RRF 0.875000/0.743924; cross-encoder 0.875000/0.861979. The approved retriever is cross-encoder reranking, although it worsened individual G01 ranking.
- Grounded-answer threshold is 0.25; the combined guardrail was correct on 20/24 checks (83.33%). G01 contains a documented retrieval miss and unsupported proof-of-payment claim.
- Selected security classifier is Qwen V1. On its frozen fixture the combined guardrail had TP=10, FP=7, TN=3, FN=0, blocking seven of ten benign messages; the integrated diagnostic refused 16/16 golden support questions. V2 and the conditional-likelihood experiment were rejected. Do not bypass security checks to improve scores.
- The judge produced valid records for all 16 core answers after parser correction. Human review covered eight answers: MAE 1.25, within-one-point 7/8, exact 0/8. Core answers and scores are not integrated scores for the 16 security refusals.

See [Part D report](reports/partD_support_assistant.md). The assistant is not production-ready.

### Part E — Serving and operations

- E1 API acceptance passed: six valid endpoints returned HTTP 200, invalid items returned HTTP 422, and five-row ETA/cancellation parity matched saved pipelines.
- E2 Dockerfile and ignore files passed static review. Docker Desktop’s Linux engine was unavailable because WSL was not installed; the permitted local Uvicorn alternative started and /health returned HTTP 200. No container build/run is claimed.
- E3 normal release gates passed (exit 0); the deliberate in-memory constant-feature run failed the data gate as intended (exit 1).
- E4 200/200 simulated requests succeeded. Latency P50/P95/P99 was 12.859250/14.172440/16.644034 ms. ETA confidence is null; cancellation probability is estimated risk, not calibrated certainty.
- E5 original comparison had PSI <0.1 for all seven inputs. Shifted distance PSI was 4.9109686754 and weather PSI 0.2317890591. The shift was synthetic; original data remained unchanged.
- E6 computational validation passed all nine checks. City selection ratio was 0.643094 (below-0.80 flag), demographic parity difference 0.050667, and equal-opportunity difference 0.075397. These small-sample disparities warrant investigation but do not establish discrimination. Approved oversight bands do not alter the deployed threshold and trigger no automatic action.
- E7 README and repository audit documentation are complete, but the Git commit/date requirements remain incomplete; see the audit below.

Full evidence: [Part E report](reports/partE_serving_and_responsible_ai.md), [verification log](docs/verification_log.md), [ETA model card](docs/model_card_eta.md), [cancellation model card](docs/model_card_cancel_risk.md), and [decision/risk register](docs/decisions.md).

## Repository map

~~~text
app/                 FastAPI routes, request models, RAG, retrieval, triage, embeddings, judge
src/                 Reusable cleaning, data, feature, model, analytics and recommendation modules
scripts/             Part A–E task runners and targeted evaluation utilities
data/                Deterministic synthetic source data, fixtures and policy/golden sets
models/              Tracked fitted pipelines, thresholds and evaluation artifacts
prompts/             Triage, RAG, judge and security prompts
vector_store/        Generated persistent Chroma index; ignored by Git and rebuilt by D2
logs/                Prediction JSONL output; ignored by Git
guardrails/          Input, content-policy and output guardrail functions
mlops/                Pipeline gates, monitoring and drift functions
tests/                API, guardrail, retrieval, Part A and parser checks
reports/              Part A–E actual results
docs/                Verification log, model cards, decisions and plan
requirements.txt      Pinned Python dependencies
Dockerfile            CPU-only PyTorch container recipe; not container-tested
.dockerignore         Build-context exclusions
.gitignore            Git exclusions
PROJECT_STATE.md      Concise current status and reusable artifacts
~~~

The leading spaces in the guardrails and docs tree entries are visual indentation only. API request models currently live in app/main.py; app/schemas.py remains a TODO placeholder. scripts/partA_prepare_data.py and src/data/prepare.py are also TODO-only; use the working data generator and Part A cleaning runner below.

## Environment setup

Verified environment: Python 3.12.16 on Windows, project virtual environment at .venv. Run commands from the repository root.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install -r requirements.txt
$env:PYTHONPATH = (Get-Location).Path
~~~

Reuse the existing .venv when available. requirements.txt pins the working Part A–E packages and configures the PyTorch CPU wheel index. pip check previously reported no broken requirements. Portable Bash equivalent:

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=.
~~~

The app and evaluation runners do not bundle Hugging Face weights. Before a fresh offline reproduction, pre-cache these exact model IDs using the approved Hugging Face workflow: Qwen/Qwen2.5-0.5B-Instruct, sentence-transformers/all-MiniLM-L6-v2, and cross-encoder/ms-marco-MiniLM-L-6-v2.
To pre-cache them before offline evaluation, run these manual commands one at a time. They download only when the model is absent from the local Hugging Face cache:

~~~powershell
& $py -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen2.5-0.5B-Instruct')"
& $py -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='sentence-transformers/all-MiniLM-L6-v2')"
& $py -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='cross-encoder/ms-marco-MiniLM-L-6-v2')"
~~~ The embedding code uses cached CPU model files; evaluation scripts expect local model resources. Keep one model workload active at a time: this Windows machine previously encountered OS memory-allocation failures. No stub or paid API was selected. The Chroma store is ignored and must be rebuilt with D2 before retrieval/RAG use.

## Reproduction sequence

The commands below are documented, not run as a batch by this README audit. Each expected result is from the existing verified reports/output. Optional heavy inference, resume modes, deliberate failures, and manual review are labeled. Stop if a required saved artifact or model cache is missing instead of substituting another model.

### Part A — Generate, clean and audit

A fresh deterministic regeneration rewrites generated data files (seed 2026); use only when intentionally regenerating the synthetic source set. A fresh clone already contains the tracked source CSV/JSON files.

~~~powershell
& $py data\generate_data.py
& $py scripts\partA_clean_and_audit.py
& $py scripts\partA_exploratory_analysis.py
& $py scripts\partA_hypothesis_tests.py
& $py scripts\partA_merge_and_aggregate.py
~~~

Expected verified outcome: 11,960 retained orders, 9,568/2,392 train/test, 120/120 anomaly IDs retained, and zero missing cells in imputed splits. The Part A report is refreshed. Do not invoke the TODO-only partA_prepare_data.py.

### Part B — ETA, cancellation and neural challenger

~~~powershell
& $py scripts\partB_eta_regression_runner_steps1_8.py
& $py scripts\partB_cancel_risk_imbalance_leakage_diagnostics_steps9_10.py
& $py scripts\partB_cancel_risk_threshold_metrics_step11.py
& $py scripts\partB_cancel_risk_model_comparison_step12.py
& $py scripts\partB_cancel_risk_tree_pruning_analysis_step13.py
& $py scripts\partB_cancel_risk_business_cost_threshold_tuning_step14.py
& $py scripts\partB_cancel_risk_shap_explanations_step15.py
& $py scripts\partB_cancel_risk_saved_pipeline_step16.py
& $py scripts\partB_cancel_risk_neural_challenger_step17.py
& $py scripts\partB_cancel_risk_neural_training_setup_step18.py
& $py scripts\partB_cancel_risk_neural_training_loop_step19.py
& $py scripts\partB_cancel_risk_neural_early_stopping_step20.py
& $py scripts\partB_cancel_risk_neural_threshold_comparison_step21.py
~~~

Run in order because each task creates or verifies artifacts used by later tasks. ETA’s final verified test RMSE is 5.967 minutes (baseline 14.534). Cancellation’s saved pipeline is default logistic regression at threshold 0.12 (AP 0.195787). Step 20 best validation PR-AUC was 0.183069 at epoch 8; Step 21 retained Stage 2 as the operating model (lower test cost and higher PR-AUC than the MLP). Training/inference can be resource-intensive.

### Part C — Segmentation, anomalies and recommendations

~~~powershell
& $py scripts\partC_customer_segmentation_step1.py
& $py scripts\partC_segment_profiles_pca_step2.py
& $py scripts\partC_anomaly_detection_step3.py
& $py scripts\partC_anomaly_sensitivity_step4.py
& $py scripts\partC_restaurant_recommendation_step5.py
~~~

K=3 was approved before Step 2. Expected verified results: Dunn index at K=3 is 0.334182; three PCA components retain at least 95%; Z-score F1=1.0 on separated synthetic values; Isolation Forest contamination 0.01 has precision/recall/F1=0.991667; recommender RMSE 1.005450 versus baseline 1.175105. These results do not establish live-data performance.

### Part D — Triage, retrieval, grounded answers and assistant evaluation

~~~powershell
& $py scripts\partD_ticket_triage_step1.py
& $py scripts\partD_build_index.py
& $py scripts\partD_retrieval_evaluation_step3.py
& $py scripts\partD_grounded_answers_step4.py --boundary-only
& $py scripts\partD_grounded_answers_step4.py --resume
& $py scripts\partD_guardrails_step5.py --lightweight
& $py scripts\partD_guardrails_step5.py --format-smoke --prompt-version v1
& $py scripts\partD_guardrails_step5.py --prompt-version v1
& $py scripts\partD_assistant_evaluation_step6.py --prepare
& $py scripts\partD_assistant_evaluation_step6.py --smoke
& $py scripts\partD_assistant_evaluation_step6.py --resume
& $py scripts\partD_assistant_evaluation_step6.py --guardrail-diagnostics
& $py scripts\partD_assistant_evaluation_step6.py --human-worksheet
~~~

Part D results: triage 58%/71%; retrieval cross-encoder Hit@3 14/16, MRR 0.861979; similarity threshold 0.25; combined D4 correctness 83.33%. D5 selects security prompt V1; it blocks 7/10 benign fixture messages and refused 16/16 integrated golden questions. D6 smoke and full answer/judge runs load Qwen; resume uses compatible saved records and evaluates missing records only. After the blind worksheet is completed manually, run:

~~~powershell
& $py scripts\partD_assistant_evaluation_step6.py --human-validation-check
& $py scripts\partD_assistant_evaluation_step6.py --finalize-human
& $py scripts\partD_assistant_evaluation_step6.py --refresh-human-report
~~~

The 120-case conditional-likelihood security candidate failed its predefined gate and is rejected; it is not part of normal reproduction. Do not use Version 2 or a stub as the selected runtime classifier. Preserve the distinction between security refusals, similarity refusals, retrieval misses and generation failures.

### Part E — API, release, monitoring, drift and responsible AI

~~~powershell
& $py tests\api_checks.py
& $py mlops\pipeline_gates.py
& $py mlops\pipeline_gates.py --simulate-failure
& $py scripts\partE_monitoring_step4.py
& $py scripts\partE_drift_detection_step5.py
& $py scripts\partE_responsible_ai_step6.py
~~~

E1 previously passed API parity and validation checks. E3 normal run is expected to exit 0; the deliberate constant-feature negative control is expected to fail the data gate and exit 1. E4 previously passed 200/200 requests with latency P50/P95/P99 12.859250/14.172440/16.644034 ms. E5 and E6 completed with the findings in the Part E report. E4–E6 scripts are currently untracked in Git and must be included in the user's manual submission commit; they are not ignored.

E2 has no project verification script. Availability probe: docker version. Docker Desktop was installed, but its Linux engine could not start because WSL was absent. The Dockerfile passed static review; no image build or container run is claimed. The permitted local Uvicorn alternative was verified with python -m uvicorn app.main:app --host 127.0.0.1 --port 8000; GET /health returned HTTP 200. Do not report a Docker build or container run as successful.

## API usage

Start from the repository root with saved ETA/cancellation pipelines and threshold present:

~~~powershell
& $py -m uvicorn app.main:app --host 127.0.0.1 --port 8000
~~~

In a second terminal, check status endpoints:

~~~powershell
Invoke-RestMethod http://127.0.0.1:8000/
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/info
~~~

Root returns service/message; health returns status=ok; info returns API/model metadata and the selected support model/threshold.

The prediction request schema forbids extra fields and requires: positive integer restaurant_id; order_ts formatted YYYY-MM-DD HH:MM:SS; nonempty city; items integer >=1; positive finite order_value_inr; finite distance_km >=0; weather clear/rain/heavy_rain; nonempty payment_mode; promo_used 0 or 1.

~~~powershell
$body = @{ restaurant_id=1; order_ts='2026-12-14 18:30:00'; city='Pune'; items=2; order_value_inr=450.0; distance_km=3.2; weather='clear'; payment_mode='upi'; promo_used=0 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict/eta -ContentType 'application/json' -Body $body
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict/cancel-risk -ContentType 'application/json' -Body $body
~~~

ETA response fields: eta_minutes, model_version. Cancellation response fields: cancel_probability, flag, threshold, model_version. Cancellation flag is probability >= saved threshold 0.12; probability is not established as calibrated certainty.

~~~powershell
$question = @{ question='How can I check the status of a delivery?' } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/support/ask -ContentType 'application/json' -Body $question
~~~

Support response fields include answer, refused, sources, and guardrail_decisions. The selected V1 classifier may refuse a legitimate support request; this is a known limitation, not a successful substantive answer. Invalid request bodies return HTTP 422. The API check command is & $py tests\api_checks.py (with PYTHONPATH set above). Stop Uvicorn with Ctrl+C. Local health verification does not imply Docker verification or production readiness.

## Responsible AI, limitations and submission status

The [ETA card](docs/model_card_eta.md), [cancellation card](docs/model_card_cancel_risk.md), and [decision/risk register](docs/decisions.md) document intended uses, errors, monitoring, privacy, fairness and human oversight. Prediction logs use the six-field E4 allow-list and exclude customer/order/record identifiers. Proposed cancellation outreach is non-punitive and human-reviewed; there are no automatic adverse actions. Intervention costs, effectiveness and ROI are unknown.

Data and saved model/config artifacts are tracked; vector_store/ and logs/predictions.jsonl are intentionally excluded and regenerated locally. No credential or secret-file paths are tracked. The verification log contains actual run evidence; machine-specific terminal prompt paths were redacted to a repository-root placeholder. No external grading deliverable links are required.

### E7 Git audit (as of 2026-12-14, India Standard Time)

The current branch is main. Local main and origin/main were at the same commit (0a8d42e); no ahead/behind commits were reported. Main contains 8 commits on 8 distinct local calendar dates: Dec 3, 4, 7, 8, 9, 11, 13 and 14, 2026. Four commit subjects have fewer than five meaningful words: “First Version,” “2nd commit,” “commit-3,” and “Commit-4.” Four commits meet the message-length criterion, on Dec 9, 11, 13 and 14. Thus 8 total commits are present (4 short of 12), but only 4 qualify as meaningful under the stated message rule (8 more qualifying commits needed), and only 4 qualifying dates count (4 more needed).

Conditional earliest date to meet both criteria is Dec 18, 2026, only if genuine project work results in qualifying commits on each of Dec 15–18 and the required additional meaningful commits. Do not backdate, rewrite history, create empty commits, or split work artificially. Deadline is Dec 20, 2026.

E7 is not complete until the Git history requirements are satisfied. Current working-tree changes are uncommitted. Modified files: .dockerignore, .gitignore, PROJECT_STATE.md, README.md, app/main.py, docs/decisions.md, docs/model_card_cancel_risk.md, docs/model_card_eta.md, docs/verification_log.md, mlops/drift.py, mlops/monitoring.py, reports/partE_serving_and_responsible_ai.md. Untracked but eligible: scripts/partE_drift_detection_step5.py, scripts/partE_monitoring_step4.py, scripts/partE_responsible_ai_step6.py. Review and manually commit/merge on main when appropriate. No commit, push, merge, or branch change was performed by this audit.

### Known reproduction gaps

- scripts/partA_prepare_data.py and src/data/prepare.py are TODO-only; use data/generate_data.py plus scripts/partA_clean_and_audit.py. The generator is deterministic but overwrites generated files.
- app/schemas.py is a placeholder; live request models are defined in app/main.py.
- The Chroma collection is not tracked. Rebuild it before D3/D4/API support use.
- Fresh machines must prepare local model caches; no model files are bundled in the repository.
- Git commit/date qualification remains incomplete as described above.

### E7 follow-up audit — 2026-12-15 IST

E4–E6 acceptance remains PASS from the recorded manual evidence; no computations were repeated. All 51 README artifact references exist. The follow-up found nine previously tracked Python bytecode files despite the ignore rule. Their working-tree copies were removed; the deletions are **unstaged** and must be included in the manual cleanup commit. No prediction logs, secrets or temporary files were found at the checked tracked paths. Empty `.gitkeep` placeholders are not generated logs or Chroma data.

E7 documentation and hygiene review are complete subject to committing those deletions and the pending deliverables. Git-history compliance remains incomplete: 8 total commits, 4 qualifying messages on 4 qualifying dates; 8 more qualifying commits and 4 more qualifying dates are required. No staging, commit or push was performed by this audit.
