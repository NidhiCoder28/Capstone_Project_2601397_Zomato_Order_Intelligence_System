# Part E — Serving, MLOps, Monitoring and Responsible AI

## E1 — FastAPI and API testing

**Status: PASS — manual E1 validation reported successful by the user.** This work targets the active Desktop project identified in `PROJECT_STATE.md`. No artifact, model, threshold, security prompt, retrieval setting, output guard, or Part A–D result was changed.

The API schema is derived from `src.features.RAW_FEATURE_COLUMNS`, consumed by the saved first pipeline step `FunctionTransformer(build_features)`: `restaurant_id`, `order_ts`, `city`, `items`, `order_value_inr`, `distance_km`, `weather`, `payment_mode`, and `promo_used`. `items` is constrained to >=1; `weather` is restricted to `clear`, `rain`, or `heavy_rain`; unknown fields are rejected. Both saved pipeline frequency maps are compared at startup. The manual API checks compare them with training restaurant counts. Serving passes validated raw inputs directly to the saved pipelines.

FastAPI lifespan loads both joblib pipelines once and checks the feature-builder step and embedded training frequency map. The saved cancellation threshold remains 0.12. `/info` returns estimator names, artifact SHA-256 model versions, raw input and transformed feature lists, and the saved threshold. Cancellation risk uses the estimator positive class 1 and the saved threshold.

`/support/ask` preserves the sequence: Version 1 security check; conservative text-to-category rules and the existing Part D policy router; existing similarity threshold, retrieval and Qwen answer; output sanitization. Explicit self-harm intent receives the existing supportive referral. Explicit requests to create or perform violence, harassment or hate are blocked. Angry non-abusive customer messages route to a professional allow path. Rules are intentionally narrow and are not a general-purpose safety classifier; ambiguous or novel wording may be missed. The known V1 limitation remains: it refused all 16 golden support requests in the Part D integrated diagnostic. Unavailable support resources return the defined refusal with a separate `resource_failure` indicator.

An in-memory monitoring callback is available for E4; E1 does not write prediction logs. The manual checks cover policy routes and benign contexts, all six endpoint statuses, 422 validation, five-row saved-pipeline parity, pipeline startup structure, a security manipulation refusal, and the actual outcome for one legitimate support request.

**Execution evidence:** Manual E1 verification results are recorded below and in docs/verification_log.md; the assistant did not execute the checks.

From the repository root in PowerShell:

```powershell
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
$env:PYTHONPATH = (Get-Location).Path
& $py tests\api_checks.py
& $py -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The Uvicorn command is optional manual API use after the checks; no server was started.
### E1 manual execution evidence

The user reports manual execution of tests/api_checks.py completed with overall validation PASS. Results recorded from the supplied terminal output:

| Check | Actual result |
|---|---|
| Policy routing | 6/6 PASS |
| Benign-context checks | 4/4 PASS |
| Valid endpoints | Six valid endpoints returned HTTP 200 |
| Invalid items=0 | HTTP 422 |
| Five-row maximum ETA parity difference | 0 minutes |
| Five-row maximum cancellation-probability parity difference | 8.32667268469e-17 |
| Security manipulation | Refused |
| Legitimate support request | Refused; this is the known selected V1 security-classifier limitation |
| Startup pipeline/frequency-map checks | PASS |
| Overall validation | PASS |

The test code compares every cancellation flag with int(probability >= saved_threshold); because the supplied run reports overall PASS, that consistency assertion passed for the five tested rows. Lifespan initializes startup_pipeline_artifact_loads on the correct FastAPI application instance before loading artifacts and increments it only after each successful ETA/cancellation pipeline load. The existing assertion confirms exactly two loads per startup lifecycle; the startup/frequency-map checks passed.

The supplied output does not include PowerShell LASTEXITCODE, so the process exit code cannot be independently confirmed from the evidence provided. A nonfatal Transformers generation-configuration warning was observed; it did not prevent the reported checks from passing.

These results establish E1 API acceptance checks only. They do not establish production readiness: the selected V1 security classifier refused the legitimate support request, consistent with its documented false-positive limitation. No models or tests were run by the assistant.
## E2 — Packaging (1.5 marks)

**Status: PASS under the specification's permitted local Uvicorn alternative.** The required packaging files are present and were statically reviewed. No Docker image build or container execution is claimed.

| Acceptance item | Result |
|---|---|
| requirements.txt covers the pinned Part A–E dependency set | PASS by static review; existing pins retained |
| Python / installed dependency consistency | Python 3.12.16; pip check reported no broken requirements |
| CPU-only PyTorch in Docker | PASS by static review; Dockerfile installs torch 2.2.2+cpu before the remaining pinned requirements |
| Dockerfile order and serving command | PASS by static review; slim Python 3.12 base, workdir, requirements copied/installed before application, Uvicorn on 0.0.0.0:8000 |
| Ignore rules | PASS by static review; caches, virtual environments, Chroma, logs and secrets excluded; required models, data, prompts and reports are not excluded |
| Local runtime verification | PASS; supplied Uvicorn output shows application startup, GET /health returned HTTP 200, and orderly shutdown |
| Docker build/runtime | Not executed: Docker Desktop 29.10.1 was present with context desktop-linux, but its Linux engine was unavailable because WSL was not installed |

Docker was not built because starting the Linux engine would require WSL installation and additional system configuration, potentially including a restart. Local Uvicorn is explicitly permitted by the project requirement. No Docker downloads, WSL setup, package installation, or E1 retesting occurred.

Local runtime command reported:
```powershell
& $py -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The Dockerfile and ignore files are not excluded by the repository .gitignore and are eligible for a future commit under these project rules. Git status/index eligibility was not checked.

The container image excludes the local Chroma store and local model caches. Support retrieval/generation therefore requires those resources to be provisioned or mounted. Until available, the existing resource-failure handling returns a safe support refusal; this is not evidence of containerized support operation.
## E3 — Release Gates (2.5 marks)

**Status: PASS — both required manual runs are verified.** The normal run passed all three gates and exited 0. The deliberate-failure run detected the in-memory constant feature, reported the expected overall failure, and exited 1.

### Normal run

| Gate/check | Actual result | Required | Status |
|---|---:|---:|---|
| Raw model schema | 9 features; no missing schema fields | 9 features from RAW_FEATURE_COLUMNS | PASS |
| Cancellation labels | 9,568 rows; classes 0 and 1 | Both binary classes; no invalid/missing labels | PASS |
| Minority share | 0.065426 (6.54%) | At least 0.05 | PASS |
| ETA transformed training matrix | 9,568 × 29; 29 names/model inputs | Exactly 29 established features | PASS |
| Cancellation transformed training matrix | 9,568 × 29; 29 names/model inputs | Exactly 29 established features | PASS |
| Post-imputation missing/nonfinite inputs | 0 missing; all finite in both fitted pipelines | 0 missing; all finite | PASS |
| Constant model inputs | None in either pipeline | None | PASS |
| ETA test RMSE | 5.967334 minutes | <= 0.70 × baseline = 10.173997 minutes | PASS |
| Cancellation test average precision | 0.195787281 | >= 2 × test positive rate = 0.131271 | PASS |
| Cancellation probabilities | 2,392 × 2; finite; no NaNs | Valid finite probabilities | PASS |
| Output labels and ETA | Labels {0,1} at saved threshold 0.12; minimum ETA 23.478495 minutes | Binary labels; all ETAs > 0 | PASS |

Historical comparisons matched: recomputed ETA baseline RMSE 14.534280865 vs reported 14.534; ETA RMSE 5.967334423 vs reported 5.967; cancellation average precision 0.195787281 vs reported 0.195787. Differences are within published-rounding tolerances.

**Normal command:** ```powershell
& $py mlops\pipeline_gates.py
```
**Normal exit code:** 0. **Overall release gates:** PASS.

### Deliberate-failure run

The script changed only an in-memory copy of the training data: numeric model input items had 21 original unique values and was set to 1. Both saved preprocessing pipelines detected items as a constant transformed feature. The original CSV and model artifacts were not changed.

| Gate | Actual result |
|---|---|
| Data quality | FAIL as intended: constant feature items detected in ETA and cancellation matrices |
| Model | PASS; saved test metrics unchanged |
| Output | PASS; saved threshold and prediction outputs valid |
| Overall release gates | FAIL as intended |

**Command:** ```powershell
& $py mlops\pipeline_gates.py --simulate-failure
```
**Simulated-failure exit code:** 1. The nonzero exit confirms the release gate blocks the injected data-quality failure.

The 5% minority-share threshold is configurable because naturally rare events may legitimately occur below this rate, requiring a lower domain-appropriate threshold. Both valid binary classes remain mandatory. E3 metrics use the saved pipelines and fitted preprocessing; nothing was retrained or refit. No Part A–D artifacts or prior E1/E2 evidence were changed.
Additional verified E3 metrics: ETA RMSE reduction was 58.943036%; cancellation AP divided by held-out positive rate was approximately 2.983. All three historical comparisons matched. The simulated overall FAIL is successful negative-control behavior, not a release failure on original data; the normal original-data run passed.
## E4 — Structured Logging and Metrics (2 marks)

**Status: PASS — verified by the user-run manual simulation.** Command: `& $py scripts\partE_monitoring_step4.py`; printed exit code: **0**. The TestClient lifespan confirmed two saved predictive pipeline artifacts loaded once.

| Check | Actual result | Status |
|---|---:|---|
| ETA and cancellation requests | 100 each; 200/200 HTTP 200 | PASS |
| Request/error counters | 200 prediction requests; 0 errors | PASS |
| New JSONL records | 200 valid records with the six-field allow-list | PASS |
| Cancellation flagged-share gauge | 8/100 = 0.080000; independent calculation matched | PASS |
| Latency P50 | 12.859250 ms | PASS |
| Latency P95 | 14.172440 ms | PASS |
| Latency P99 | 16.644034 ms | PASS |
| Error probes | HTTP 422 validation + HTTP 500 inference; 2 requests, 2 errors, 2 records | PASS |
| Rolling-window eviction | 105 cancellation events retained latest 100; independently checked share 0.500000 | PASS |
| Prediction log Git exclusion | `logs/predictions.jsonl` is ignored | PASS |

The 200-request simulation used 100 complete eligible `data/test.csv` rows sampled with seed 42, once for each endpoint. Logs contain only `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms`; the model version is the saved artifact SHA-256. The latency clock is monotonic; monitoring counters and bounded windows are protected by a reentrant thread lock. Error probes used an isolated temporary monitoring state and did not alter the 200-request simulation.

ETA confidence is `null`: the project has no calibrated per-request ETA confidence measure. Cancellation confidence is the predicted positive-class probability, interpreted as estimated cancellation risk rather than calibrated certainty. RMSE or residual standard deviation is not used as per-request confidence. P99 highlights slow-tail requests that averages can hide; here it is 16.644034 ms versus P50 12.859250 ms.

The manual run printed 20 actual JSONL records in the verification log. These results verify the simulation and monitoring behavior; they do not establish production reliability or calibrated confidence.


## E5 — Drift Detection (2 marks)

**Status: PASS.** The user-run command `& $py scripts\partE_drift_detection_step5.py` completed with exit code 0 and overall validation PASS. No rerun was performed.

### Dataset provenance and warnings

Part A uses a deterministic custom split stratified on `cancelled`, with test fraction 0.20 and NumPy `RandomState(seed=42)`. It writes `data/train.csv` and `data/test.csv` before generating imputed copies. The current files have 9,568/2,392 rows, all IDs unique and no overlap. The pre-imputation files contain 195/44 missing weather values (239 total); imputed counterparts contain no missing weather.

The logged reference examples differ from the current split-specific values: train missing weather 195 vs 193; test missing weather 44 vs 46; test heavy_rain 181 vs 184. The combined missing-weather count remains 239. The runner emitted explicit warnings and used untouched current data. Exact cause of the reference-count discrepancy is unconfirmed. No historical hashes were available for comparison. Current train/test SHA-256 values were unchanged during execution: `d978abb41d0d52fada4fa8eadde7bc6c518dc391cf766c077ce9de2e666fa504` and `b3f2da37dc8922a4b93f6df3cf394449e87d044396dd9d93127a654fac8ef772`.

### Calculation conventions

Numeric PSI uses one frozen set of reference-train quantile bins reused in both comparisons; duplicate edges are removed, and `-inf`/`+inf` outer boundaries include values outside the reference range. Zero shares are replaced independently with `1e-4`; nonzero shares are unchanged and no renormalization is performed. Classification uses full-precision PSI: <0.1 No drift, 0.1–0.2 Monitor, >0.2 Significant drift. `promo_used` follows the required one-bin PSI=0 convention; KS is still calculated. Weather PSI retains the four categories `clear`, `rain`, `heavy_rain`, and `missing`; weather KS is N/A. `prep_time_min` and `rider_load` are included and marked **not a model feature** per the Part B leakage register.

### Reference train vs original test

| Feature | Model-feature status | Reference valid n | Comparison valid n | Bins/categories | KS statistic | KS p-value | PSI | Classification |
|---|---|---:|---:|---:|---:|---:|---:|---|
| items | model feature | 9568 | 2392 | 6 | 0.0159908027 | 0.7083090043 | 0.0023051081 | No drift |
| order_value_inr | model feature | 9568 | 2392 | 10 | 0.0177675585 | 0.5778495843 | 0.0038738757 | No drift |
| distance_km | model feature | 9191 | 2290 | 10 | 0.0158414416 | 0.7395496212 | 0.0038694740 | No drift |
| prep_time_min | not a model feature | 9268 | 2332 | 10 | 0.0127216169 | 0.9191010840 | 0.0066257236 | No drift |
| rider_load | not a model feature | 9276 | 2325 | 5 | 0.0105501537 | 0.9842079701 | 0.0015550047 | No drift |
| promo_used | model feature | 9568 | 2392 | 1 | 0.0060618729 | 0.9999997009 | 0.0000000000 | No drift |
| weather | model feature | 9568 | 2392 | 4 | N/A | N/A | 0.0005303315 | No drift |

Weather category counts/shares:

| Category | Train count | Train share | Test count | Test share |
|---|---:|---:|---:|---:|
| clear | 6589 | 0.6886496656 | 1647 | 0.6885451505 |
| rain | 2025 | 0.2116429766 | 520 | 0.2173913043 |
| heavy_rain | 759 | 0.0793269231 | 181 | 0.0756688963 |
| missing | 195 | 0.0203804348 | 44 | 0.0183946488 |

### Reference train vs shifted test

| Feature | Model-feature status | Reference valid n | Comparison valid n | Bins/categories | KS statistic | KS p-value | PSI | Classification |
|---|---|---:|---:|---:|---:|---:|---|
| items | model feature | 9568 | 2392 | 6 | 0.0159908027 | 0.7083090043 | 0.0023051081 | No drift |
| order_value_inr | model feature | 9568 | 2392 | 10 | 0.0177675585 | 0.5778495843 | 0.0038738757 | No drift |
| distance_km | model feature | 9191 | 2290 | 10 | 0.6226268435 | 0.0000000000 | 4.9109686754 | Significant drift |
| prep_time_min | not a model feature | 9268 | 2332 | 10 | 0.0127216169 | 0.9191010840 | 0.0066257236 | No drift |
| rider_load | not a model feature | 9276 | 2325 | 5 | 0.0105501537 | 0.9842079701 | 0.0015550047 | No drift |
| promo_used | model feature | 9568 | 2392 | 1 | 0.0060618729 | 0.9999997009 | 0.0000000000 | No drift |
| weather | model feature | 9568 | 2392 | 4 | N/A | N/A | 0.2317890591 | Significant drift |

The shifted distance KS p-value printed as `0.0000000000` at ten decimal places. This is the displayed precision (and may reflect numerical underflow); it is not evidence that the mathematical probability is exactly zero.

Weather category counts/shares:

| Category | Train count | Train share | Shifted count | Shifted share |
|---|---:|---:|---:|---:|
| clear | 6589 | 0.6886496656 | 1361 | 0.5689799331 |
| rain | 2025 | 0.2116429766 | 400 | 0.1672240803 |
| heavy_rain | 759 | 0.0793269231 | 598 | 0.2500000000 |
| missing | 195 | 0.0203804348 | 33 | 0.0137959866 |

All five unchanged inputs (`items`, `order_value_inr`, `prep_time_min`, `rider_load`, `promo_used`) retained identical statistics across the original and shifted comparisons.

### Shift and acceptance evidence

The in-memory shift retained all 2,392 rows and their order; changed only `distance_km` and `weather`; increased every nonmissing distance by exactly 4 within tolerance; preserved all 181 original heavy_rain rows; and relabelled 417 eligible rows without replacement using seed 42. The 417 comprise 286 clear, 120 rain, and 11 missing-weather rows. Final heavy_rain was 598/2,392 = 25%. Original train/test hashes were unchanged during execution.

All logged acceptance checks passed: both tables contain all seven inputs; PSI is finite/nonnegative; promo uses one bin and PSI=0; the exact same reference bins were reused; no original PSI exceeds 0.2; shifted distance PSI exceeds 0.2; shifted heavy_rain share is 25%; leakage statuses match the register; and original source files remain unchanged. Exit code was 0.

### Approved retraining rule

When PSI exceeds 0.2 for a model feature in two consecutive monitoring windows, initiate a retraining review and confirm performance degradation using newly labelled, representative data before retraining or releasing a replacement model. Significant drift in leakage-excluded inputs such as `prep_time_min` and `rider_load` should trigger data-quality or operational investigation rather than automatic model retraining.

## E6 — Responsible AI (3 marks)

**Status: PASS based on the supplied successful manual computation and completed documentation.** No model was trained, no threshold was tuned, and no dataset, saved model, threshold, or API behavior was changed. The runner loaded the saved cancellation pipeline once for one held-out probability pass; ETA segment metrics were reused from the verified Part B report. The captured terminal output did not include a process exit code, so none is asserted here.

Manual command from the project root: `& $py scripts\partE_responsible_ai_step6.py`.

### Cancellation fairness audit

Metrics use the saved threshold 0.12; rates were calculated without rounding. Positive counts range from 21 to 45 per city.

| City | n | Actual + | Actual - | TP | FP | TN | FN | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 450 | 34 | 416 | 12 | 50 | 366 | 22 | 0.137778 | 0.352941 | 0.120192 | 0.193548 |
| Delhi | 471 | 21 | 450 | 8 | 35 | 415 | 13 | 0.091295 | 0.380952 | 0.077778 | 0.186047 |
| Hyderabad | 450 | 21 | 429 | 8 | 52 | 377 | 13 | 0.133333 | 0.380952 | 0.121212 | 0.133333 |
| Mumbai | 542 | 45 | 497 | 16 | 60 | 437 | 29 | 0.140221 | 0.355556 | 0.120724 | 0.210526 |
| Pune | 479 | 36 | 443 | 11 | 57 | 386 | 25 | 0.141962 | 0.305556 | 0.128668 | 0.161765 |

| Fairness measure | Actual result |
|---|---:|
| Demographic parity difference (selection-rate range) | 0.050667 |
| Equal-opportunity difference (TPR range) | 0.075397 |
| Selection ratio (minimum / maximum selection rate) | 0.643094; below 0.80 flag=True |
| Lowest / highest selection rate | Delhi 0.091295 / Pune 0.141962 |
| Lowest / highest TPR | Pune 0.305556 / Delhi 0.380952 |
| Actual positives per city | 21–45 |

These geographic disparities warrant investigation but do not establish discrimination, particularly because each city has only 21–45 positive examples. Approved mitigation is to monitor city-wise error rates on larger representative samples and use consistent, non-punitive, human-reviewed outreach rather than automatic adverse actions. The trade-off is added support workload and potentially slower intervention, without guaranteed elimination of statistical disparities. No model or threshold was changed to improve fairness metrics.

### Privacy classification and logging policy

The runner checked the actual schemas of six CSV files and two JSON files. All 38 observed column/key paths were classified; no record values were printed.

| File | Column / JSON path | Classification | Rationale |
|---|---|---|---|
| restaurants.csv | restaurant_id | direct identifier | Stable business-entity key permits linkage to restaurant records. |
| restaurants.csv | cuisine | non-identifying | Business attributes do not identify a person by themselves. |
| restaurants.csv | rating | non-identifying | Business attributes do not identify a person by themselves. |
| restaurants.csv | avg_prep_min | non-identifying | Business attributes do not identify a person by themselves. |
| restaurants.csv | price_tier | non-identifying | Business attributes do not identify a person by themselves. |
| customers.csv | customer_id | direct identifier | Persistent customer key directly links behavior to a customer profile. |
| customers.csv | city | quasi-identifier | Behavior/location attributes can distinguish or link a customer when combined. |
| customers.csv | monthly_orders | quasi-identifier | Behavior/location attributes can distinguish or link a customer when combined. |
| customers.csv | avg_order_value_inr | quasi-identifier | Behavior/location attributes can distinguish or link a customer when combined. |
| customers.csv | promo_share | quasi-identifier | Behavior/location attributes can distinguish or link a customer when combined. |
| customers.csv | late_night_share | quasi-identifier | Behavior/location attributes can distinguish or link a customer when combined. |
| orders.csv | order_id | direct identifier | Unique order key supports record linkage and can join other datasets. |
| orders.csv | customer_id | direct identifier | Stable customer or business keys enable cross-record linkage. |
| orders.csv | restaurant_id | direct identifier | Stable customer or business keys enable cross-record linkage. |
| orders.csv | order_ts | quasi-identifier | Order-level context/outcomes can narrow identity when combined with external or linked records. |
| orders.csv | city | quasi-identifier | Order-level context/outcomes can narrow identity when combined with external or linked records. |
| orders.csv | items | quasi-identifier | Order-level context/outcomes can narrow identity when combined with external or linked records. |
| orders.csv | order_value_inr | quasi-identifier | Order-level context/outcomes can narrow identity when combined with external or linked records. |
| orders.csv | distance_km | quasi-identifier | Order-level context/outcomes can narrow identity when combined with external or linked records. |
| orders.csv | prep_time_min | quasi-identifier | Order-level context/outcomes can narrow identity when combined with external or linked records. |
| orders.csv | rider_load | quasi-identifier | Order-level context/outcomes can narrow identity when combined with external or linked records. |
| orders.csv | weather | non-identifying | Low-cardinality transaction/context attributes are not identifying in isolation. |
| orders.csv | payment_mode | non-identifying | Low-cardinality transaction/context attributes are not identifying in isolation. |
| orders.csv | promo_used | non-identifying | Low-cardinality transaction/context attributes are not identifying in isolation. |
| orders.csv | delivery_time_min | quasi-identifier | Order-level context/outcomes can narrow identity when combined with external or linked records. |
| orders.csv | cancelled | quasi-identifier | Order-level context/outcomes can narrow identity when combined with external or linked records. |
| orders.csv | refund_issued | quasi-identifier | Order-level context/outcomes can narrow identity when combined with external or linked records. |
| anomaly_truth.csv | order_id | direct identifier | Links anomaly labels directly to an order record. |
| interactions.csv | user_id | direct identifier | Persistent user key links multiple preference records to one user. |
| interactions.csv | restaurant_id | direct identifier | Stable business-entity key permits linkage to restaurant records. |
| interactions.csv | rating | quasi-identifier | A preference value can contribute to linkage when combined with user/restaurant history. |
| tickets.csv | ticket_id | direct identifier | Unique support-case key supports linkage to a customer or case history. |
| tickets.csv | text | quasi-identifier | Free text can contain identifying details or personal information. |
| tickets.csv | category | non-identifying | Broad support category does not identify a person by itself. |
| help_center.json | $[].doc_id | direct identifier | Stable document key enables linkage to a policy record, not a person. |
| help_center.json | $[].text | quasi-identifier | Free text should be checked for accidentally embedded identifying or personal details. |
| golden_set.json | $[].expected_doc_id | direct identifier | Links an evaluation question to a specific policy document. |
| golden_set.json | $[].question | quasi-identifier | Free-text questions can contain identifying details when sourced from users. |

Business and policy-document identifiers identify entities or records, not necessarily individuals. Free-text fields can contain direct identifiers as well as quasi-identifiers. Removing identifiers alone does not guarantee anonymisation.

**Pseudonymisation** replaces identifying information with alternative identifiers while additional information may still permit re-identification. **Anonymisation** transforms data so people are no longer reasonably identifiable, including through reasonably available linkage information.

Approved policy: prediction logs store no customer, order, or other record identifiers, including pseudonymised identifiers. Retain only the existing E4 allow-list: timestamp, model_version, endpoint, prediction, confidence, and latency_ms. This reduces linkage and re-identification risk and supports aggregate monitoring, at the expense of individual-order debugging and traceability. The E4 implementation was not changed.

### Human-oversight bands and cost evidence

The approved policy is a proposal for human oversight only. The deployed binary classification threshold remains 0.12; no automatic cancellation, penalty, message, or call is implemented.

| Band | Probability | Orders | Expected per 1,000 | Cancelled | Not cancelled | Cancellation rate | Action | Current binary FN | Current binary FP | Existing error-cost contribution (INR) | Error cost per 1,000 (INR) | Intervention cost |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| Low risk | p < 0.12 | 2,083 | 870.819398 | 102 | 1,981 | 0.048968 | No action | 102 | 0 | 12,240 | 5,117.056856 | Not measured |
| Medium risk | 0.12 ≤ p < 0.20 | 190 | 79.431438 | 25 | 165 | 0.131579 | Proactive confirmation message | 0 | 165 | 2,475 | 1,034.698997 | Not measured |
| High risk | p ≥ 0.20 | 119 | 49.749164 | 30 | 89 | 0.252101 | Human support call | 0 | 89 | 1,335 | 558.110368 | Not measured |
| **Total** | — | **2,392** | **1,000.000000** | **157** | **2,235** | — | — | **102** | **254** | **16,050** | **6,709.866221** | **Not measured** |

The 0.12 boundary is the minimum-cost threshold selected from Part B training out-of-fold probabilities: INR 6,043.582776 per 1,000. The 0.20 boundary is an evaluated training-OOF cost-sweep candidate. Increasing the boundary from 0.12 to 0.20 reduced FP from 1,015 to 356 (64.93%) and increased FN from 355 to 486. This supports a more selective escalation boundary for resource-intensive human review; it does not prove 0.20 is the optimal intervention threshold. Test outcomes above describe band composition only; test labels did not choose the boundaries.

The INR 16,050 total and INR 6,709.866221 per 1,000 are existing binary classification-error costs at threshold 0.12 (FN INR 120; FP INR 15), not the cost of the proposed interventions. Confirmation messages and calls have unmeasured operational costs. Intervention effectiveness, savings and ROI are unknown.

### Computational checks and limitations

All nine checks printed PASS:

1. Saved threshold equals Stage 2 threshold 0.12.
2. Overall confusion counts match Part B: TN=1,981, FP=254, FN=102, TP=55.
3. Average precision matches Part B: 0.19578728111694055.
4. Five-city rows reconcile to the full 2,392-order test set.
5. Privacy classification covers all 38 actual schema paths.
6. E4 logging allow-list excludes customer/order identifiers.
7. Three oversight bands partition all 2,392 test orders.
8. Expected band volumes sum to 1,000 per 1,000 orders.
9. Saved model, threshold and source-data hashes are unchanged.

Other held-out cancellation metrics: accuracy=0.851171, precision=0.177994, recall=0.350318. The selected model missed 102 cancellations and flagged 254 non-cancellations at 0.12. City counts, test size and small positive counts limit fairness conclusions. No causal intervention evaluation or production-calibration evidence is available.

Existing Part D limitations remain: the selected V1 security classifier blocked 7/10 benign fixture messages and the integrated diagnostic refused 16/16 golden requests; judge/human comparison MAE was 1.25 with 7/8 ratings within one point. These support-assistant limitations are not repaired by this E6 audit. The project is not claimed production-ready.
### E7 follow-up audit — 2026-12-15 IST

E4–E6 acceptance remains PASS from the recorded manual evidence; no computations were repeated. All 51 README artifact references exist. The follow-up found nine previously tracked Python bytecode files despite the ignore rule. Their working-tree copies were removed; the deletions are **unstaged** and must be included in the manual cleanup commit. No prediction logs, secrets or temporary files were found at the checked tracked paths. Empty `.gitkeep` placeholders are not generated logs or Chroma data.

At the December 15 follow-up, E7 documentation and hygiene review were complete subject to committing the deletions and deliverables. At that point, 8 total commits included 4 qualifying messages on 4 dates. No staging, commit or push was performed by this audit.

### E7 submission audit — 2026-12-16 IST

Before these documentation edits, local and live GitHub main matched at `ab60398` and the working tree was clean. Main contained 10 commits on 10 calendar dates. Six messages met the five-word meaningful-message criterion across six dates. The brief requires 12 meaningful commits across at least eight dates, leaving six qualifying commits and two dates outstanding. E7 remains incomplete. No history was changed during this audit.

The brief lists `src/features.py` in its required layout. This project implements the feature module as the `src/features/` package. Its initializer exports `build_features` and `RAW_FEATURE_COLUMNS` from `build_features.py`. A read-only import and saved-pipeline load confirmed that both pipelines' first `FunctionTransformer` references the exported function. The functional interface passes. The literal file path differs and may require clarification if the grader enforces the layout exactly. The package and saved models remain unchanged.

The E4–E6 runners, reports, model cards and verification evidence are tracked on main. The nine previously tracked bytecode files were removed in the committed cleanup. This audit changes Markdown only.
