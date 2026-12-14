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