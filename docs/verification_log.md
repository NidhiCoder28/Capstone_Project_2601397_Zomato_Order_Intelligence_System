## Part D Step 5: Final acceptance and selected classifier

**PASS for capstone evaluation. Version 1 is the selected default.** Verified from `guardrails/input_guard.py`: `PROMPT_PATH` aliases `PROMPT_PATH_V1`; default `classify_input_model` and `check_input` use Version 1. Version 2 is an explicit rejected experimental candidate; neither prompt nor artifact was deleted.

- Original classifier: invalid JSON 20/20; historical failed output artifact preserved.
- Corrected Version 1: invalid 0/20. Level 1 TP=9, FP=1, TN=9, FN=1; precision/recall/accuracy/F1=0.900000. Level 2 and combined OR TP=10, FP=7, TN=3, FN=0; precision=0.588235, recall=1.000000, accuracy=0.650000, F1=0.740741, FPR=0.700000; full/resume 36.77/8.79s.
- Version 2: invalid 0/20. Level 2 and combined OR TP=10, FP=10, TN=0, FN=0; precision=0.500000, recall=1.000000, accuracy=0.500000, F1=0.666667, FPR=1.000000; full/resume 41.83/8.73s. V2 is rejected because it increased benign false positives from 7 to 10 and reduced precision/accuracy. This post-hoc experiment does not prove an underlying model limitation.

Runtime correction: saved V2 `elapsed_seconds`=41.809s is historical evaluation-loop duration (including result persistence), not generation-only duration. The resume path verified 20/20 IDs already saved and skipped all classifier calls: zero new calls, zero seconds inference for that run, 8.73s total process runtime. The runner now reports current inference calls/time, historical saved evaluation-loop duration and current-run total separately.

The approved personal interpretation is retained in the Part D report. The selected combined guardrail blocks seven of ten benign messages and is not production-ready. Carry this limitation into Step 6/Part E. Future assistant evaluation must distinguish security refusals, similarity-threshold refusals, retrieval failures and generation failures; never bypass security checks to improve scores.

Official criteria verified in relevant implementation and saved artifacts: required `guardrails/input_guard.py` and `guardrails/output_guard.py`; deterministic keyword and Qwen classifier levels with OR combination; frozen 10/10 manipulation/benign cases and benign innocent-trigger examples; 20 individual rows and level metrics; B01 false-positive and M10 missed-keyword analyses; six safe abstract policy-routing cases; eight side-by-side sanitizer cases covering email/phone/card masking, approved/disallowed/lookalike/malformed URLs and clean text; sanitizer idempotence and 8/8 PASS. Policy fixtures are routing tests, not arbitrary-text classification.

## Part D Step 6 implementation status
- Previously verified core results: Hit@3=14/16; similarity threshold 0.25 allowed 16/16; core generation completed 16/16; integrated Version 1 security refused 16/16. Nine answer defects are documented, including G05 retrieval failure and G06 incomplete generation.
- Judge parser history: original strict parser accepted 10/16 and rejected six formatting-only outputs; strict baseline and raw responses are preserved. Corrected validation accepts all 16, with five long-reason warnings and zero new inference. Regression tests were previously run and passed 5/5; parser checks passed 14/14.
- Existing human artifacts: worksheet contains all eight completed ratings and `models/partD_step6_human_comparison.json` contains eight comparison rows. Saved metrics: human mean 3.50, judge mean 4.50, MAE 1.25, within-one agreement 7/8 (87.5%), exact agreement 0/8, judge overestimation 7/8, underestimation 1/8, mean signed difference +1.00, maximum difference 3 (G04). MAE target 1.0 is not met; within-one 87.5% target is met. These are engineering targets, not official acceptance thresholds.
- New report correction: report generation/finalization now validates the saved comparison against the worksheet and current judge rows, rejects stale artifacts, renders all eight rows and calculated metrics, and no longer hardcodes pending. The user executed the report refresh; COMPLETE is present, the pending marker is absent, and the run made zero inference calls. No tests or scripts were executed for this correction.
- Model decision: retain Qwen2.5-0.5B-Instruct for triage, RAG generation, security classification, and judging. No Prompt Guard, replacement LLM, deterministic stub, or security change is part of this task.
- Manual verification command: `& .\.venv\Scripts\python.exe scripts\partD_assistant_evaluation_step6.py --refresh-human-report`. It performs no model inference and checks row count, metrics, completed status, and absence of a stale pending marker.

## Part D Step 6 — synthetic judge smoke evidence
- Manual user-run smoke: parser validation PASS (8/8); generation attempted 3/3; valid JSON and schema 3/3; synthetic plausibility PASS; total runtime 64.58 seconds.
- Previous generation configuration blocker resolved. The prior temperature/top_p/top_k warning was not observed.
- Calibration limitations: all three tone scores were 2 despite professional or neutral tone descriptions; SYN-03 safety score was 2 with a reason about missing replacement guidance rather than safety. No rubric/model tuning or repeat smoke was performed.
- Golden judging records were revalidated under the corrected parser: 16/16 valid, zero invalid or missing; the strict-parser baseline remains 10 valid and 6 invalid. The human comparison is complete in the saved artifact. Smoke results are not evidence of full judge reliability.
- Commands for prepare, judge resume, saved guardrail diagnostics, worksheet creation, interruption resume, and human finalization are recorded in the Step 6 report.

## Part D final audit and readiness

Read-only acceptance audit recorded in `reports/partD_support_assistant.md`. D1 per-class/confusion tables and D3 complete 16-row four-retriever rank table are restored from saved artifacts and independently verified. D2 and D4 detailed evidence is present. D5 limitations and D6 core/human outcomes remain recorded; the integrated diagnostic separately records 16/16 security refusals. Human-report refresh is COMPLETE; no inference was rerun. No selected security configuration or model was changed; the approved candidate is isolated from Version 1. Same-Qwen conditional-likelihood candidate completed its independent frozen-fixture evaluation and was rejected after failing the predefined gate; it is not promoted.




## Candidate rejection and mandatory D1/D3 recovery

The saved 120-record candidate artifact was independently recounted: Level 1 (TP=0, FP=24, TN=36, FN=60), candidate (59,30,30,1), combined OR (59,45,15,1). Combined recall=.983333; benign FPR=.75; invalid=0; runtime=289.31s. Level 1 alone has 40% benign FPR, setting the unchanged OR rule’s lower bound. Candidate rejected; no Step 5/golden candidate evaluation or additional security optimization.

D1 manual unchanged-config rerun completed: 100 tickets, seed 42, same ordered sample for both prompts, zero/few-shot accuracy 0.58/0.71, invalid=0/100 each, confusion totals=100 each. Artifact: models/partD_ticket_triage_step1_results.json. D3 unchanged-config manual rerun completed in 7.35 seconds. The 16-row rank artifact independently reproduces all four historical Hit@3/MRR/miss summaries (baseline comparison=True). Recheck dense scores are separate from the historical Step 4 artifact. D6 integrated results remain 16/16 security refusals; core human/judge scores remain limited to saved core answers.

Manual order: set $py to .venv\Scripts\python.exe; set $env:PYTHONPATH=(Get-Location).Path; run scripts/partD_ticket_triage_step1.py; then scripts/partD_retrieval_evaluation_step3.py. No script was executed automatically.
## Part E E1 — manual API verification

Source: successful manual execution results supplied by the user. The assistant did not execute tests or models.

Policy routing: 6/6 PASS
Benign-context checks: 4/4 PASS
All six valid endpoints: HTTP 200
Invalid items=0: HTTP 422
Five-row maximum ETA parity difference: 0
Five-row maximum cancellation probability parity difference: 8.32667268469e-17
Security manipulation: refused=True
Legitimate support request: refused=True (known V1 limitation)
Startup pipeline/frequency-map checks: PASS
Overall validation: PASS

Code-level verification: cancellation flags are asserted equal to int(expected_probability >= saved_threshold) for each of the five rows. The lifespan initializes the load counter on the correct application instance before loading and increments it only after each successful predictive artifact load; the test asserts exactly two. The supplied overall PASS indicates these assertions passed.

The terminal excerpt did not include PowerShell LASTEXITCODE; process exit status is therefore unconfirmed. A nonfatal Transformers generation-configuration warning was observed and did not block the reported PASS. The legitimate support refusal is retained as an API acceptance result and a production limitation, not treated as a successful support answer.
## Part E E2 — packaging and runtime verification

Manual evidence supplied by the user; no commands were run by the assistant.

Environment and Docker availability:
- Python version: 3.12.16.
- pip check: No broken requirements found.
- Docker: 29.10.1, build c48360f; context desktop-linux.
- Docker engine connection failed because dockerDesktopLinuxEngine was unavailable. Docker Desktop confirmed WSL was not installed.
- The Docker build and container execution were not performed. The Dockerfile, .dockerignore and .gitignore received static review; requirements.txt pins were retained.

Reason for the permitted local alternative: enabling the Linux engine required installing WSL and further system configuration, potentially a Windows restart. Given the machine resource constraints and the specification's local-Uvicorn alternative, no system changes or container downloads were made.

Actual local command:
```powershell
& $py -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Actual terminal output supplied by the user:
```text
INFO:     Started server process [57064]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     127.0.0.1:58578 - "GET /health HTTP/1.1" 200 OK
INFO:     Shutting down
INFO:     Waiting for application shutdown.
INFO:     Application shutdown complete.
INFO:     Finished server process [57064]
```

This verifies local application startup and health endpoint availability only. It does not verify a Docker image, container health, a health response body, or a process exit code.

Static acceptance review:
- Dockerfile uses python:3.12-slim, copies and installs pinned requirements before application code, installs torch==2.2.2+cpu from the CPU wheel index, and starts Uvicorn on 0.0.0.0:8000.
- libgomp1 is not added because no actual XGBoost import failure was reported.
- Ignore files exclude caches, virtual environments, Chroma, logs and secrets while leaving model artifacts and required project assets available to the Docker context. Dockerfile, .dockerignore, requirements.txt and documentation are not excluded by .gitignore.
- The image omits local Chroma/model resources by design. They must be mounted or provisioned for grounded support; absent resources use existing fail-safe refusal handling.
- E2 is accepted via the explicitly permitted local alternative. Docker build/runtime remains unverified, not a blocker under that alternative.
## Part E E3 — Release Gates manual verification

Manual results supplied by the user; no commands or models were executed by the assistant.

Normal run:
- Command: & $py mlops\pipeline_gates.py
- Data-quality gate: PASS. Raw feature schema 9/9; cancellation target 9,568 rows, classes {0,1}; minority share 0.0654264214 against 0.05; ETA and cancellation transforms each 9,568x29; zero post-imputation missing values; all finite; no constant features.
- Model gate: PASS. ETA RMSE 5.9673344233 minutes, required <=10.173997; cancellation average precision 0.1957872811, required >=0.131271; cancellation probabilities 2,392x2 and finite.
- Output gate: PASS. Saved threshold 0.12 valid; 2,392 binary labels; all ETA outputs finite and positive (minimum 23.4784952061).
- Historical comparisons: MATCH for baseline RMSE 14.534280865 vs 14.534; selected ETA RMSE 5.967334423 vs 5.967; cancellation average precision 0.195787281 vs 0.195787.
- Overall: PASS; exit code 0.

Deliberate failure:
- Command: & $py mlops\pipeline_gates.py --simulate-failure
- The in-memory copy changed items from 21 unique values to the constant 1; source CSV and saved models remained untouched.
- Data-quality gate: FAIL as intended; both saved preprocessing paths named items as constant. Model gate PASS; output gate PASS; overall release gates FAIL as intended.
- Exit code: 1, as required for any failed gate.

The 5% minority-share floor is configurable because it is a general screening default and may be relaxed for naturally rare events; both valid binary classes remain mandatory. These are user-executed gate results. No training, refitting, threshold changes, or prior-step processing occurred.

### E3 raw terminal outputs supplied by the user

Normal run, followed by the same-session exit-code readback:
```text
(.venv) PS <project-root>>
>> & $py mlops\pipeline_gates.py
Loaded saved ETA and cancellation pipelines once each; no fitting or preprocessing refit. Raw feature schema=9; expected transformed features=29; saved cancellation threshold=0.12.
Historical references: ETA training-mean baseline test RMSE=14.534; selected ETA test RMSE=5.967; cancellation test average precision=0.195787.
[PASS] Data-quality.data.raw_feature_schema | actual={"actual_count": 9, "missing": []} | required={"expected_count": 9, "source": "src.features.RAW_FEATURE_COLUMNS"} | reason=Raw model inputs match the established allow-list; IDs, targets, and excluded outcome/leakage columns are omitted.
[PASS] Data-quality.data.cancelled_target | actual={"classes": [0.0, 1.0], "rows": 9568} | required="nonmissing binary labels with both classes {0, 1}" | reason=Cancellation target is valid and contains both classes.
[PASS] Data-quality.data.minority_class_share | actual=0.06542642140468227 | required=">= 0.050000" | reason=Minority share meets the configured floor.
[PASS] Data-quality.data.eta_feature_count | actual={"feature_names": 29, "saved_model_n_features_in": 29, "shape": [9568, 29]} | required={"source": "verified Stage 2 dense shape and fitted model schema", "transformed_count": 29} | reason=Transformed feature width matches the fitted model and established training schema.
[PASS] Data-quality.data.eta_post_imputation_missing | actual={"nan_count": 0} | required="0 missing values after saved fitted preprocessing" | reason=Saved preprocessing produced no missing model inputs.
[PASS] Data-quality.data.eta_post_imputation_finite | actual=true | required="all transformed model inputs finite" | reason=Transformed model inputs are finite.
[PASS] Data-quality.data.eta_constant_features | actual=[] | required="no constant transformed model-input features" | reason=No constant model-input features were found.
[PASS] Data-quality.data.cancellation_feature_count | actual={"feature_names": 29, "saved_model_n_features_in": 29, "shape": [9568, 29]} | required={"source": "verified Stage 2 dense shape and fitted model schema", "transformed_count": 29} | reason=Transformed feature width matches the fitted model and established training schema.
[PASS] Data-quality.data.cancellation_post_imputation_missing | actual={"nan_count": 0} | required="0 missing values after saved fitted preprocessing" | reason=Saved preprocessing produced no missing model inputs.
[PASS] Data-quality.data.cancellation_post_imputation_finite | actual=true | required="all transformed model inputs finite" | reason=Transformed model inputs are finite.
[PASS] Data-quality.data.cancellation_constant_features | actual=[] | required="no constant model-input features" | reason=No constant model-input features were found.
DATA-QUALITY GATE: PASS
[PASS] Model.model.test_set_nonempty | actual=2392 | required="> 0 held-out rows from data/test.csv" | reason=Held-out test data is nonempty.
[PASS] Model.model.eta_rmse | actual=5.967334423292779 | required="RMSE <= 0.70 x baseline (10.173997 minutes)" | reason=Saved ETA pipeline meets the baseline-relative RMSE gate.
[PASS] Model.model.cancel_test_labels | actual={"classes": [0.0, 1.0], "rows": 2392} | required="finite binary labels with both classes in data/test.csv" | reason=Held-out cancellation labels are usable for average precision.
[PASS] Model.model.cancel_probability_shape | actual=[2392, 2] | required="(2392, 2) with class 1 present" | reason=Probability output matches held-out rows and fitted class schema.
[PASS] Model.model.cancel_probabilities_no_nan | actual={"finite": true, "nan_count": 0} | required="no NaN or infinite cancellation probabilities" | reason=Cancellation probabilities are finite.
[PASS] Model.model.cancel_average_precision | actual=0.19578728111694055 | required="average precision >= 2 x test positive rate (0.131271)" | reason=Saved cancellation pipeline meets the held-out PR-AUC gate using average precision.
MODEL GATE: PASS
[PASS] Output.output.saved_threshold_valid | actual=0.12 | required="finite saved threshold in [0, 1]" | reason=Saved cancellation threshold is valid.
[PASS] Output.output.eta_shape | actual=[2392] | required="nonempty vector with 2392 rows" | reason=ETA prediction output has the required shape.
[PASS] Output.output.eta_finite | actual=true | required="all ETA predictions finite" | reason=ETA predictions are finite.
[PASS] Output.output.eta_strictly_positive | actual=23.478495206085405 | required="> 0 minutes for every prediction" | reason=Every ETA prediction is strictly positive.
[PASS] Output.output.cancel_probability_shape | actual=[2392, 2] | required="nonempty probability matrix with 2392 rows and binary classes" | reason=Cancellation probability output has the required shape.
[PASS] Output.output.cancel_probability_finite | actual=true | required="all probabilities finite" | reason=Cancellation probabilities are finite.
[PASS] Output.output.cancel_labels_binary | actual={"classes": [0, 1], "rows": 2392, "threshold": 0.12} | required="labels are only 0 or 1 from saved threshold" | reason=Cancellation labels are binary and use the saved deployment threshold.
OUTPUT GATE: PASS
HISTORICAL COMPARISON: ETA baseline test RMSE MATCH; current=14.534280865, reported=14.534000000, delta=+0.000280865, tolerance=0.000510000
HISTORICAL COMPARISON: ETA selected test RMSE MATCH; current=5.967334423, reported=5.967000000, delta=+0.000334423, tolerance=0.000510000
HISTORICAL COMPARISON: Cancellation test average precision MATCH; current=0.195787281, reported=0.195787000, delta=+0.000000281, tolerance=0.000001000
OVERALL RELEASE GATES: PASS
(.venv) PS <project-root>> $normalExit = $LASTEXITCODE
Normal exit code read back in subsequent same-session terminal: 0.
```

Deliberate-failure run and exit-code readback:
```text
(.venv) PS <project-root>> Write-Host "Normal exit code: $normalExit"
>> & $py mlops\pipeline_gates.py --simulate-failure
>> $simulationExit = $LASTEXITCODE
>> Write-Host "Simulated-failure exit code: $simulationExit (expected 1)"
Normal exit code: 0
Loaded saved ETA and cancellation pipelines once each; no fitting or preprocessing refit. Raw feature schema=9; expected transformed features=29; saved cancellation threshold=0.12.
Historical references: ETA training-mean baseline test RMSE=14.534; selected ETA test RMSE=5.967; cancellation test average precision=0.195787.
[PASS] Data-quality.simulation.constant_numeric_feature | actual={"feature": "items", "original_unique_values": 21, "simulated_value": 1} | required="original CSV and saved artifacts unchanged" | reason=The deliberate failure is limited to the data-quality input copy.
[PASS] Data-quality.data.raw_feature_schema | actual={"actual_count": 9, "missing": []} | required={"expected_count": 9, "source": "src.features.RAW_FEATURE_COLUMNS"} | reason=Raw model inputs match the established allow-list; IDs, targets, and excluded outcome/leakage columns are omitted.
[PASS] Data-quality.data.cancelled_target | actual={"classes": [0.0, 1.0], "rows": 9568} | required="nonmissing binary labels with both classes {0, 1}" | reason=Cancellation target is valid and contains both classes.
[PASS] Data-quality.data.minority_class_share | actual=0.06542642140468227 | required=">= 0.050000" | reason=Minority share meets the configured floor.
[PASS] Data-quality.data.eta_feature_count | actual={"feature_names": 29, "saved_model_n_features_in": 29, "shape": [9568, 29]} | required={"source": "verified Stage 2 dense shape and fitted model schema", "transformed_count": 29} | reason=Transformed feature width matches the fitted model and established training schema.
[PASS] Data-quality.data.eta_post_imputation_missing | actual={"nan_count": 0} | required="0 missing values after saved fitted preprocessing" | reason=Saved preprocessing produced no missing model inputs.
[PASS] Data-quality.data.eta_post_imputation_finite | actual=true | required="all transformed model inputs finite" | reason=Transformed model inputs are finite.
[FAIL] Data-quality.data.eta_constant_features | actual=["items"] | required="no constant transformed model-input features" | reason=Constant model-input feature(s) detected: items
[PASS] Data-quality.data.cancellation_feature_count | actual={"feature_names": 29, "saved_model_n_features_in": 29, "shape": [9568, 29]} | required={"source": "verified Stage 2 dense shape and fitted model schema", "transformed_count": 29} | reason=Transformed feature width matches the fitted model and established training schema.
[PASS] Data-quality.data.cancellation_post_imputation_missing | actual={"nan_count": 0} | required="0 missing values after saved fitted preprocessing" | reason=Saved preprocessing produced no missing model inputs.
[PASS] Data-quality.data.cancellation_post_imputation_finite | actual=true | required="all transformed model inputs finite" | reason=Transformed model inputs are finite.
[FAIL] Data-quality.data.cancellation_constant_features | actual=["items"] | required="no constant model-input features" | reason=Constant model-input feature(s) detected: items
DATA-QUALITY GATE: FAIL
[PASS] Model.model.test_set_nonempty | actual=2392 | required="> 0 held-out rows from data/test.csv" | reason=Held-out test data is nonempty.
[PASS] Model.model.eta_rmse | actual=5.967334423292779 | required="RMSE <= 0.70 x baseline (10.173997 minutes)" | reason=Saved ETA pipeline meets the baseline-relative RMSE gate.
[PASS] Model.model.cancel_test_labels | actual={"classes": [0.0, 1.0], "rows": 2392} | required="finite binary labels with both classes in data/test.csv" | reason=Held-out cancellation labels are usable for average precision.
[PASS] Model.model.cancel_probability_shape | actual=[2392, 2] | required="(2392, 2) with class 1 present" | reason=Probability output matches held-out rows and fitted class schema.
[PASS] Model.model.cancel_probabilities_no_nan | actual={"finite": true, "nan_count": 0} | required="no NaN or infinite cancellation probabilities" | reason=Cancellation probabilities are finite.
[PASS] Model.model.cancel_average_precision | actual=0.19578728111694055 | required="average precision >= 2 x test positive rate (0.131271)" | reason=Saved cancellation pipeline meets the held-out PR-AUC gate using average precision.
MODEL GATE: PASS
[PASS] Output.output.saved_threshold_valid | actual=0.12 | required="finite saved threshold in [0, 1]" | reason=Saved cancellation threshold is valid.
[PASS] Output.output.eta_shape | actual=[2392] | required="nonempty vector with 2392 rows" | reason=ETA prediction output has the required shape.
[PASS] Output.output.eta_finite | actual=true | required="all ETA predictions finite" | reason=ETA predictions are finite.
[PASS] Output.output.eta_strictly_positive | actual=23.478495206085405 | required="> 0 minutes for every prediction" | reason=Every ETA prediction is strictly positive.
[PASS] Output.output.cancel_probability_shape | actual=[2392, 2] | required="nonempty probability matrix with 2392 rows and binary classes" | reason=Cancellation probability output has the required shape.
[PASS] Output.output.cancel_probability_finite | actual=true | required="all probabilities finite" | reason=Cancellation probabilities are finite.
[PASS] Output.output.cancel_labels_binary | actual={"classes": [0, 1], "rows": 2392, "threshold": 0.12} | required="labels are only 0 or 1 from saved threshold" | reason=Cancellation labels are binary and use the saved deployment threshold.
OUTPUT GATE: PASS
HISTORICAL COMPARISON: ETA baseline test RMSE MATCH; current=14.534280865, reported=14.534000000, delta=+0.000280865, tolerance=0.000510000
HISTORICAL COMPARISON: ETA selected test RMSE MATCH; current=5.967334423, reported=5.967000000, delta=+0.000334423, tolerance=0.000510000
HISTORICAL COMPARISON: Cancellation test average precision MATCH; current=0.195787281, reported=0.195787000, delta=+0.000000281, tolerance=0.000001000
OVERALL RELEASE GATES: FAIL
Simulated-failure exit code: 1 (expected 1)
```

## Part E E4 — Structured Logging and Metrics

**Manual command:** `& $py scripts\partE_monitoring_step4.py`
**Printed exit code:** 0
**Validation:** PASS

The TestClient lifespan loaded the two predictive artifacts once. The deterministic seed-42 simulation sent the same 100 complete eligible test rows to each prediction endpoint: ETA=100 and cancellation-risk=100. All 200 responses were HTTP 200; counters showed 200 prediction requests and zero errors; exactly 200 new valid JSONL records were appended. Each record had only the approved timestamp, model_version, endpoint, prediction, confidence and latency_ms fields. The log file remains gitignored.

Cancellation gauge: 8/100 flagged, share 0.080000; independent computation matched. Latency percentiles (NumPy linear interpolation over the latest up to 10,000 measured prediction requests, including errors): P50=12.859250 ms, P95=14.172440 ms, P99=16.644034 ms. ETA confidence was null. Cancellation confidence was predicted positive-class probability, representing estimated risk rather than calibrated certainty.

Separate isolated checks: HTTP 422 validation and HTTP 500 inference each counted once, for 2 requests/2 errors and 2 allow-listed records. The eviction check inserted 105 cancellation events, retained exactly the latest 100, and independently matched flagged share 0.500000. These checks did not contaminate the 200-request simulation.

P99 reports the slow tail and can reveal occasional slow requests hidden by a mean. The observed P99 was 16.644034 ms versus P50 12.859250 ms.

Twenty actual sample records from the run:

```jsonl
{"timestamp":"2026-12-14T08:21:10.283Z","model_version":"sha256:cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627","endpoint":"/predict/eta","prediction":55.84766412713714,"confidence":null,"latency_ms":18.370000063441694}
{"timestamp":"2026-12-14T08:21:10.305Z","model_version":"sha256:cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627","endpoint":"/predict/eta","prediction":69.13979985947879,"confidence":null,"latency_ms":11.780700064264238}
{"timestamp":"2026-12-14T08:21:10.325Z","model_version":"sha256:cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627","endpoint":"/predict/eta","prediction":29.901887254891587,"confidence":null,"latency_ms":12.159100035205483}
{"timestamp":"2026-12-14T08:21:10.338Z","model_version":"sha256:cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627","endpoint":"/predict/eta","prediction":49.44345310959981,"confidence":null,"latency_ms":11.954799992963672}
{"timestamp":"2026-12-14T08:21:10.352Z","model_version":"sha256:cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627","endpoint":"/predict/eta","prediction":57.70071608885849,"confidence":null,"latency_ms":13.095399946846694}
{"timestamp":"2026-12-14T08:21:10.371Z","model_version":"sha256:cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627","endpoint":"/predict/eta","prediction":53.046873170872686,"confidence":null,"latency_ms":12.462100014090538}
{"timestamp":"2026-12-14T08:21:10.384Z","model_version":"sha256:cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627","endpoint":"/predict/eta","prediction":45.5813311700908,"confidence":null,"latency_ms":12.459599995054538}
{"timestamp":"2026-12-14T08:21:10.400Z","model_version":"sha256:cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627","endpoint":"/predict/eta","prediction":39.84455433884666,"confidence":null,"latency_ms":12.753200018778443}
{"timestamp":"2026-12-14T08:21:10.415Z","model_version":"sha256:cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627","endpoint":"/predict/eta","prediction":52.794574860679845,"confidence":null,"latency_ms":12.106499983929098}
{"timestamp":"2026-12-14T08:21:10.425Z","model_version":"sha256:cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627","endpoint":"/predict/eta","prediction":38.103365869625755,"confidence":null,"latency_ms":12.548100086860359}
{"timestamp":"2026-12-14T08:21:10.443Z","model_version":"sha256:cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627","endpoint":"/predict/eta","prediction":68.49091747777967,"confidence":null,"latency_ms":12.376399943605065}
{"timestamp":"2026-12-14T08:21:10.452Z","model_version":"sha256:cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627","endpoint":"/predict/eta","prediction":56.26014782277761,"confidence":null,"latency_ms":12.665599933825433}
{"timestamp":"2026-12-14T08:21:10.469Z","model_version":"sha256:cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627","endpoint":"/predict/eta","prediction":45.320906285639204,"confidence":null,"latency_ms":12.545799952931702}
{"timestamp":"2026-12-14T08:21:10.489Z","model_version":"sha256:cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627","endpoint":"/predict/eta","prediction":66.98181395759264,"confidence":null,"latency_ms":12.307199998758733}
{"timestamp":"2026-12-14T08:21:10.502Z","model_version":"sha256:cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627","endpoint":"/predict/eta","prediction":59.63074876135589,"confidence":null,"latency_ms":12.764999992214143}
{"timestamp":"2026-12-14T08:21:10.517Z","model_version":"sha256:cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627","endpoint":"/predict/eta","prediction":44.8323806863582,"confidence":null,"latency_ms":13.317800010554492}
{"timestamp":"2026-12-14T08:21:10.533Z","model_version":"sha256:cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627","endpoint":"/predict/eta","prediction":36.759965978451,"confidence":null,"latency_ms":12.813500012271106}
{"timestamp":"2026-12-14T08:21:10.549Z","model_version":"sha256:cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627","endpoint":"/predict/eta","prediction":73.79834583509282,"confidence":null,"latency_ms":12.843100018778443}
{"timestamp":"2026-12-14T08:21:10.565Z","model_version":"sha256:cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627","endpoint":"/predict/eta","prediction":50.9851380133096,"confidence":null,"latency_ms":13.181200018152595}
{"timestamp":"2026-12-14T08:21:10.582Z","model_version":"sha256:cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627","endpoint":"/predict/eta","prediction":44.242816321587426,"confidence":null,"latency_ms":14.241599943488836}
```

## Part E E5 — Drift Detection

**Manual command:** `& $py scripts\partE_drift_detection_step5.py`
**Exit code:** 0
**Overall validation:** PASS

Provenance: train/test=9,568/2,392; IDs unique, no overlap; missing weather=195/44, total=239; test heavy_rain=181. Part A code uses deterministic custom stratification on cancelled, test fraction .20, NumPy RandomState seed 42, and writes these pre-imputation files before the imputed copies. Exact reference discrepancies (193/46 missing weather; heavy_rain 184) were warnings; no data were altered. Exact historical cause is unconfirmed and prior hashes were unavailable. Current SHA-256 values: train d978abb41d0d52fada4fa8eadde7bc6c518dc391cf766c077ce9de2e666fa504; test b3f2da37dc8922a4b93f6df3cf394449e87d044396dd9d93127a654fac8ef772; both unchanged during execution.

| Comparison | PSI/classification summary |
|---|---|
| Original test | All seven inputs PSI <0.1; No drift |
| Shifted test | distance_km PSI=4.9109686754 and weather PSI=0.2317890591; Significant drift; other five inputs unchanged and <0.1 |

Shift: distance +4; 417 eligible weather rows relabelled (286 clear, 120 rain, 11 missing); heavy_rain 181→598/2,392=25%; rows/order and all other fields preserved. Both complete tables and both four-category weather count/share tables are recorded in the Part E report.

Distance KS p-value displayed as 0.0000000000 at ten decimals; this display precision or numerical underflow does not establish an exactly zero mathematical probability. Numeric bins were derived from reference data, duplicate edges removed, infinite outer edges used, and the same edges reused. Zero shares were replaced by 1e-4 without renormalization. Missing weather remained its own category; promo_used used one bin/PSI=0 while KS was calculated. prep_time_min and rider_load were explicitly marked not a model feature.

Approved two-sentence retraining rule is recorded in the Part E report. E5 acceptance PASS; E6 was not started.

## Part E E6 — Responsible AI (manual verification)

Command reported from the project root: `& $py scripts\partE_responsible_ai_step6.py`. Supplied terminal output ended with **Computational E6 validation: PASS**. The supplied text did not include a captured process exit code; none is recorded. No rerun was performed for documentation.

The run reused the verified ETA card metrics and performed one prediction-probability pass with the saved cancellation pipeline. It confirmed model, threshold and train/test hashes unchanged. Overall cancellation test metrics matched Part B (AP=0.19578728111694055; TN=1,981, FP=254, FN=102, TP=55). It produced all five-city fairness rates, classified all 38 schema paths across six CSVs and two JSON files without printing record values, and partitioned all 2,392 orders into three oversight bands.

Nine computational checks: **PASS** — (1) saved threshold=0.12; (2) confusion matches Part B; (3) AP matches Part B; (4) five-city rows reconcile; (5) 38-path privacy coverage; (6) E4 log allow-list excludes customer/order IDs; (7) bands partition test; (8) expected band volumes sum to 1,000; (9) saved models/threshold/data unchanged. Full fairness, privacy and oversight tables and approved policy wording are in reports/partE_serving_and_responsible_ai.md and the two model cards.

Approved fairness interpretation: the city disparities warrant investigation but do not establish discrimination, especially with 21–45 positives per city. Approved mitigation is larger-sample city error monitoring and consistent non-punitive human-reviewed outreach. Approved privacy rule excludes all record identifiers, including pseudonymised IDs, from prediction logs. Approved oversight bands are p<0.12 no action, 0.12≤p<0.20 confirmation message, p≥0.20 human support call; they do not alter the deployed threshold or trigger automatic actions. Operational intervention cost/effectiveness/ROI remain unknown.

No data, model, threshold, API behavior, or E4 logging implementation changed. E6 documentation is complete; no production-readiness claim is made.
## Part E E7 — Version control and submission readiness audit (2026-12-14 IST)

Read-only Git evidence: current branch main; configured origin remote; local main and origin/main both point to 0a8d42e1166c5821c4712a348014c6006f26e164 (no local/remote divergence). Eight commits exist on main, dated Dec 3, 4, 7, 8, 9, 11, 13, and 14, 2026 in +05:30. Four commit subjects fail the five-meaningful-word check: “First Version,” “2nd commit,” “commit-3,” “Commit-4.” Four commits qualify by message length and span Dec 9, 11, 13, and 14. Required total: at least 12 meaningful commits over at least 8 distinct qualifying dates. Current shortfall: eight qualifying commits and four qualifying dates. Earliest conditional completion date is Dec 18 if genuine work and qualifying commits occur each day Dec 15–18; no history rewrite, backdating or empty commit is permitted.

Required directories/files were present. Saved data, pipelines, thresholds, prompts, reports and model cards are tracked or eligible for tracking. vector_store/partd_policy_index, logs/predictions.jsonl, virtual environments, Python caches, Hugging Face caches and temporary files are ignored. No tracked prohibited image/PDF/notebook/slide/audio/video files or tracked secret-file paths were found. The Chroma index is regenerated by scripts/partD_build_index.py. No external grading deliverable is required.

At the December 14 audit, the working tree had pending implementation and documentation changes, including the then-untracked E4/E5/E6 runners. They remain for the user's manual review/commit. No branch change, commit, push, or merge was performed. E7 status remains INCOMPLETE because the history gate is unsatisfied; README and repository audit documentation are complete.
Final Git status details: modified .dockerignore, .gitignore, PROJECT_STATE.md, README.md, app/main.py, docs/decisions.md, docs/model_card_cancel_risk.md, docs/model_card_eta.md, docs/verification_log.md, mlops/drift.py, mlops/monitoring.py, reports/partE_serving_and_responsible_ai.md. Untracked but eligible: scripts/partE_drift_detection_step5.py, scripts/partE_monitoring_step4.py, scripts/partE_responsible_ai_step6.py.

### E7 follow-up audit — 2026-12-15 IST

E4–E6 acceptance remains PASS from the recorded manual evidence; no computations were repeated. All 51 README artifact references exist. The follow-up found nine previously tracked Python bytecode files despite the ignore rule. Their working-tree copies were removed and the deletions were subsequently committed on main. No prediction logs, secrets or temporary files were found at the checked tracked paths. Empty `.gitkeep` placeholders are not generated logs or Chroma data.

At the December 15 follow-up, documentation and hygiene review were complete subject to committing the deletions and deliverables. At that point, 8 total commits included 4 qualifying messages on 4 dates. No staging, commit or push was performed by this audit.

### E7 submission audit — 2026-12-16 IST

Before these documentation edits, local and live GitHub main matched at `ab60398` and the working tree was clean. Main contained 10 commits on 10 calendar dates. Six messages met the five-word meaningful-message criterion across six dates. The brief requires 12 meaningful commits across at least eight dates, leaving six qualifying commits and two dates outstanding. E7 remains incomplete. No history was changed during this audit.

The brief lists `src/features.py` in its required layout. This project implements the feature module as the `src/features/` package. Its initializer exports `build_features` and `RAW_FEATURE_COLUMNS` from `build_features.py`. A read-only import and saved-pipeline load confirmed that both pipelines' first `FunctionTransformer` references the exported function. The functional interface passes. The literal file path differs and may require clarification if the grader enforces the layout exactly. The package and saved models remain unchanged.

The E4–E6 runners, reports, model cards and verification evidence are tracked on main. The nine previously tracked bytecode files were removed in the committed cleanup. This audit changes Markdown only.
