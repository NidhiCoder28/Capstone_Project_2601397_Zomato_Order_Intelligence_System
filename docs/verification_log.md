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
(.venv) PS C:\Users\vikas\OneDrive\Desktop\Capstone-Project---2601397--Zomato-Order-Intelligence-System>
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
(.venv) PS C:\Users\vikas\OneDrive\Desktop\Capstone-Project---2601397--Zomato-Order-Intelligence-System> $normalExit = $LASTEXITCODE
Normal exit code read back in subsequent same-session terminal: 0.
```

Deliberate-failure run and exit-code readback:
```text
(.venv) PS C:\Users\vikas\OneDrive\Desktop\Capstone-Project---2601397--Zomato-Order-Intelligence-System> Write-Host "Normal exit code: $normalExit"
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
