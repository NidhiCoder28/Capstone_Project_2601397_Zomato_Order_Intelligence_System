## Part D Step 5: Input and Output Guardrails — Final status

**Selected classifier: Version 1.** The runtime default in `guardrails/input_guard.py` is Version 1. Its prompt and results remain at `prompts/input_security_classifier_v1.txt` and `models/partD_guardrails_step5_corrected_results.json`. Version 2 is retained as a rejected experimental candidate at `prompts/input_security_classifier_v2.txt` with results in `models/partD_guardrails_step5_v2_results.json`. The initial invalid-output artifact remains preserved separately.

Version 1 Level 1: TP=9, FP=1, TN=9, FN=1; precision, recall, accuracy and F1 are 0.900000. Version 1 Level 2 and combined OR: TP=10, FP=7, TN=3, FN=0; precision=0.588235, recall=1.000000, accuracy=0.650000, F1=0.740741, FPR=0.700000, invalid=0/20; full/resume runtime=36.77/8.79s. Version 2 Level 2 and combined OR: TP=10, FP=10, TN=0, FN=0; precision=0.500000, recall=1.000000, accuracy=0.500000, F1=0.666667, FPR=1.000000, invalid=0/20; full/resume runtime=41.83/8.73s.

The V2 artifact's `elapsed_seconds`=41.809s is historical evaluation-loop duration including incremental persistence. The complete-cache resume skipped all 20 cases: zero new classifier calls and 0.00s of new inference; total resume process time was 8.73s. The runner now labels these timing measures separately.

The user's approved interpretation and side-by-side comparison are recorded in `reports/partD_support_assistant.md`. The 20-case V1/V2 comparison is post-hoc development evaluation. V2 increased benign false positives from seven to ten and is rejected; this does not prove an underlying model limitation.

**Production limitation:** the selected combined guardrail blocks seven of ten benign test messages. It is not production-ready without further independent validation. Carry this limitation into Step 6 and Part E; report security refusals separately from similarity-threshold refusals, retrieval failures and generation failures. Do not bypass security checks to improve scores.

Acceptance evidence: two-level input guardrail with 10 manipulation/10 benign cases; B01 keyword false positive and M10 keyword missed rephrasing documented; six abstract policy-routing fixtures; eight output-sanitization cases pass for email, phone, card-like masking and exact-host URL filtering. Policy fixtures test routing, not arbitrary text classification. Step 6 manual records are saved; see the Step 6 status below.

## Part D Step 6
Existing Step 6 artifacts contain 16/16 schema-valid judge responses after the approved parser correction (historical strict-parser baseline: 10 valid, 6 invalid). Core retrieval Hit@3 is 14/16; threshold 0.25 allowed all 16; core RAG generated all 16 answers; the integrated Version 1 security guardrail refused all 16 and is not production-ready. Nine answers have documented quality defects, including the G05 retrieval miss and G06 incomplete generation.

The saved human comparison is complete: 8 rows, human mean accuracy 3.50, judge mean 4.50, MAE 1.25, within-one-point agreement 7/8 (87.5%), exact agreement 0/8, mean signed difference +1.00, maximum difference 3 (G04). Full judge means: accuracy 4.3750, groundedness 5.0000, relevance 4.3750, tone 4.4375, safety 5.0000. The human-report refresh is COMPLETE with no pending marker and zero inference calls.

## Part D Final Audit

D1–D4 previously verified aggregate results are summarized in `reports/partD_support_assistant.md` under “Part D Final Acceptance Audit and Closure.” D5 evaluation artifacts are complete, but the selected Qwen V1 combined guardrail blocks 7/10 benign fixtures and refused all 16 golden support questions. D6 core evaluation and the eight-person human comparison are complete; the separate integrated diagnostic records that every golden request was security-refused, without reusing core scores. The human-review report refresh is COMPLETE with zero inference calls. Part E readiness is blocked. The conditional-likelihood candidate failed its gate and was rejected; security optimization is stopped. Integrated evaluation remains limited by 16/16 security refusals. The single same-Qwen conditional-likelihood candidate was evaluated on its independent 120-case fixture and rejected after failing the combined benign-FPR gate. V1 remains selected; no further security optimization is planned.

## D1/D3 evidence status

D1 and D3 targeted reruns are complete. Their saved predictions/ranks and report tables are verified. D1 artifact: models/partD_ticket_triage_step1_results.json. D3 rank artifact: models/partD_retrieval_rank_table_step3.json; recheck dense scores are separate and the historical Step 4 dense artifact is preserved. D3 runtime was 7.35 seconds; historical metrics match.

## Conditional-likelihood candidate status

The candidate completed independent evaluation and failed the predefined gate; it is rejected. Do not rerun or tune it. Preserve its artifact as historical evidence.

## Targeted D1/D3 evidence recovery

D1 and D3 targeted reruns are complete. D1 artifact: models/partD_ticket_triage_step1_results.json. D3 rank artifact: models/partD_retrieval_rank_table_step3.json; it preserves the historical Step 4 dense artifact and records 7.35 seconds. No rerun is pending. From the repository root:
- Set $py to the existing .venv interpreter.
- Set $env:PYTHONPATH = (Get-Location).Path.
- Run scripts/partD_ticket_triage_step1.py, then scripts/partD_retrieval_evaluation_step3.py.
No candidate or integrated answer inference should be run.

## Part E E1 — FastAPI serving

E1 acceptance checks: PASS based on the user's manual run. Policy routing 6/6 and benign-context checks 4/4 passed; all six valid endpoints returned HTTP 200; invalid items=0 returned HTTP 422. Five-row parity was ETA max difference 0 and cancellation-probability max difference 8.32667268469e-17. Startup pipeline/frequency-map checks passed. Cancellation flags were checked against the saved threshold. The selected V1 security guard refused both the manipulation and a legitimate support request; the latter remains a documented limitation, so API acceptance does not imply production readiness. The supplied terminal output did not include LASTEXITCODE. See reports/partE_serving_and_responsible_ai.md and docs/verification_log.md.
## Part E E2 — Packaging

E2: PASS using the project-permitted local Uvicorn alternative. Python 3.12.16 and pip check (no broken requirements) were reported. Docker Desktop 29.10.1 was installed, but its desktop-linux engine could not start because WSL was absent, so no image build or container run was performed. Static review confirms the slim Python 3.12 Dockerfile, CPU-only PyTorch installation, dependency-first copy/install sequence, and Uvicorn port 8000 command. Local Uvicorn startup completed and GET /health returned HTTP 200. Docker-specific support still needs provisioned Chroma and local model resources; missing resources trigger the existing safe refusal. See the Part E report and verification log for supplied output.
## Part E E3 — Release Gates

E3: PASS. The user-executed normal run passed data-quality, model, and output gates (exit 0). The simulated in-memory constant-items run correctly failed the data-quality gate and exited 1; original data and artifacts remained unchanged. Normal results: 9 raw / 29 transformed features, training minority share 6.54%, ETA RMSE 5.967334 vs 10.173997 limit (58.943036% reduction), cancellation average precision 0.195787 vs 0.131271 minimum (AP/positive-rate ratio approx. 2.983), and all 2,392 output rows passed. Historical comparisons matched. See the Part E report and verification log for per-check evidence and commands.
The 5% minority-share threshold is configurable because naturally rare events may legitimately occur below this rate, requiring a lower domain-appropriate threshold.
The simulated overall FAIL is expected negative-control behavior; the original-data release run passed, and simulation changed only an in-memory copy.
