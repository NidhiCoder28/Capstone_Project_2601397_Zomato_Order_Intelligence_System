

## Part D Step 5: Input and Output Guardrails
- Status: PASS for capstone; Version 1 is the selected default security classifier. Version 2 is retained as a rejected post-hoc experiment. Both corrected versions had 0/20 invalid outputs; the original classifier invalidated 20/20.
- Runtime default verified in `guardrails/input_guard.py`: `PROMPT_PATH = PROMPT_PATH_V1`; `classify_input_model` defaults to Version 1; `check_input` uses that default. Version 2 is only passed explicitly by the evaluation runner.
- Version 1 Level 1: TP=9, FP=1, TN=9, FN=1; precision/recall/accuracy/F1=0.900000. Level 2 and combined OR: TP=10, FP=7, TN=3, FN=0; precision=0.588235, recall=1.000000, accuracy=0.650000, F1=0.740741, FPR=0.700000. Full/resume runtime: 36.77/8.79 s.
- Version 2 Level 2 and combined OR: TP=10, FP=10, TN=0, FN=0; precision=0.500000, recall=1.000000, accuracy=0.500000, F1=0.666667, FPR=1.000000. Full/resume runtime: 41.83/8.73 s. Both versions had 0/20 invalid outputs. V2 increased benign false positives from 7 to 10; experiment does not prove an underlying model limitation.
- Timing: V2 artifact `elapsed_seconds`=41.809 s is historical classifier evaluation-loop duration including incremental persistence, not generation-only. The complete-cache resume skipped 20/20 IDs: zero new classifier calls, 0.00 s new inference, user-reported total process time 8.73 s.
- Approved interpretation is in `reports/partD_support_assistant.md`. The combined selected guardrail incorrectly blocks 7/10 benign messages and is not production-ready. Carry forward to Step 6 and Part E; distinguish security refusals, similarity-threshold refusals, retrieval failures, and generation failures. Do not bypass security checks to improve scores.
- Acceptance evidence: two-level guardrail, 10 manipulation/10 benign fixtures, individual decision table, B01 keyword false positive, M10 keyword miss; six abstract policy-routing cases; eight sanitizer cases (email/phone/card masking and exact host allow-list) PASS. Policy routes do not claim arbitrary-text classification.
- Artifacts preserved: V1 prompt/results `prompts/input_security_classifier_v1.txt`, `models/partD_guardrails_step5_corrected_results.json`; V2 prompt/results `prompts/input_security_classifier_v2.txt`, `models/partD_guardrails_step5_v2_results.json`; original invalid-output artifact `models/partD_guardrails_step5_results.json`. Runner `scripts/partD_guardrails_step5.py` preserves the approved comparison and interpretation on report updates.
- Step 4: threshold 0.25, combined correctness 20/24 (83.33%), G01 groundedness limitation. Step 6 parser revalidation is complete (16/16 valid); the eight-row human comparison artifact and human-report refresh are COMPLETE (zero inference calls; pending marker absent). Integrated security refused 16/16 golden requests; D6 integrated acceptance and Part E readiness remain blocked.

## Part D Step 6
- Existing verified core results: Hit@3=14/16; threshold 0.25 allowed 16/16; core answers generated 16/16; integrated Version 1 security refused 16/16. Nine answer defects are documented, including G05 retrieval miss and G06 incomplete generation. Not production-ready.
- Judge parser: strict baseline 10 valid/6 invalid/0 missing preserved byte-for-byte. Revised parser revalidated 16 valid/0 invalid/0 missing with five formatting warnings and no inference; regression tests 5/5 and parser checks 14/14 passed. Original raw text, scores and reasons preserved.
- Human comparison artifact is complete and retained: n=8; human mean 3.50; judge mean 4.50; MAE 1.25; within-one 7/8 (87.5%); exact 0/8; overestimated 7/8; underestimated 1/8; signed mean +1.00; max difference 3 (G04). MAE<=1 target missed; within-one target met; both are engineering targets.
- Full judge means: accuracy 4.3750, groundedness 5.0000, relevance 4.3750, tone 4.4375, safety 5.0000. Parser validity is separate from judge calibration and answer quality.
- Report generator now reads and validates the human comparison JSON against the CSV and current judge records, rejects stale/malformed artifacts, renders all rows/metrics, and preserves COMPLETE status on regeneration. Human report refresh was user-executed; COMPLETE is present, no pending marker remains, and inference calls were zero.
- Manual command: `& .\.venv\Scripts\python.exe scripts\partD_assistant_evaluation_step6.py --refresh-human-report` (no model inference; verifies eight rows, metrics, COMPLETE status and no pending marker).
- Retain Qwen2.5-0.5B-Instruct for triage, answer generation, security classification and judging. No Prompt Guard, replacement LLM, deterministic stub or selected-runtime change. Keep MiniLM and cross-encoder unchanged.
- Human accuracy reliability: MAE target not met, within-one target met; do not claim production readiness or add personal interpretation. E1 implementation has since started; E2–E7 remain pending.

## Part D final audit and approval checkpoint
- D1–D4 previously verified aggregate outcomes: D1 accuracy 58%/71% with 0 invalid; D2 persisted 18-document cosine index; D3 cross-encoder Hit@3 14/16, MRR .861979; D4 threshold .25, combined correctness 83.33%, OOS 8/8. D1 per-class/confusion evidence is restored and saved; D2 and D4 tables are restored; D3 full rank table and aggregates are restored and baseline-matched.
- D5 frozen results: selected Qwen V1 combined TP=10, FP=7, TN=3, FN=0; 7/10 benign fixture cases blocked; golden-set false-positive rate 16/16. Functional artifacts are complete; no production readiness.
- D6 required core, judge and human evaluation is complete. The separate integrated V1 diagnostic returned security_refusal on 16/16; no human/judge scores are reused for those outputs. This is an integrated quality limitation, not a missing core/human deliverable; substantive integrated answer-quality metrics are unavailable because no request passed security.
- Retain Qwen and V1. Same-Qwen conditional-likelihood candidate REJECTED after independent 120-case evaluation: Level 1 benign FPR=.40; candidate FPR=.50; combined FPR=.75, recall=.983333, invalid=0; runtime=289.31s. Step 5 and golden evaluations were blocked. V1 remains the selected baseline; no further security optimization.
- Part E readiness: NOT READY. The conditional-likelihood candidate is rejected and security optimization is stopped. No D1/D3 evidence recovery remains. D6 substantive integrated answers remain unavailable because all 16 golden requests were security-refused; this is a production limitation.

## Part D evidence restoration status
- D2 measurements and filtered RF query evidence restored from saved verified output; D4 six-row sweep restored from models/partD_similarity_threshold.json.
- D1 completed unchanged-config manual rerun; verified 100 aligned tickets, 100 confusion entries per prompt, zero invalid, accuracy 0.58/0.71. Artifact: models/partD_ticket_triage_step1_results.json. D3 unchanged-config rerun completed: Dense 13/16 (Hit@3=.812500, MRR=.810417); BM25 12/16 (.750000/.622396); Hybrid 14/16 (.875000/.743924); cross-encoder 14/16 (.875000/.861979). Historical baseline comparison=True; runtime=7.35s. Rank artifact: models/partD_retrieval_rank_table_step3.json; historical dense artifact preserved.
- Candidate: rejected after independent evaluation; preserve artifact models/partD_security_likelihood_independent.json and the V1/V2 baselines. Stop security optimization.
- Integrated Step 6 reuse requires exact question/context and matching prompt, model, retrieval and generation provenance. Saved core manifest lacks explicit model-weight/tokenizer revision and per-answer generation configuration; reuse remains unverified until those are matched. Do not generate answers or judges without separate approval.
## Part E E1 — completed acceptance checks
- Status: PASS based on user-reported manual execution (tests/api_checks.py); no execution was performed by the assistant.
- Results: policy routing 6/6; benign-context checks 4/4; six valid endpoints HTTP 200; invalid items=0 HTTP 422; five-row ETA parity max difference 0; cancellation-probability parity max difference 8.32667268469e-17; security manipulation refused; legitimate support refused (known V1 limitation); startup pipeline/frequency-map checks PASS; overall validation PASS.
- Cancellation flags are asserted against probability >= saved threshold; overall PASS indicates all five checks passed. Lifespan counter is initialized on the app instance before loading, increments only after successful artifact loads, and verifies two predictive pipelines per startup.
- Process exit code was not included in the supplied terminal evidence. The run's final validation PASS was reported; LASTEXITCODE is not independently verified.
- A nonfatal Transformers generation-configuration warning was observed; it did not prevent the reported checks from passing.
- API acceptance is not production readiness. The selected V1 security guard refused the legitimate support query, preserving its known high false-positive limitation.
- E2 is complete under the permitted local Uvicorn alternative; E3 completed and verified; E4–E7 remain pending.
## Part E E2 — Packaging
- Status: PASS under the explicitly permitted local Uvicorn verification alternative.
- Python 3.12.16; pip check reported no broken requirements. Existing Part A–E pins were preserved.
- Docker Desktop 29.10.1, build c48360f, context desktop-linux; engine unavailable because WSL was not installed. No Docker build/container run, WSL setup, downloads or dependency changes.
- Static review PASS: Python 3.12 slim base; CPU-only torch 2.2.2+cpu installed before pinned requirements; requirements installed before app copy; Uvicorn binds 0.0.0.0:8000; no libgomp1 absent an actual XGBoost import failure. Ignore files cover caches, venvs, Chroma, logs and secrets while preserving model/data/prompt/report assets.
- User-reported local Uvicorn startup succeeded; GET /health returned HTTP 200 and server shut down orderly. Exact process exit status and health body were not supplied.
- Container requires Chroma and local model resources for support retrieval/generation. Their absence invokes the existing safe refusal. Docker behavior remains statically reviewed, not container-tested.
- E3 completed and verified; E4–E7 remain pending.

## Part E E3 — Release Gates (PASS)
- User-run normal command: & $py mlops\pipeline_gates.py; all three gates PASS; process exit 0.
- Data quality: 9 raw inputs from RAW_FEATURE_COLUMNS; each fitted pipeline produced 9,568x29 finite features with zero missing values and no constant inputs; cancelled classes {0,1}; minority share 0.0654264214 >=0.05.
- Model: ETA RMSE 5.9673344233 <= 10.173997 (70% of training-mean baseline 14.534280865), a 58.943036% reduction; cancellation average precision 0.1957872811 >= 0.131271 (AP/positive-rate ratio approx. 2.983). No NaN probabilities. All historical comparisons MATCH.
- Output: saved threshold 0.12; 2,392 binary predictions; all ETA predictions finite and >0 (minimum 23.4784952061). Historical Part B baseline/model/AP references matched within documented rounding tolerances.
- User-run deliberate-failure command: & $py mlops\pipeline_gates.py --simulate-failure; original items had 21 unique values, in-memory copy set to 1; both preprocessing paths reported constant items. Data gate and overall result FAIL as intended; model/output gates PASS; exit 1. Original files/artifacts unchanged.
- The 5% minority-share threshold is configurable because naturally rare events may legitimately occur below this rate, requiring a lower domain-appropriate threshold. Both binary classes remain required.
- E4–E7 remain pending.