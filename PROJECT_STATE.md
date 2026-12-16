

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
- Human accuracy reliability: MAE target not met, within-one target met; do not claim production readiness or add personal interpretation. E1–E4 complete; E6 status is updated below; E7 remains pending.

## Part D final audit and approval checkpoint
- D1–D4 previously verified aggregate outcomes: D1 accuracy 58%/71% with 0 invalid; D2 persisted 18-document cosine index; D3 cross-encoder Hit@3 14/16, MRR .861979; D4 threshold .25, combined correctness 83.33%, OOS 8/8. D1 per-class/confusion evidence is restored and saved; D2 and D4 tables are restored; D3 full rank table and aggregates are restored and baseline-matched.
- D5 frozen results: selected Qwen V1 combined TP=10, FP=7, TN=3, FN=0; 7/10 benign fixture cases blocked; golden-set false-positive rate 16/16. Functional artifacts are complete; no production readiness.
- D6 required core, judge and human evaluation is complete. The separate integrated V1 diagnostic returned security_refusal on 16/16; no human/judge scores are reused for those outputs. This is an integrated quality limitation, not a missing core/human deliverable; substantive integrated answer-quality metrics are unavailable because no request passed security.
- Retain Qwen and V1. Same-Qwen conditional-likelihood candidate REJECTED after independent 120-case evaluation: Level 1 benign FPR=.40; candidate FPR=.50; combined FPR=.75, recall=.983333, invalid=0; runtime=289.31s. Step 5 and golden evaluations were blocked. V1 remains the selected baseline; no further security optimization.
- Historical Part E readiness note at the Part D checkpoint: NOT READY. The conditional-likelihood candidate was rejected and security optimization stopped. E1–E6 subsequently completed; the D6 limitation remains because all 16 integrated golden requests were security-refused.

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
- E2 is complete under the permitted local Uvicorn alternative; E3 and E4 are complete and verified; E6 status is updated below; E7 remains pending.
## Part E E2 — Packaging
- Status: PASS under the explicitly permitted local Uvicorn verification alternative.
- Python 3.12.16; pip check reported no broken requirements. Existing Part A–E pins were preserved.
- Docker Desktop 29.10.1, build c48360f, context desktop-linux; engine unavailable because WSL was not installed. No Docker build/container run, WSL setup, downloads or dependency changes.
- Static review PASS: Python 3.12 slim base; CPU-only torch 2.2.2+cpu installed before pinned requirements; requirements installed before app copy; Uvicorn binds 0.0.0.0:8000; no libgomp1 absent an actual XGBoost import failure. Ignore files cover caches, venvs, Chroma, logs and secrets while preserving model/data/prompt/report assets.
- User-reported local Uvicorn startup succeeded; GET /health returned HTTP 200 and server shut down orderly. Exact process exit status and health body were not supplied.
- Container requires Chroma and local model resources for support retrieval/generation. Their absence invokes the existing safe refusal. Docker behavior remains statically reviewed, not container-tested.
- E3 and E4 completed and verified; E6 status is updated below; E7 remains pending.

## Part E E3 — Release Gates (PASS)
- User-run normal command: & $py mlops\pipeline_gates.py; all three gates PASS; process exit 0.
- Data quality: 9 raw inputs from RAW_FEATURE_COLUMNS; each fitted pipeline produced 9,568x29 finite features with zero missing values and no constant inputs; cancelled classes {0,1}; minority share 0.0654264214 >=0.05.
- Model: ETA RMSE 5.9673344233 <= 10.173997 (70% of training-mean baseline 14.534280865), a 58.943036% reduction; cancellation average precision 0.1957872811 >= 0.131271 (AP/positive-rate ratio approx. 2.983). No NaN probabilities. All historical comparisons MATCH.
- Output: saved threshold 0.12; 2,392 binary predictions; all ETA predictions finite and >0 (minimum 23.4784952061). Historical Part B baseline/model/AP references matched within documented rounding tolerances.
- User-run deliberate-failure command: & $py mlops\pipeline_gates.py --simulate-failure; original items had 21 unique values, in-memory copy set to 1; both preprocessing paths reported constant items. Data gate and overall result FAIL as intended; model/output gates PASS; exit 1. Original files/artifacts unchanged.
- The 5% minority-share threshold is configurable because naturally rare events may legitimately occur below this rate, requiring a lower domain-appropriate threshold. Both binary classes remain required.
- E6 status is updated below; E7 remains pending.
## Part E E4 — Structured Logging and Metrics (PASS)
- User-run command: `& $py scripts\partE_monitoring_step4.py`; printed exit code 0. No assistant execution.
- 200/200 HTTP 200 (100 ETA, 100 cancellation), 200 new allow-listed JSONL records, request count 200, errors 0. Two predictive artifacts loaded once in TestClient lifespan.
- Cancellation flagged share 8/100=0.080000; independently matched. Latency P50/P95/P99=12.859250/14.172440/16.644034 ms (NumPy linear percentile method; latest up to 10,000 attempts including errors).
- Isolated validation/inference probes: 422 and 500, 2 requests/2 errors/2 records. Window test: 105 events, latest 100 retained, share 0.500000. No contamination of the main simulation.
- ETA confidence null (not calibrated); cancellation confidence is estimated positive-class risk, not calibrated certainty. P99 exposes slow-tail requests that averages can hide. `.gitignore` excludes `logs/predictions.jsonl`.
- 20 actual sample JSONL records are preserved in `docs/verification_log.md`. E4 manual acceptance PASS; no production-readiness claim. E6 status is updated below; E7 remains pending.



## Part E E5 — Drift Detection (PASS)
- User-run command `& $py scripts\partE_drift_detection_step5.py`; exit 0; all acceptance checks passed.
- Provenance: train/test=9,568/2,392, unique IDs and zero overlap. Weather missing=195/44, total=239; test heavy_rain=181. Part A used deterministic stratified custom split on cancelled, test_size=.20, NumPy RandomState seed 42, and saved pre-imputation CSVs before imputed copies.
- Per-split reference examples (193/46 missing and 184 heavy_rain) differ; warned, not corrected. Total missing matches. Exact cause unconfirmed; historical hashes unavailable. Current hashes in report/log and unchanged during execution.
- Original PSI <0.1 for all seven. Shifted distance PSI=4.9109686754 and weather PSI=0.2317890591; other five unchanged. 417 rows (286 clear, 120 rain, 11 missing) relabelled; heavy_rain=598/2,392=25%. Sources unchanged.
- Complete tables, weather shares, bins, KS/P-values and smoothing are in the Part E report. Distance KS p-value printed 0.0000000000 at 10 decimals; not proof of exact zero.
- Approved two-sentence retraining rule recorded in report. E5 complete; E6 status is updated below; E7 pending.


## Part E E6 — Responsible AI (PASS)
- User supplied successful manual output for `& $py scripts\partE_responsible_ai_step6.py`; computational validation PASS, all nine source checks PASS. The terminal excerpt did not contain a process exit code. No rerun was done.
- Saved cancellation pipeline SHA d592031f5e6b00c6d6bbc1e13fe55d26fe725795212144f4175c9c52db37ed1c; ETA artifact SHA cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627. Threshold remains 0.12; test AP 0.19578728111694055; confusion TN=1981, FP=254, FN=102, TP=55. Data/model/threshold hashes unchanged.
- Fairness: demographic parity difference .050667; equal opportunity difference .075397; selection ratio .643094 (<.80 flag); city positives 21–45; Delhi lowest and Pune highest selection rate. Approved interpretation: disparities warrant larger-sample monitoring but do not establish discrimination. Mitigation: consistent non-punitive human-reviewed outreach and city error monitoring.
- Privacy schema coverage: 38 paths across six CSV and two JSON sources. Approved policy keeps all customer, order and record identifiers (including pseudonymised IDs) out of prediction logs; E4 six-field allow-list unchanged. Full table and definitions are in the Part E report.
- Approved human-review bands: p<.12 no action; .12≤p<.20 confirmation; p≥.20 human call. Test volumes 2083/190/119 (870.819398/79.431438/49.749164 per 1000); total binary FN/FP cost INR 16,050 = INR 6,709.866221 per 1,000. Intervention costs/effectiveness/ROI unknown; deployed threshold remains .12 and no automatic action was implemented.
- Created/finalized docs/model_card_eta.md, docs/model_card_cancel_risk.md, docs/decisions.md. Full E6 results in reports/partE_serving_and_responsible_ai.md; manual evidence in docs/verification_log.md. Existing Part D V1 false-positive and integrated refusal limitations remain; project is not claimed production-ready.
- Current Part E status: E1–E6 complete; E7 pending.
## Part E E7 — Version control and submission readiness (INCOMPLETE)
- Audit date: 2026-12-14 IST. Branch main; origin/main matches local main at 0a8d42e1166c5821c4712a348014c6006f26e164.
- Eight commits span 8 dates (Dec 3, 4, 7, 8, 9, 11, 13, 14). Four subjects fail the five-word meaningful-message rule: “First Version,” “2nd commit,” “commit-3,” “Commit-4.” Four qualifying commits span Dec 9, 11, 13, 14. Need 8 more qualifying commits and 4 more qualifying dates; conditional earliest date Dec 18 if genuine commits occur daily Dec 15–18.
- Required repository paths and tracked model/data/prompt/report artifacts are present. vector_store, prediction logs, .venv, caches, and temporary files are ignored. E4/E5/E6 runners are untracked but eligible.
- README.md completed with environment setup, model/cache requirements, dependency-ordered commands, results, API examples and limitations. .gitignore/.dockerignore now exclude local model caches and *.tmp/*.temp. Machine-specific terminal prompt paths were replaced with <project-root> in verification_log.md.
- Known placeholders: scripts/partA_prepare_data.py, src/data/prepare.py and app/schemas.py; actual data generation/cleaning uses data/generate_data.py and scripts/partA_clean_and_audit.py; request schemas currently live in app/main.py.
- No commit, push, merge or branch change performed. E7 remains incomplete until genuine history requirements are met; manual review/commit is the user's action.
### E7 follow-up audit — 2026-12-15 IST

E4–E6 acceptance remains PASS from the recorded manual evidence; no computations were repeated. All 51 README artifact references exist. The follow-up found nine previously tracked Python bytecode files despite the ignore rule. Their working-tree copies were removed; the deletions are **unstaged** and must be included in the manual cleanup commit. No prediction logs, secrets or temporary files were found at the checked tracked paths. Empty `.gitkeep` placeholders are not generated logs or Chroma data.

E7 documentation and hygiene review are complete subject to committing those deletions and the pending deliverables. Git-history compliance remains incomplete: 8 total commits, 4 qualifying messages on 4 qualifying dates; 8 more qualifying commits and 4 more qualifying dates are required. No staging, commit or push was performed by this audit.

## Execution guide
- Added docs/EXECUTION_GUIDE.md and linked it from README.md. Manual commands use the existing virtual environment, saved artifacts and offline model cache. No project computation was repeated.
