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
