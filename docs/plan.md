# Implementation Plan

## Objective

Deliver one reproducible repository for the synthetic Zomato-style Order Intelligence capstone. Follow the brief's Parts A–E in sequence because later stages depend on the cleaned split and saved model artifacts from earlier stages. The sprint dates are 1–20 December 2026; day 20 is reserved for a fresh-clone reproduction and final submission check.

## Work plan

| Sprint days | Part | Work and outputs | Exit check |
|---|---|---|---|
| 1–3 | A. Data foundation | Preserve the supplied generator unchanged; generate and commit all eight source data files; audit duplicate, malformed, missing, and impossible values; clean orders; document corrections and exclusions; create fixed train/test split and data dictionary. | Reproducible clean split; quality and statistical audit report; no target leakage. |
| 4–7 | B1. ETA regression | Build reusable `build_features`; establish a baseline; train/evaluate a regression pipeline on the Part A split; inspect errors; save the pipeline and report metrics. | Test RMSE beats baseline by the specified margin; saved serving pipeline begins with the same `build_features` transformer. |
| 8–10 | B2. Cancellation risk | Address rare positives and business costs; compare baseline and boosted models; use imbalance handling appropriately; select threshold from a cost sweep; produce confusion matrices, PR metrics, leakage register, and explainability output. | Threshold and metrics are reproducible; no leaky columns enter training; saved pipeline and threshold are available. |
| 11 | B3. Neural challenger | Train and compare a small neural model using the same orders and test set; explain whether it improves on the conventional model. | Comparison report and model artifact (or documented supported fallback). |
| 12 | C1–2. Segments and anomalies | Segment customers, profile segments, and detect anomalous baskets against `anomaly_truth.csv`; report suitable metrics and limitations. | Segment and anomaly outputs/reports are reproducible and use correct source files. |
| 13 | C3. Recommendation | Build item-based restaurant recommendation from the separate sparse rating panel; evaluate ranking quality and document cold-start limitations. | Recommendation report and callable implementation. |
| 14–15 | D1–2. Triage and retrieval | Create ticket triage prompts and exact evaluation sample; chunk and embed help-center policies including document IDs; build cosine Chroma store, BM25, hybrid RRF and cross-encoder ranking; report retrieval metrics and failure analysis. | Index assertions and metadata-filtered query pass; 16-question retrieval table and metrics are consistent. |
| 16 | D3. Grounded answers and guardrails | Implement grounded answer generation/stub, OOS questions and threshold sweep; add input injection, harmful-content, and output privacy/link guards. | Required guardrail tables, threshold selection, and tests are reported; fallbacks are stated. |
| 17 | D4. Assistant evaluation | Add five-dimension judge rubric; score golden set; trace cascading failures; compare human ratings on eight answers. | Assistant evaluation and component-wise failure tables are complete. |
| 18 | E1–2. API and packaging | Implement FastAPI endpoints and schema validation; load artifacts once; reuse training feature builder; add Dockerfile and ignore files; verify API parity and invalid requests. | API checks pass; container evidence or the brief's documented Docker-unavailable alternative is recorded. |
| 19 | E3–5. MLOps and responsible AI | Add release gates, structured privacy-safe JSONL logs, counters/gauge/latency metrics, drift analyses, fairness and privacy tables, model cards, decision records, risk register, and human oversight policy. | Passing and deliberate failing gate runs; 200-request latency summary; drift, fairness, privacy, and oversight deliverables complete. |
| 20 | Reproduction and submission | Start from a fresh clone/environment, follow README commands in order, verify generated artifacts and reports, inspect `main` history and repository contents, update verification log, submit the single public `main` link. | One-link repository is complete; at least 12 meaningful commits on 8 different calendar days as required by the brief. |

## Implementation order and shared interfaces

1. Create the repository structure and pin the selected Python environment before producing derived artifacts.
2. Keep reusable implementations in `src/`; use short scripts in `scripts/` to orchestrate each part. Use one fixed Part A split for all Part B model comparisons.
3. Save preprocessing and feature-building steps inside the fitted pipelines. Save the cancellation threshold alongside the cancellation model.
4. Make Part D index creation repeatable from committed text corpus data; keep local vector-store persistence ignored and rebuild it on demand.
5. Have the API call the same feature builder and assistant guardrail functions as offline evaluation; load models once at startup.
6. Capture actual command output, model choices, fallback choices, and platform notes in `docs/verification_log.md` and README. Never invent metric values or claim a check passed without running it.

## Key risks and responses

- **Scope and time:** Parts B and D have many grading checks. Build reusable scripts early and complete each part's exit check before moving on.
- **Data leakage:** Keep `refund_issued` and any other post-outcome fields out of prediction features; maintain an explicit leakage register and assert the feature lists.
- **Rare cancellation class:** Use PR-AUC and business-cost threshold selection rather than accuracy alone; report uncertainty from limited positives.
- **Local compute or downloads:** Use the brief's documented deterministic LLM stub, TF-IDF stand-in, unchanged reranking, or non-Docker local API path when necessary; label the choice clearly.
- **Training-serving skew:** Persist feature construction in the pipelines and compare API output against offline predictions on five valid rows to tight tolerance.
- **Responsible AI and privacy:** Report city-level sample sizes alongside fairness metrics; keep personal data and request bodies out of logs; apply guards before returning assistant output.
- **Reproducibility and evidence:** Every reported number must be produced by repository code, and every verification statement must match captured output.

## Final acceptance checklist

- [ ] Generator is unchanged; all generated source files and derived datasets required by the brief are present.
- [ ] Parts A–E reports, code, prompts, models, model cards, decisions, and verification log are in this repository.
- [ ] README commands run from repository root and include observed one-line results and chosen free paths.
- [ ] API, release gates, retrieval, guardrails, drift, fairness, privacy, and monitoring checks match the brief.
- [ ] `.gitignore` excludes virtual environments, caches, local Chroma persistence, and prediction logs; no secrets are committed.
- [ ] Git history and public `main` submission meet the brief's stated rules.
- [ ] Fresh-clone reproduction completed on day 20; submit only the repository's `main` URL.
