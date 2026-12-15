# Decision Records and Risk Register

## Decision records

### D-01 — Exclude unavailable and post-outcome features

- **Context:** ETA and cancellation predictions are intended at order time. Actual preparation duration, realized rider load, delivery duration, refund status and cancellation outcome are unavailable or leakage-prone at that point.
- **Decision:** Follow the Part B leakage register; exclude identifiers, post-event outcomes and audit-only fields; retain restaurant frequency only as a training-derived transformation, mapping unseen restaurants to zero.
- **Consequence:** Evaluation better represents serving-time information, but operational factors not available at quote/order time can still contribute to error. The excluded prep_time_min and rider_load are monitored for operational/data-quality investigation, not automatic model retraining.

### D-02 — Use cancellation threshold 0.12

- **Context:** Cancellation is a minority class; false negatives cost INR 120 and false positives INR 15 under the specified project rule.
- **Decision:** Select threshold 0.12 from 91 thresholds using training out-of-fold probabilities; do not tune on test labels. Keep the deployed binary threshold at 0.12.
- **Consequence:** Training-OOF estimated cost is INR 6,043.582776 per 1,000; held-out cost is INR 6,709.866221 per 1,000. Test precision is 0.177994 and recall 0.350318, with 254 false positives and 102 false negatives. Human-review bands are a separate proposed operational policy, not a changed classifier threshold.

### D-03 — Exclude record identifiers from prediction logs

- **Context:** Customer/order and pseudonymised record keys enable linkage; E4 monitoring can operate on aggregate events.
- **Decision:** Keep the E4 allow-list only: timestamp, model_version, endpoint, prediction, confidence and latency_ms. Do not log customer, order or other record identifiers.
- **Consequence:** This reduces linkage/re-identification risk and supports aggregate monitoring, but limits individual-order debugging and traceability. Identifier removal alone does not make a dataset anonymous.

### D-04 — Prefer Isolation Forest for anomaly deployment consideration

- **Context:** Z-score achieved perfect metrics on the synthetic anomaly set because normal and anomaly order values did not overlap; Isolation Forest at contamination 0.01 achieved 99.17% precision, recall and F1 in the verified evaluation.
- **Decision:** Prefer five-feature Isolation Forest (items, order_value_inr, distance_km, prep_time_min, rider_load) at contamination 0.01 for further production validation, rather than treating single-feature Z-score performance as generalizable.
- **Consequence:** The method can detect multivariate operational combinations but is contamination-sensitive and had one false positive and one missed anomaly. Preference is provisional and needs representative live-data validation.

### D-05 — Review drift before any retraining

- **Context:** E5 found significant synthetic shift in distance_km and weather while the original comparison had PSI below 0.1 for all seven inputs.
- **Decision:** When PSI exceeds 0.2 for a model feature in two consecutive monitoring windows, initiate a retraining review and confirm performance degradation using newly labelled, representative data before retraining or releasing a replacement model. Significant drift in leakage-excluded inputs such as prep_time_min and rider_load triggers data-quality or operational investigation rather than automatic model retraining.
- **Consequence:** Drift alerts prompt a human evidence review; replacement models are not released from PSI alone. This delays retraining until representative labels and confirmed degradation are available.

### D-06 — Apply human-reviewed, non-punitive risk bands

- **Context:** The saved classifier threshold remains 0.12; a training-OOF threshold 0.20 is a more selective candidate for costly escalation. Intervention cost and effectiveness are unknown.
- **Decision:** For review only: p<0.12 no action; 0.12≤p<0.20 proactive confirmation; p≥0.20 human support call. Keep all actions non-punitive, consistently available and subject to human review.
- **Consequence:** The test sample contains 2,083 low-, 190 medium- and 119 high-band orders. This policy has not been deployed or causally evaluated; operational costs, effectiveness, savings and ROI remain unknown.

## Risk register

| Risk | Impact | Mitigation | Residual limitation |
|---|---|---|---|
| Geographic fairness disparity | Different city selection/error rates can create uneven outreach and missed cancellations. | Monitor city-wise rates on larger representative samples; use consistent, non-punitive, human-reviewed outreach; investigate before policy changes. | Current city positives are only 21–45; descriptive gaps do not prove or rule out discrimination. |
| Privacy and re-identification | Record keys, free text and combined quasi-identifiers may link activity to people. | Keep prediction logs to the six-field E4 allow-list; classify schemas; restrict data access and review free text. | Identifier removal alone is not anonymisation; aggregate logs reduce individual traceability. |
| Cancellation false positives | Unnecessary confirmation or support effort; classifier precision is 0.177994 at 0.12. | Use human review and non-punitive bands; monitor precision and operational burden. | Intervention burden and effectiveness have not been measured. |
| Cancellation false negatives | Missed cancellations; recall is 0.350318 and 102 test cases were missed. | Monitor recall and costs; review representative newly labelled cases; avoid treating a low score as proof of no risk. | Many cancellations remain undetected at the saved threshold. |
| Data drift | Changed inputs can degrade estimates or cancellation ranking. | Apply the approved two-window PSI review rule and require representative labelled performance evidence before retraining/release. | E5 shift was synthetic; production monitoring history is not established. |
| ETA uncertainty | Large errors can mislead customers, especially for missing distance (RMSE 12.707432 min). | Present ETAs as estimates; investigate missing-distance segment; monitor segment errors. | No calibrated per-request uncertainty is available; residual dispersion is not an individual interval. |
| Support-assistant guardrails and judge | Security V1 blocked 7/10 benign fixture cases and 16/16 golden requests; answer/judge limitations can block or mis-score outputs. | Preserve security checks; separate refusal/retrieval/generation causes; review outputs and judge results with humans; validate any changes independently. | Not production-ready; no security bypass or replacement is approved, and integrated answer quality is unavailable for refused requests. |
