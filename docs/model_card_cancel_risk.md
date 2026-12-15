# Cancellation-Risk Model Card

## Model and intended use

- **Model:** Logistic regression, default Stage 2 configuration.
- **Artifact/version:** models/cancel_pipeline.joblib; SHA-256 d592031f5e6b00c6d6bbc1e13fe55d26fe725795212144f4175c9c52db37ed1c.
- **Task:** Estimate the probability that an order is cancelled, to support non-punitive operational planning and human-reviewed support.
- **Intended users:** Operations and customer-support teams.
- **Inappropriate uses:** Automatic cancellation, service denial, customer/restaurant/driver penalties, or treating estimated probability as calibrated certainty. A risk score alone must not trigger an adverse action.

## Data and preprocessing

The project-generated order data uses 9,568 training rows and 2,392 held-out test rows from the deterministic 80/20 split (seed 42). Model selection used five stratified training folds (shuffle=True, random_state=42). Threshold selection used out-of-fold training probabilities only; the test set was not used to select the threshold.

The Stage 1 feature construction uses order-time restaurant, timestamp, city, items, order value, distance, weather, payment mode and promotion inputs; it derives hour/peak-hour/cyclical-hour features, training-only restaurant frequency, distance-by-rain interaction and distance bands, with restaurant metadata joined by the established pipeline. Numeric preprocessing is fitted for imputation/scaling and categorical preprocessing for imputation/one-hot encoding. The saved transformed design has 29 features.

The leakage register excludes order_id and customer_id; actual prep_time_min and rider_load because they are recorded post-event values; delivery_time_min and refund_issued as post-order outcomes; cancelled as target only; and audit-only is_value_outlier. restaurant_id contributes only through the training-derived frequency feature; unseen IDs map to zero.

## Overall held-out evaluation

| Metric | Test result |
|---|---:|
| Rows | 2,392 |
| Cancelled / not cancelled | 157 / 2,235 |
| Average precision (PR-AUC) | 0.195787281117 |
| Accuracy | 0.851171 |
| Precision at threshold 0.12 | 0.177994 |
| Recall at threshold 0.12 | 0.350318 |
| Confusion matrix [[TN, FP], [FN, TP]] | [[1,981, 254], [102, 55]] |
| Classification-error cost | INR 16,050 total; INR 6,709.866221 per 1,000 |

The saved operating threshold is 0.12. It minimizes the stated training-OOF cost over 91 thresholds from 0.05 to 0.95 in 0.01 increments, with FN cost INR 120 and FP cost INR 15. Test labels did not select the threshold. Precision is low and 102 of 157 cancellations are missed at this operating point; false positives can prompt unnecessary intervention, while false negatives can leave cancellations unaddressed.

Probabilities are not established as calibrated. The E4 cancellation log confidence field is the positive-class predicted probability, interpreted as estimated risk, not calibrated certainty.

## City-level fairness and error metrics

| City | n | Actual + | Actual - | TP | FP | TN | FN | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 450 | 34 | 416 | 12 | 50 | 366 | 22 | 0.137778 | 0.352941 | 0.120192 | 0.193548 |
| Delhi | 471 | 21 | 450 | 8 | 35 | 415 | 13 | 0.091295 | 0.380952 | 0.077778 | 0.186047 |
| Hyderabad | 450 | 21 | 429 | 8 | 52 | 377 | 13 | 0.133333 | 0.380952 | 0.121212 | 0.133333 |
| Mumbai | 542 | 45 | 497 | 16 | 60 | 437 | 29 | 0.140221 | 0.355556 | 0.120724 | 0.210526 |
| Pune | 479 | 36 | 443 | 11 | 57 | 386 | 25 | 0.141962 | 0.305556 | 0.128668 | 0.161765 |

| Measure | Result |
|---|---:|
| Demographic parity difference (selection-rate range) | 0.050667 |
| Equal-opportunity difference (TPR range) | 0.075397 |
| Selection ratio (minimum / maximum selection rate) | 0.643094; below-0.80 flag=True |
| Actual positive counts per city | 21–45 |

Delhi has the lowest selection rate and Pune the highest. Pune has the lowest TPR and Delhi the highest. These geographic disparities warrant investigation but do not establish discrimination; city positive counts are small, so TPR estimates are uncertain.

## Human oversight policy

The approved review policy uses the following bands while preserving the deployed binary threshold of 0.12:

| Band | Probability | Test orders | Expected per 1,000 | Cancellation rate | Proposed action |
|---|---|---:|---:|---:|---|
| Low risk | p < 0.12 | 2,083 | 870.819398 | 0.048968 | No action |
| Medium risk | 0.12 ≤ p < 0.20 | 190 | 79.431438 | 0.131579 | Proactive confirmation message |
| High risk | p ≥ 0.20 | 119 | 49.749164 | 0.252101 | Human support call |

The 0.12 boundary is the Part B training-OOF minimum-cost threshold (INR 6,043.582776 per 1,000). The 0.20 boundary is an evaluated training-OOF sweep candidate: moving from 0.12 to 0.20 reduced false positives from 1,015 to 356 (64.93%) and increased false negatives from 355 to 486. This supports a more selective escalation boundary for resource-intensive human review; it does not prove an optimal intervention threshold.

The existing binary classification-error cost by score band is:

| Band | FN cost contribution (INR) | FP cost contribution (INR) | Total (INR) | Per 1,000 orders (INR) |
|---|---:|---:|---:|---:|
| Low risk | 12,240 | 0 | 12,240 | 5,117.056856 |
| Medium risk | 0 | 2,475 | 2,475 | 1,034.698997 |
| High risk | 0 | 1,335 | 1,335 | 558.110368 |
| **Total** | **12,240** | **3,810** | **16,050** | **6,709.866221** |

These are existing classifier FN/FP costs, not intervention costs. Confirmation messages and human calls have unmeasured operational cost; effectiveness, savings and ROI are unknown. Outreach must be consistent, non-punitive and human-reviewed. No automatic cancellation, penalty, message or call is implemented.

## Monitoring and residual limitations

Monitor PR-AUC, precision, recall, calibration, city-wise error rates and input drift on representative newly labelled data. Apply the approved E5 two-consecutive-window review rule; do not retrain or release a replacement solely from a drift signal. Privacy-preserving prediction logs exclude customer/order/record identifiers and support aggregate rather than per-order monitoring.

The selected Part D V1 security classifier has a 70% benign false-positive rate on its fixture and refused 16/16 golden requests in the integrated diagnostic. Preserve security checks; do not bypass them to improve evaluation scores. This limitation, class imbalance, city disparities, uncalibrated probabilities, and material FP/FN costs mean this model/policy is not established as production-ready.
