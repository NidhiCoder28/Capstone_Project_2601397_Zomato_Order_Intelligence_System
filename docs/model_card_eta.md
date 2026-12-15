# ETA Model Card

## Model and intended use

- **Model:** Lasso regression, alpha=0.021544346900318846.
- **Artifact/version:** models/eta_pipeline.joblib; SHA-256 cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627.
- **Task:** Estimate delivery duration in minutes when an order is placed.
- **Intended users:** Operations and support teams for planning and customer-facing ETA communication.
- **Inappropriate uses:** Treating the estimate as a guarantee, using it for penalties or eligibility decisions, or using it as a calibrated probability or confidence interval.

## Data and preprocessing

The project-generated order data uses a deterministic 80/20 train/test split with seed 42. The final pipeline was fitted on 9,568 training rows and evaluated on 2,392 held-out test rows. Model selection used training-only validation and cross-validation; the test set was reserved for final evaluation.

Quote-time inputs include restaurant, order time, city, item count, order value, distance, weather, payment mode and promotion status. Feature construction joins restaurant metadata and derives hour, peak-hour and cyclical-hour features, a training-only restaurant-frequency feature, distance-by-rain interaction and distance bands. Unknown restaurant IDs map to zero frequency. Numeric fields use fitted median imputation and scaling; categorical fields use fitted most-frequent imputation and one-hot encoding. The saved transformed design has 29 features.

The model excludes order_id and customer_id; actual prep_time_min and rider_load because they are only known after the operational event; delivery_time_min as the target; and cancelled, refund_issued and audit-only fields to prevent leakage.

## Evaluation

| Metric | Held-out test result |
|---|---:|
| Training-mean baseline RMSE | 14.534280865 min |
| Lasso RMSE | 5.967334423 min |
| RMSE reduction from baseline | 58.943036% |
| MAE | 4.556 min |
| R² | 0.8314 |
| Median absolute error | approximately 3.8 min |
| Residual mean (actual − predicted) | -0.028 min |
| Residual sample standard deviation | 5.969 min |

### Segment metrics

| City | RMSE (min) |
|---|---:|
| Bengaluru | 6.097287 |
| Delhi | 5.628717 |
| Hyderabad | 6.356748 |
| Mumbai | 5.789316 |
| Pune | 5.988052 |

| Distance segment | Test n | RMSE (min) | Residual SD (min) |
|---|---:|---:|---:|
| Short (≤3 km) | 935 | 5.117785 | 5.107116 |
| Medium (>3–8 km) | 1,156 | 5.590520 | 5.592792 |
| Long (>8 km) | 199 | 6.374923 | 6.388663 |
| Distance missing | 102 | 12.707432 | 12.619121 |

Distance-band RMSE increases with distance in this test sample; the missing-distance segment has substantially higher error. City errors vary from 5.628717 to 6.356748 minutes. These are descriptive test-set results, not guarantees about future groups.

## Limitations, risks and oversight

- No calibrated per-order uncertainty or confidence interval is available. Prediction logs correctly record ETA confidence as null; RMSE and residual standard deviation are not per-order confidence.
- Historical associations may not persist when demand, traffic, weather or restaurant operations change. Drift should be monitored; the approved E5 rule calls for a retraining review after PSI >0.2 for a model feature in two consecutive windows, followed by performance confirmation on newly labelled representative data before retraining or release.
- Investigate missing-distance cases and segment performance. Communicate estimates as approximate and support human review for materially delayed orders.
- prep_time_min and rider_load are intentionally excluded because their recorded values are post-event; drift in these excluded operational fields warrants data-quality or operations investigation, not automatic retraining.
- The held-out data and synthetic/project-generated setting limit external validity. Do not claim production readiness from these metrics alone.
