# Part B Stage 1 — Delivery-time regression

## Framing and protocol

The product goal is to show customers a delivery-time estimate they can trust. This is supervised regression with `delivery_time_min` as the target. RMSE is measured in minutes. The baseline predicts the full Part A training-set mean (53.951 minutes) for every order; its test RMSE is **14.534 minutes**. The success criterion is at least 30% lower test RMSE than this baseline. The final model meets that criterion (58.9% reduction), using the `FINAL` experiment-log row.

The Part A `train.csv` was divided once into an 80% ETA-fit partition and a 20% ETA-validation partition with seed 42. Cross-validation, model comparison, and XGBoost early stopping use only the ETA-fit partition and that shared validation partition. Test data was not loaded until selection and full-training refit were complete. Imputation, scaling, and one-hot categories are fitted inside each training fold/pipeline. Restaurant frequencies use only training `restaurant_id` counts and no target; those counts are stored in the fitted FunctionTransformer.

## Feature and leakage register

`build_features` is the first pipeline step. It joins restaurant metadata, derives hour, peak hour (19–21 inclusive), hour sine/cosine, training restaurant frequency, distance×rain interaction, and distance bands. Unknown restaurant IDs map to 0. `prep_time_min` and `rider_load` are excluded because these final observed values are unavailable when an ETA is first shown.

| orders.csv column | Decision / reason |
|---|---|
| `order_id` | Unique identifier; no reusable signal. |
| `customer_id` | Customer identity; excluded for privacy/generalisation. |
| `restaurant_id` | Used as quote-time predictor. |
| `order_ts` | Used as quote-time predictor. |
| `city` | Used as quote-time predictor. |
| `items` | Used as quote-time predictor. |
| `order_value_inr` | Used as quote-time predictor. |
| `distance_km` | Used as quote-time predictor. |
| `prep_time_min` | Excluded: final preparation duration is unknown when ETA is quoted. |
| `rider_load` | Excluded: actual rider workload is not known at quote time. |
| `weather` | Used as quote-time predictor. |
| `payment_mode` | Used as quote-time predictor. |
| `promo_used` | Used as quote-time predictor. |
| `delivery_time_min` | Prediction target. |
| `cancelled` | Post-order outcome; target leakage. |
| `refund_issued` | Post-order outcome; target leakage. |
| `is_value_outlier` | Audit flag derived from target-related order value; not needed at serving. |

Linear-family pipelines use `OneHotEncoder(drop="first", handle_unknown="ignore")`; tree pipelines use full one-hot encoding. Linear design rank with intercept: **30 / 30** (full column rank). Numeric values use median imputation and scaling; categorical values use most-frequent imputation and one-hot encoding.

## Linear and KNN validation

Five-fold shuffled CV (seed 42) on ETA-fit chose KNN k=15. A numeric coefficient is the change in predicted minutes per one standard-deviation change in that scaled feature, holding other features fixed. A one-hot coefficient is a difference in minutes from that variable's named dropped baseline, not an absolute effect. Dropped baselines: city=Bengaluru; weather=clear; payment_mode=card; distance_band=long; cuisine=Biryani.

Largest linear coefficients by absolute size:

| feature | coefficient_minutes |
| --- | --- |
| weather_heavy_rain | 13.759113 |
| distance_km | 11.285103 |
| weather_rain | 5.628467 |

KNN validation grid:

| k | cv_rmse_mean | cv_rmse_std | val_rmse |
| --- | --- | --- | --- |
| 3 | 8.550944 | 0.106965 | 8.547065 |
| 5 | 8.123734 | 0.129764 | 8.232595 |
| 7 | 7.960568 | 0.098983 | 8.146940 |
| 9 | 7.868136 | 0.073692 | 8.051360 |
| 11 | 7.808951 | 0.096650 | 8.027918 |
| 13 | 7.809793 | 0.122768 | 7.991812 |
| 15 | 7.806886 | 0.128037 | 7.952119 |
| 17 | 7.821650 | 0.125511 | 7.985085 |
| 19 | 7.828176 | 0.120468 | 7.971862 |
| 21 | 7.842196 | 0.120409 | 7.966824 |
| 23 | 7.855658 | 0.121581 | 7.955904 |
| 25 | 7.865678 | 0.123162 | 7.970475 |
| 27 | 7.881403 | 0.126904 | 7.979340 |
| 29 | 7.888634 | 0.131855 | 7.984225 |
| 31 | 7.910020 | 0.136245 | 7.990368 |

## Regularisation and tuning

The exhaustive Ridge grid and the Lasso/ElasticNet logarithmic grids each use the ten alpha values below and five-fold CV on ETA-fit. L1 regularisation (Lasso) can set coefficients exactly to zero; L2 (Ridge) shrinks coefficients but ordinarily does not make them exactly zero. Lasso selected alpha=0.0215443, with 14 exact zeros: items, order_value_inr, hour_sin, hour_cos, price_tier, city_Delhi, city_Mumbai, payment_mode_cod, payment_mode_upi, payment_mode_wallet, distance_band_medium, distance_band_short, cuisine_North Indian, cuisine_Pizza.

| Model | Selected alpha | Validation RMSE |
|---|---:|---:|
| Ridge | 0.774264 | 6.126597 |
| Lasso | 0.0215443 | 6.125308 |
| ElasticNet | 0.000599484 | 6.126309 |

Full regularisation grid results:

| model | alpha | cv_rmse_mean | cv_rmse_std | val_rmse |
| --- | --- | --- | --- | --- |
| Ridge | 0.000100 | 6.022830 | 0.079452 | 6.126613 |
| Ridge | 0.000599 | 6.022830 | 0.079452 | 6.126613 |
| Ridge | 0.003594 | 6.022830 | 0.079453 | 6.126613 |
| Ridge | 0.021544 | 6.022828 | 0.079458 | 6.126613 |
| Ridge | 0.129155 | 6.022819 | 0.079489 | 6.126610 |
| Ridge | 0.774264 | 6.022773 | 0.079676 | 6.126597 |
| Ridge | 4.641589 | 6.022814 | 0.080759 | 6.126726 |
| Ridge | 27.825594 | 6.031463 | 0.086062 | 6.133252 |
| Ridge | 166.810054 | 6.155158 | 0.098613 | 6.234395 |
| Ridge | 1000.000000 | 6.631660 | 0.102361 | 6.670239 |
| Lasso | 0.000100 | 6.022715 | 0.079450 | 6.126508 |
| Lasso | 0.000599 | 6.022121 | 0.079432 | 6.125997 |
| Lasso | 0.003594 | 6.019319 | 0.079357 | 6.124280 |
| Lasso | 0.021544 | 6.016285 | 0.078389 | 6.125308 |
| Lasso | 0.129155 | 6.077261 | 0.093815 | 6.202694 |
| Lasso | 0.774264 | 6.792859 | 0.106826 | 6.933606 |
| Lasso | 4.641589 | 10.091074 | 0.172147 | 10.397703 |
| Lasso | 27.825594 | 14.522490 | 0.386821 | 14.963238 |
| Lasso | 166.810054 | 14.522490 | 0.386821 | 14.963238 |
| Lasso | 1000.000000 | 14.522490 | 0.386821 | 14.963238 |
| ElasticNet | 0.000100 | 6.022747 | 0.079540 | 6.126551 |
| ElasticNet | 0.000599 | 6.022404 | 0.079969 | 6.126309 |
| ElasticNet | 0.003594 | 6.022927 | 0.082296 | 6.127045 |
| ElasticNet | 0.021544 | 6.064565 | 0.091240 | 6.172272 |
| ElasticNet | 0.129155 | 6.366300 | 0.101462 | 6.492258 |
| ElasticNet | 0.774264 | 7.533000 | 0.130957 | 7.750688 |
| ElasticNet | 4.641589 | 11.845697 | 0.298455 | 12.230551 |
| ElasticNet | 27.825594 | 14.522490 | 0.386821 | 14.963238 |
| ElasticNet | 166.810054 | 14.522490 | 0.386821 | 14.963238 |
| ElasticNet | 1000.000000 | 14.522490 | 0.386821 | 14.963238 |

Exhaustive Ridge search sampled 10 configurations. Randomized forest search evaluated 20 configurations with three-fold CV and seed 42; no early stopping was used inside cross-validation or search.

## Tree ensemble diagnostics

The random forest OOB R² on ETA-fit is **0.810799**; its R² on the shared ETA-validation set is **0.817959**. XGBoost early stopping used the same ETA-validation split and selected best iteration **210**. Impurity importance favours features used for many/splitting gains, while permutation importance measures validation-score loss after shuffling; they can disagree because of correlated predictors and different importance definitions.

Random forest impurity importance:

| feature | importance |
| --- | --- |
| distance_km | 0.559066 |
| avg_prep_min | 0.128969 |
| distance_band_long | 0.085523 |
| distance_rain_km | 0.061982 |
| distance_band_short | 0.044197 |

Random forest validation permutation importance:

| feature | importance |
| --- | --- |
| distance_km | 11.059378 |
| restaurant_id | 2.679296 |
| weather | 2.046164 |
| order_ts | 0.784112 |
| city | 0.000152 |

## Final test evaluation and error analysis

Chosen model by ETA-validation RMSE: **Lasso** with `{"alpha": 0.021544346900318846}`. Test RMSE **5.967 min**, MAE **4.556 min**, and R² **0.8314**. A typical absolute error is about **3.8 minutes** (median absolute error).

Residual is actual minus predicted. Test residual mean: **-0.028 min**; sample standard deviation: **5.969 min**.

RMSE by city:

| city | rmse_minutes |
| --- | --- |
| Bengaluru | 6.097287 |
| Delhi | 5.628717 |
| Hyderabad | 6.356748 |
| Mumbai | 5.789316 |
| Pune | 5.988052 |

Distance bands use short ≤3 km, medium >3 to 8 km, and long >8 km. Missing distances are excluded from these bands and shown separately.

| segment | n | rmse_minutes | residual_std_minutes |
| --- | --- | --- | --- |
| short (≤3 km) | 935 | 5.117785 | 5.107116 |
| medium (>3–8 km) | 1156 | 5.590520 | 5.592792 |
| long (>8 km) | 199 | 6.374923 | 6.388663 |
| distance missing | 102 | 12.707432 | 12.619121 |

Distance-band RMSEs show a widening pattern with distance in this test run. Present estimates with appropriate uncertainty, especially for the least reliable segment identified above.

The model learns historical associations and can be less accurate when traffic, weather, restaurant operations, or demand differ from the training period.
The least reliable reported segment is distance missing by RMSE; missing-distance orders cannot be segmented by trip length.

## Experiment log and artefact

The experiment log contains 68 runs and records the SHA-256 of `data/train.csv` (d978abb41d0d52fada4fa8eadde7bc6c518dc391cf766c077ce9de2e666fa504). All test columns are blank except the single `FINAL` row. `val_rmse` is always calculated on the shared validation set from a fit on ETA-fit; the FINAL value is from the selected configuration before full-training refit.

Saved pipeline: `models/eta_pipeline.joblib`; size **3,436 bytes** (0.00 MiB); SHA-256 **`cfa345c527fc1d6ab7acc6313098e9bdc07c3544a1fc39abc2f64cd478972627`**. It was reloaded and used to predict five rows from `data/test.csv`. Never load a model file from an untrusted source.

Runtime: 93.8 seconds.
