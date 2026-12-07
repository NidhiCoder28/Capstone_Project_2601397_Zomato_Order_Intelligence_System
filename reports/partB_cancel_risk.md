# Part B Stage 2 — Cancellation-risk classification

## Task 9: Framing and imbalance diagnostics

The positive class is `cancelled = 1`; the negative class is `cancelled = 0`.

| Split | Not cancelled (0) | Cancelled (1) | Total | Positive rate |
|---|---:|---:|---:|---:|
| Training | 8,942 | 626 | 9,568 | 6.5426% |
| Test | 2,235 | 157 | 2,392 | 6.5635% |

A dummy classifier that always predicts “not cancelled” has training accuracy **93.4574%** and test accuracy **93.4365%**, while it identifies none of the cancelled orders. The no-skill precision-recall baseline equals the positive-class rate: **0.0654** on training and **0.0656** on test.

Accuracy is a poor headline metric because the majority class makes a model that misses every cancellation appear over 93% accurate, while ROC-AUC can look strong even when precision among the rare cancellation alerts is low. Precision-recall AUC is preferred because it focuses on precision and recall for the cancellation class, and its no-skill baseline makes the effect of the rare positive rate clear.

## Task 10: Leakage audit with evidence

A single plain `LogisticRegression()` was fit on the training split using the Stage 1 feature construction plus `refund_issued` and actual `delivery_time_min`. Its test ROC-AUC was **0.995340**. This is a leakage demonstration only: test data was used only to report this requested diagnostic figure, not to select the leak-free model or its settings.

Both fields must be excluded from an order-time prediction. `refund_issued` records a later refund decision or outcome and is not known when an order is placed. `delivery_time_min` is the actual delivery duration, which exists only after delivery; using it would give the classifier hindsight about the order's eventual outcome. The high diagnostic ROC-AUC is consistent with these post-order fields carrying information that would not be available to an operating order-time model.

The following leakage register defines inputs for the remaining Stage 2 modelling. `build_features(df, freq_counts)` supplies the same leak-free Stage 1 serving features; post-order fields and audit-only columns are not passed to later models.

| `orders.csv` column | Stage 2 decision and reason |
|---|---|
| `order_id` | Exclude: unique row identifier with no reusable order-time signal. |
| `customer_id` | Exclude: customer identity is unnecessary for the order-time model and may not generalize to new customers. |
| `restaurant_id` | Use through the Stage 1 training-only restaurant-frequency feature; unseen IDs map to zero. |
| `order_ts` | Use only to derive order hour, peak-hour, and cyclical hour features. |
| `city` | Use: known when the order is placed. |
| `items` | Use: order contents are known at checkout. |
| `order_value_inr` | Use: order value is known when the order is submitted. |
| `distance_km` | Use: delivery distance is available from the order destination and restaurant location. |
| `prep_time_min` | Exclude: this is the recorded preparation duration, not a pre-order preparation-time estimate; it is only known after preparation is complete. |
| `rider_load` | Exclude: this is the recorded realized rider workload, not an order-time workload snapshot; it is unavailable when the order is placed. |
| `weather` | Use: weather at order time is an available predictor in this dataset. |
| `payment_mode` | Use: the selected payment method is available when the order is submitted. |
| `promo_used` | Use: promotion use is known at checkout. |
| `delivery_time_min` | Exclude: actual delivery duration is observed only after delivery and would leak post-order information. |
| `cancelled` | Target only: 1 is the positive class; never use it as an input feature. |
| `refund_issued` | Exclude: refund status is a post-order decision or outcome and is unavailable at order time. |
| `is_value_outlier` | Exclude: Part A audit flag, not a serving-time business feature. |

## Task 11: Logistic regression

Both classifiers use the leak-free Stage 1 feature construction and the fixed Part A split. The first uses scikit-learn's default `LogisticRegression()` settings. The second uses `LogisticRegression(class_weight="balanced")`, which weights classes inversely to their frequencies; the learned class weights are **0.535003** for class 0 and **7.642173** for class 1. All other estimator settings are left at their defaults. Test metrics below are reporting figures at threshold 0.5, not model-selection results.

Confusion matrices use rows for actual classes `[0, 1]` and columns for predicted classes `[0, 1]`:

**Default logistic regression**

```text
[[2232, 3],
 [153, 4]]
```

At threshold 0.5, precision **0.571429**, recall **0.025478**, F1 **0.048780**. The default classifier flags only 7 orders; it finds 4 of 157 cancellations and misses 153.

**Class-weighted logistic regression**

```text
[[1642, 593],
 [62, 95]]
```

At threshold 0.5, precision **0.138081**, recall **0.605096**, F1 **0.224852**. Class weighting finds 95 of 157 cancellations and misses 62, while producing 593 false positives.

For each model, precision, recall, and F1 were calculated directly from the confusion-matrix cells and asserted equal to scikit-learn's metric functions. The executable check is in `scripts/partB_cancel_risk_threshold_metrics_step11.py`:

```python
tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
precision_hand = tp / (tp + fp) if tp + fp else 0.0
recall_hand = tp / (tp + fn) if tp + fn else 0.0
f1_hand = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
library_metrics = [
    precision_score(y_true, y_pred, zero_division=0),
    recall_score(y_true, y_pred, zero_division=0),
    f1_score(y_true, y_pred, zero_division=0),
]
assert np.allclose(
    [precision_hand, recall_hand, f1_hand], library_metrics, rtol=0, atol=1e-15
)
```

The assertion passed for both fitted models. The table compares class predictions with probabilities: probabilities are continuous scores, while the class is 1 only when the score reaches 0.5.

| Order ID | Actual cancelled | Default probability | Default class at 0.5 | Balanced probability | Balanced class at 0.5 |
|---:|---:|---:|---:|---:|---:|
| 102681 | 0 | 0.016962 | 0 | 0.174007 | 0 |
| 106572 | 0 | 0.162710 | 0 | 0.748800 | 1 |
| 108325 | 0 | 0.056790 | 0 | 0.464074 | 0 |
| 108258 | 0 | 0.025047 | 0 | 0.252292 | 0 |
| 107843 | 1 | 0.075601 | 0 | 0.566549 | 1 |

## Task 12: Resampling inside the validation loop

All five approaches were scored on the same five stratified folds (`shuffle=True`, `random_state=42`) of `data/train.csv`. This comparison did not load or score `data/test.csv`. Precision, recall, and F1 use each estimator's class predictions at its default 0.5 probability threshold. PR-AUC is reported as average precision. The table reports fold means and the sample standard deviation (ddof=1) across folds for PR-AUC.

SMOTE is placed after fold-fitted feature construction and preprocessing in an `imblearn.pipeline.Pipeline`. Its `fit_resample` therefore sees only each training fold; validation folds are transformed and scored without resampling. The logistic-regression pipelines use `drop="first"`; tree pipelines use full one-hot encoding. XGBoost uses the training-label ratio `scale_pos_weight = n_negative / n_positive = 14.284345` (8942 / 626).

| approach | mean_precision | mean_recall | mean_F1 | mean_PR_AUC | PR_AUC_fold_SD | mean_ROC_AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic regression (default) | 0.480000 | 0.027137 | 0.051314 | 0.221377 | 0.036781 | 0.754325 |
| Logistic regression (class_weight=balanced) | 0.141435 | 0.656546 | 0.232691 | 0.217622 | 0.035629 | 0.754033 |
| Logistic regression (SMOTE in-fold) | 0.139844 | 0.650171 | 0.230119 | 0.215774 | 0.035786 | 0.751021 |
| Random forest (class_weight=balanced) | 0.000000 | 0.000000 | 0.000000 | 0.183280 | 0.037231 | 0.716775 |
| XGBoost (scale_pos_weight) | 0.227726 | 0.190070 | 0.206808 | 0.160929 | 0.022241 | 0.672824 |

Best by the specified mean cross-validated PR-AUC: **Logistic regression (default)** (mean **0.221377**). The runner-up is **Logistic regression (class_weight=balanced)** (mean **0.217622**). Their mean difference is **0.003755**; the larger of their fold PR-AUC standard deviations is **0.036781**. The difference is less than one fold standard deviation, so this is a near-tie; the best approach is still selected by the stated mean-PR-AUC criterion.

Per-fold PR-AUC values:

| approach | fold | PR_AUC |
| --- | --- | --- |
| Logistic regression (default) | 1 | 0.252778 |
| Logistic regression (default) | 2 | 0.253793 |
| Logistic regression (default) | 3 | 0.236740 |
| Logistic regression (default) | 4 | 0.183112 |
| Logistic regression (default) | 5 | 0.180460 |
| Logistic regression (class_weight=balanced) | 1 | 0.248915 |
| Logistic regression (class_weight=balanced) | 2 | 0.243701 |
| Logistic regression (class_weight=balanced) | 3 | 0.237765 |
| Logistic regression (class_weight=balanced) | 4 | 0.180886 |
| Logistic regression (class_weight=balanced) | 5 | 0.176842 |
| Logistic regression (SMOTE in-fold) | 1 | 0.248580 |
| Logistic regression (SMOTE in-fold) | 2 | 0.245263 |
| Logistic regression (SMOTE in-fold) | 3 | 0.230379 |
| Logistic regression (SMOTE in-fold) | 4 | 0.179168 |
| Logistic regression (SMOTE in-fold) | 5 | 0.175483 |
| Random forest (class_weight=balanced) | 1 | 0.185376 |
| Random forest (class_weight=balanced) | 2 | 0.235261 |
| Random forest (class_weight=balanced) | 3 | 0.194637 |
| Random forest (class_weight=balanced) | 4 | 0.167416 |
| Random forest (class_weight=balanced) | 5 | 0.133707 |
| XGBoost (scale_pos_weight) | 1 | 0.168547 |
| XGBoost (scale_pos_weight) | 2 | 0.190699 |
| XGBoost (scale_pos_weight) | 3 | 0.167346 |
| XGBoost (scale_pos_weight) | 4 | 0.143136 |
| XGBoost (scale_pos_weight) | 5 | 0.134916 |

## Task 13: Interpretable tree and pruning

The unpruned reference is a Gini decision tree with no depth or leaf-size restriction (`max_depth=None`, `min_samples_leaf=1`). The pruned tree uses `max_depth=5` and `min_samples_leaf=10`, selected by mean average precision (PR-AUC) over five stratified folds of `data/train.csv` (`shuffle=True`, `random_state=42`). The test set was not used to select these settings; it was read only after selection for the requested test PR-AUC figures.

| Tree | Training PR-AUC | Test PR-AUC | Train–test gap |
|---|---:|---:|---:|
| Unpruned | 1.000000 | 0.073192 | 0.926808 |
| Pruned | 0.250174 | 0.138540 | 0.111634 |

The train–test PR-AUC gap decreased by **0.815173** after pruning.

The training root has class counts 8942 for class 0 and 626 for class 1, giving proportions 0.93457358 and 0.06542642. By hand, root Gini is `1 - sum(p_k**2)` = **0.122291609574**. The library root impurities are **0.122291609574** (unpruned) and **0.122291609574** (pruned); both `assert_allclose` checks passed with absolute tolerance 1e-9.

The shared preprocessing pipeline scales numeric inputs before fitting the tree, so numeric thresholds in the printed rules are standardized values (in standard-deviation units), not raw kilometres, INR, or minutes; one-hot indicators remain 0/1.

Pruned tree rules (exported to a maximum depth of 4):

```text
|--- distance_km <= 1.291
|   |--- payment_mode_cod <= 0.500
|   |   |--- order_value_inr <= 0.041
|   |   |   |--- distance_km <= 0.914
|   |   |   |   |--- distance_rain_km <= 1.542
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- distance_rain_km >  1.542
|   |   |   |   |   |--- class: 0
|   |   |   |--- distance_km >  0.914
|   |   |   |   |--- hour_sin <= 1.705
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- hour_sin >  1.705
|   |   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.041
|   |   |   |--- weather_heavy_rain <= 0.500
|   |   |   |   |--- distance_km <= 0.065
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- distance_km >  0.065
|   |   |   |   |   |--- class: 0
|   |   |   |--- weather_heavy_rain >  0.500
|   |   |   |   |--- avg_prep_min <= -0.967
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- avg_prep_min >  -0.967
|   |   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.500
|   |   |--- order_value_inr <= 0.066
|   |   |   |--- weather_heavy_rain <= 0.500
|   |   |   |   |--- avg_prep_min <= -2.158
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- avg_prep_min >  -2.158
|   |   |   |   |   |--- class: 0
|   |   |   |--- weather_heavy_rain >  0.500
|   |   |   |   |--- distance_km <= 0.464
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- distance_km >  0.464
|   |   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.066
|   |   |   |--- weather_heavy_rain <= 0.500
|   |   |   |   |--- order_value_inr <= 0.070
|   |   |   |   |   |--- class: 1
|   |   |   |   |--- order_value_inr >  0.070
|   |   |   |   |   |--- class: 0
|   |   |   |--- weather_heavy_rain >  0.500
|   |   |   |   |--- order_value_inr <= 0.124
|   |   |   |   |   |--- class: 1
|   |   |   |   |--- order_value_inr >  0.124
|   |   |   |   |   |--- class: 0
|--- distance_km >  1.291
|   |--- order_value_inr <= -0.045
|   |   |--- payment_mode_cod <= 0.500
|   |   |   |--- distance_km <= 2.194
|   |   |   |   |--- distance_rain_km <= 2.990
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- distance_rain_km >  2.990
|   |   |   |   |   |--- class: 0
|   |   |   |--- distance_km >  2.194
|   |   |   |   |--- promo_used <= 0.437
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- promo_used >  0.437
|   |   |   |   |   |--- class: 0
|   |   |--- payment_mode_cod >  0.500
|   |   |   |--- weather_heavy_rain <= 0.500
|   |   |   |   |--- hour <= 0.296
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- hour >  0.296
|   |   |   |   |   |--- class: 0
|   |   |   |--- weather_heavy_rain >  0.500
|   |   |   |   |--- class: 0
|   |--- order_value_inr >  -0.045
|   |   |--- weather_heavy_rain <= 0.500
|   |   |   |--- payment_mode_cod <= 0.500
|   |   |   |   |--- hour_sin <= -0.780
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- hour_sin >  -0.780
|   |   |   |   |   |--- class: 0
|   |   |   |--- payment_mode_cod >  0.500
|   |   |   |   |--- city_Mumbai <= 0.500
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- city_Mumbai >  0.500
|   |   |   |   |   |--- class: 1
|   |   |--- weather_heavy_rain >  0.500
|   |   |   |--- restaurant_frequency <= -0.221
|   |   |   |   |--- class: 1
|   |   |   |--- restaurant_frequency >  -0.221
|   |   |   |   |--- distance_rain_km <= 3.538
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- distance_rain_km >  3.538
|   |   |   |   |   |--- class: 0
```

Training-only pruning candidate results:

| max_depth | min_samples_leaf | mean_CV_PR_AUC | fold_PR_AUC_SD |
| --- | --- | --- | --- |
| 3 | 10 | 0.147706 | 0.019719 |
| 3 | 20 | 0.146763 | 0.018870 |
| 3 | 40 | 0.146130 | 0.014333 |
| 4 | 10 | 0.161444 | 0.018695 |
| 4 | 20 | 0.159889 | 0.016933 |
| 4 | 40 | 0.156312 | 0.007722 |
| 5 | 10 | 0.168045 | 0.028468 |
| 5 | 20 | 0.157086 | 0.012794 |
| 5 | 40 | 0.156335 | 0.008268 |
| 6 | 10 | 0.156648 | 0.022496 |
| 6 | 20 | 0.154492 | 0.012731 |
| 6 | 40 | 0.159653 | 0.012008 |
| 8 | 10 | 0.144355 | 0.022092 |
| 8 | 20 | 0.145888 | 0.014817 |
| 8 | 40 | 0.153548 | 0.011441 |

## Task 14: Threshold tuning by business cost

The selected Step 12 approach is **Logistic regression (default)**. Its probabilities for every training order were generated out of fold with five stratified folds (`shuffle=True`, `random_state=42`), reusing the Step 12 fold construction. The test set was not used to choose the threshold. For each of the 91 thresholds from 0.05 through 0.95, predictions use `probability >= threshold`; expected cost per 1,000 orders is `(120 × FN + 15 × FP) / number of orders × 1,000`. Exact cost ties are resolved by taking the lowest threshold.

| Selected threshold | Training OOF cost (INR / 1,000 orders) |
|---:|---:|
| 0.12 | 6043.582776 |

Training out-of-fold cost sweep:

| Threshold | False negatives | False positives | Cost (INR / 1,000 orders) |
|---:|---:|---:|---:|
| 0.05 | 161 | 3419 | 7379.285117 |
| 0.06 | 191 | 2780 | 6753.762542 |
| 0.07 | 233 | 2309 | 6542.119565 |
| 0.08 | 258 | 1941 | 6278.741639 |
| 0.09 | 275 | 1656 | 6045.150502 |
| 0.10 | 309 | 1396 | 6063.963211 |
| 0.11 | 334 | 1198 | 6067.098662 |
| 0.12 | 355 | 1015 | 6043.582776 |
| 0.13 | 374 | 870 | 6054.556856 |
| 0.14 | 397 | 751 | 6156.459030 |
| 0.15 | 413 | 663 | 6219.168060 |
| 0.16 | 436 | 581 | 6379.076087 |
| 0.17 | 455 | 502 | 6493.520067 |
| 0.18 | 465 | 448 | 6534.280936 |
| 0.19 | 477 | 397 | 6604.828595 |
| 0.20 | 486 | 356 | 6653.428094 |
| 0.21 | 504 | 316 | 6816.471572 |
| 0.22 | 512 | 286 | 6869.774247 |
| 0.23 | 519 | 258 | 6913.670569 |
| 0.24 | 522 | 235 | 6915.238294 |
| 0.25 | 526 | 210 | 6926.212375 |
| 0.26 | 534 | 187 | 6990.489130 |
| 0.27 | 536 | 167 | 6984.218227 |
| 0.28 | 539 | 146 | 6988.921405 |
| 0.29 | 542 | 136 | 7010.869565 |
| 0.30 | 547 | 125 | 7056.333612 |
| 0.31 | 553 | 111 | 7109.636288 |
| 0.32 | 563 | 106 | 7227.215719 |
| 0.33 | 567 | 92 | 7255.434783 |
| 0.34 | 569 | 86 | 7271.112040 |
| 0.35 | 572 | 77 | 7294.627926 |
| 0.36 | 576 | 72 | 7336.956522 |
| 0.37 | 579 | 65 | 7363.607860 |
| 0.38 | 582 | 58 | 7390.259197 |
| 0.39 | 586 | 50 | 7427.884615 |
| 0.40 | 588 | 46 | 7446.697324 |
| 0.41 | 591 | 45 | 7482.755017 |
| 0.42 | 593 | 42 | 7503.135452 |
| 0.43 | 596 | 38 | 7534.489967 |
| 0.44 | 599 | 35 | 7567.412207 |
| 0.45 | 599 | 32 | 7562.709030 |
| 0.46 | 602 | 30 | 7597.198997 |
| 0.47 | 603 | 26 | 7603.469900 |
| 0.48 | 605 | 21 | 7620.714883 |
| 0.49 | 607 | 20 | 7644.230769 |
| 0.50 | 609 | 18 | 7666.178930 |
| 0.51 | 610 | 18 | 7678.720736 |
| 0.52 | 611 | 16 | 7688.127090 |
| 0.53 | 613 | 15 | 7711.642977 |
| 0.54 | 614 | 15 | 7724.184783 |
| 0.55 | 615 | 13 | 7733.591137 |
| 0.56 | 615 | 13 | 7733.591137 |
| 0.57 | 615 | 13 | 7733.591137 |
| 0.58 | 616 | 11 | 7742.997492 |
| 0.59 | 617 | 11 | 7755.539298 |
| 0.60 | 618 | 10 | 7766.513378 |
| 0.61 | 619 | 9 | 7777.487458 |
| 0.62 | 620 | 8 | 7788.461538 |
| 0.63 | 620 | 7 | 7786.893813 |
| 0.64 | 620 | 6 | 7785.326087 |
| 0.65 | 621 | 5 | 7796.300167 |
| 0.66 | 621 | 4 | 7794.732441 |
| 0.67 | 621 | 3 | 7793.164716 |
| 0.68 | 621 | 3 | 7793.164716 |
| 0.69 | 621 | 3 | 7793.164716 |
| 0.70 | 621 | 3 | 7793.164716 |
| 0.71 | 621 | 3 | 7793.164716 |
| 0.72 | 622 | 2 | 7804.138796 |
| 0.73 | 623 | 1 | 7815.112876 |
| 0.74 | 623 | 1 | 7815.112876 |
| 0.75 | 624 | 1 | 7827.654682 |
| 0.76 | 625 | 1 | 7840.196488 |
| 0.77 | 625 | 0 | 7838.628763 |
| 0.78 | 625 | 0 | 7838.628763 |
| 0.79 | 625 | 0 | 7838.628763 |
| 0.80 | 625 | 0 | 7838.628763 |
| 0.81 | 625 | 0 | 7838.628763 |
| 0.82 | 625 | 0 | 7838.628763 |
| 0.83 | 625 | 0 | 7838.628763 |
| 0.84 | 625 | 0 | 7838.628763 |
| 0.85 | 625 | 0 | 7838.628763 |
| 0.86 | 626 | 0 | 7851.170569 |
| 0.87 | 626 | 0 | 7851.170569 |
| 0.88 | 626 | 0 | 7851.170569 |
| 0.89 | 626 | 0 | 7851.170569 |
| 0.90 | 626 | 0 | 7851.170569 |
| 0.91 | 626 | 0 | 7851.170569 |
| 0.92 | 626 | 0 | 7851.170569 |
| 0.93 | 626 | 0 | 7851.170569 |
| 0.94 | 626 | 0 | 7851.170569 |
| 0.95 | 626 | 0 | 7851.170569 |

After fixing the threshold, the selected pipeline was fitted on the full training split and evaluated on the test split. Test results are reporting figures only.

| Test cutoff | Cost (INR / 1,000 orders) | Recall | Precision | Confusion matrix `[[TN, FP], [FN, TP]]` |
|---:|---:|---:|---:|---|
| Selected 0.12 | 6709.866221 | 0.350318 | 0.177994 | `[[1981, 254],
 [102, 55]]` |
| 0.50 | 7694.397993 | 0.025478 | 0.571429 | `[[2232, 3],
 [153, 4]]` |

The selected threshold and its training-only selection details are saved in `models/cancel_threshold.json`. No threshold was selected or changed using test results.

## Task 15: Explanation with SHAP

Step 12 selected default logistic regression by mean cross-validated PR-AUC, so XGBoost was fitted separately for this task as the required tree-based explainer. It used the Step 12 XGBoost settings and the training-label ratio `scale_pos_weight = n_negative / n_positive = 14.28434505` (8942 / 626); it was fit on `data/train.csv` only. No model settings or thresholds were selected with test data. The global ranking below uses mean absolute SHAP values across training rows; the three local explanations use only the requested test orders. SHAP values and the base value are in raw log-odds units for the cancelled class, not probabilities. These are model explanations, not evidence that a feature causes cancellation.

| Rank | Feature | Mean absolute SHAP value (log-odds) |
|---:|---|---:|
| 1 | `distance_km` | 0.94097668 |
| 2 | `order_value_inr` | 0.83724779 |
| 3 | `payment_mode_cod` | 0.46998581 |
| 4 | `avg_prep_min` | 0.42859647 |
| 5 | `promo_used` | 0.38364428 |

The TreeExplainer additivity check for each displayed order uses **all transformed features**: base value plus the full SHAP sum must equal `XGBClassifier.predict(..., output_margin=True)` within `1e-4`. The table lists only the three largest absolute contributions for readability.

### Highest predicted risk

Test order `108775` has predicted cancellation risk **0.989156** (median test risk **0.034605**). The SHAP base value is **-0.03854299 log-odds**; its full SHAP sum reconstructs raw margin **+4.51327753** with absolute difference **2.31e-07**.

| Top feature contribution | SHAP contribution (log-odds) | Direction |
|---|---:|---|
| `weather_heavy_rain` | +2.01070380 | raises the model log-odds |
| `distance_km` | +1.53926075 | raises the model log-odds |
| `payment_mode_cod` | +0.98693317 | raises the model log-odds |

The model assigns this order a 98.9% cancellation risk; `weather_heavy_rain, distance_km, payment_mode_cod` push the score upward, so operations could prioritize a confirmation call for review..
### Nearest to median predicted risk

Test order `101951` has predicted cancellation risk **0.034569** (median test risk **0.034605**). The SHAP base value is **-0.03854299 log-odds**; its full SHAP sum reconstructs raw margin **-3.32961607** with absolute difference **7.45e-09**.

| Top feature contribution | SHAP contribution (log-odds) | Direction |
|---|---:|---|
| `order_value_inr` | -1.30568433 | lowers the model log-odds |
| `distance_rain_km` | +0.68328100 | raises the model log-odds |
| `distance_km` | -0.55256039 | lowers the model log-odds |

The model assigns this order a 3.5% cancellation risk; `distance_rain_km` push the score upward while `order_value_inr, distance_km` pull it downward, so this order is near the model's middle risk level, so it is not an extreme-risk case..
### Lowest predicted risk

Test order `103360` has predicted cancellation risk **0.000068** (median test risk **0.034605**). The SHAP base value is **-0.03854299 log-odds**; its full SHAP sum reconstructs raw margin **-9.60248280** with absolute difference **2.15e-06**.

| Top feature contribution | SHAP contribution (log-odds) | Direction |
|---|---:|---|
| `distance_km` | -1.71695149 | lowers the model log-odds |
| `promo_used` | -1.66591990 | lowers the model log-odds |
| `restaurant_frequency` | -1.64607346 | lowers the model log-odds |

The model assigns this order a 0.0% cancellation risk; `distance_km, promo_used, restaurant_frequency` pull the score downward, so this order is a lower-priority case for proactive confirmation based on this model..

## Task 16: Saved cancellation pipeline

The final Stage 2 pipeline uses **Logistic regression (default)**, the model selected by Step 12 mean cross-validated PR-AUC and used to select the Step 14 operating threshold. XGBoost was fitted separately for Step 15 explanations; it was not substituted for the selected model. The pipeline was refit on all **9,568 training rows** only. Its first step is the Stage 1 `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`; the following preprocessing and logistic-regression steps are fitted on training data. The training-derived restaurant-frequency mapping is stored inside the pipeline. The operating threshold remains separately stored in `models/cancel_threshold.json` and is **0.12**.

The saved artifact is `models/cancel_pipeline.joblib`, compressed with joblib level 3. Its size is **3,553 bytes (0.0034 MiB)**, below the 25 MB limit. SHA-256: `d592031f5e6b00c6d6bbc1e13fe55d26fe725795212144f4175c9c52db37ed1c`. The runner reloaded the artifact and verified it returns five finite test probabilities.

| Test order ID | Predicted cancellation probability | Class at saved threshold (0.12) |
|---:|---:|---:|
| 102681 | 0.016962 | 0 |
| 106572 | 0.162710 | 1 |
| 108325 | 0.056790 | 0 |
| 108258 | 0.025047 | 0 |
| 107843 | 0.075601 | 0 |

To reproduce this artifact and smoke check from the repository root, run `python scripts/partB_cancel_risk_saved_pipeline_step16.py` with the pinned project environment.

