# Part C Customer Intelligence

## Task 1: Customer segmentation metrics

Input rows: 1800. Features were standardized with StandardScaler in this order: monthly_orders, avg_order_value_inr, promo_share, late_night_share. KMeans used n_init=10 and random_state=42 for K=2 through K=7.

The exact Euclidean pairwise distance matrix was computed once from standardized features and reused for every K. Dunn index is the minimum inter-cluster point distance divided by the maximum intra-cluster point distance; no centroid approximation was used.

| K | WCSS (inertia) | Exact Dunn index | Minimum cluster size |
|---:|---:|---:|---:|
| 2 | 3587.042519 | 0.174048 | 842 |
| 3 | 900.642647 | 0.334182 | 338 |
| 4 | 811.790502 | 0.010842 | 338 |
| 5 | 741.751326 | 0.013770 | 296 |
| 6 | 702.148664 | 0.028165 | 235 |
| 7 | 667.213076 | 0.028165 | 171 |

Elbow evidence: the maximum-distance-to-endpoint-chord estimate is K=3. Dunn evidence: the highest exact Dunn index is at K=3 (0.334182). User-approved K=3 for Task 2. Personal justification: to be provided by the user.

## Task 2: Segment profiles and PCA

Approved K=3 was reproduced with Step 1's standardization function, feature order, n_init=10, and random_state=42. Only K=3 was fitted; the K=2-7 sweep was not repeated. Recreated WCSS=900.642647, matching the approved Step 1 result. Assertions passed: total customers=1800, three nonempty segments, and all profile counts sum to 1,800.

### Segment profiles: means in original units

| Segment | Customers | monthly_orders | avg_order_value_inr | promo_share | late_night_share |
|---:|---:|---:|---:|---:|---:|
| 1 | 338 | 5.0760 | 647.2679 | 0.1501 | 0.4016 |
| 2 | 842 | 3.0630 | 280.6185 | 0.1008 | 0.0545 |
| 3 | 620 | 9.0079 | 421.3138 | 0.4508 | 0.0974 |

### Approved business names and actions

| Segment | Approved business name | Evidence from actual profile | Approved action |
|---:|---|---|---|
| 1 | Premium Late-Night Customers | Highest average order value (INR 647.2679) and late-night share (0.4016). | Improve late-night restaurant availability and delivery capacity. |
| 2 | Occasional Budget Customers | Lowest monthly order frequency (3.0630) and average order value (INR 280.6185). | Introduce affordable meal bundles to encourage repeat orders. |
| 3 | Frequent Promotion-Driven Customers | Highest monthly order frequency (9.0079) and promotion share (0.4508). | Offer frequency-based loyalty rewards to encourage retention. |
### PCA on the same four standardized features

Explained variance:

| Component | Explained variance ratio | Cumulative ratio |
|---|---:|---:|
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

Minimum components retaining at least 95% of variance: **3**.

K=3 centroid coordinates in PC1/PC2:

| Segment | PC1 | PC2 |
|---:|---:|---:|
| 1 | 1.433960 | 2.230463 |
| 2 | -1.510578 | 0.039807 |
| 3 | 1.269723 | -1.270023 |

PCA limitation evidence (two sentences): The PC1-PC2 projection retains 93.9% of total variance, so 6.1% of variation is not visible in two dimensions. PCA maximizes overall variance without using cluster labels, so separation or overlap in the projection does not by itself validate segment quality.


### Manual execution record

User-confirmed VS Code terminal command: `& $py scripts\partC_segment_profiles_pca_step2.py`. The user reported successful execution. Non-fatal warning: `UserWarning: X has feature names, but StandardScaler was fitted without feature names`. The scaler's fitted order is inherited from Step 1: monthly_orders, avg_order_value_inr, promo_share, late_night_share.

## Task 3: Order anomaly detection
Manual VS Code execution: PASS (user-confirmed; numerical results verified and accepted).
Command: & $py scripts\partC_anomaly_detection_step3.py

Evaluated 11960 retained cleaned orders after combining the pre-imputation train/test splits. The five required numeric features were median-imputed once using the combined data. Truth labels were loaded only after all methods were fit and used for evaluation. No orders or outlier baskets were removed.

Z-score flags use |population z| > 3 on order_value_inr; IQR flags use the standard 1.5-IQR fences; Isolation Forest uses contamination=0.01, random_state=42, and exactly items, order_value_inr, distance_km, prep_time_min, rider_load.

| Method | Flagged | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Z-score (|z| > 3) | 120 | 120 | 0 | 0 | 11840 | 1.000000 | 1.000000 | 1.000000 |
| IQR (1.5 × IQR) | 156 | 120 | 36 | 0 | 11804 | 0.769231 | 1.000000 | 0.869565 |
| Isolation Forest | 120 | 119 | 1 | 1 | 11839 | 0.991667 | 0.991667 | 0.991667 |


## Task 4: Anomaly contamination sensitivity

Reused Step 3 combined-data preparation and retained 11,960 orders. The five Step 3 features and combined median imputation were reused. Truth IDs were loaded after all three Isolation Forest fits; labels were used only for evaluation and post-fit distribution evidence. Each fit used random_state=42 with other Isolation Forest parameters unchanged.

| Contamination | Flagged | TP | FP | FN | TN | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.005 | 60 | 60 | 0 | 60 | 11840 | 1.000000 | 0.500000 | 0.666667 |
| 0.01 | 120 | 119 | 1 | 1 | 11839 | 0.991667 | 0.991667 | 0.991667 |
| 0.02 | 240 | 120 | 120 | 0 | 11720 | 0.500000 | 1.000000 | 0.666667 |

Step 3 Z-score result retained unchanged: F1=1.000000.

Evidence for the user's deployment recommendation (not a final recommendation):

Previously verified Step 3 Z-score F1 remains 1.000000. Part A order_value_inr skewness was 11.179683 before log1p and 0.580436 after log1p (n=9,568). On these 11,960 cleaned orders, all-order mean/SD were 1019.228/2721.371, versus normal-only mean/SD 758.641/432.479; normal maximum was INR 2738.00, while the lowest truth-anomaly value was INR 14264.00. Value ranges overlap: False. These are observed synthetic-data diagnostics; final method interpretation is reserved for the user.


### Approved deployment recommendation

Z-score achieved 100% precision, recall and F1; Isolation Forest at 0.01 achieved 99.17% for all three. I prefer Isolation Forest’s five-feature approach—items, order value, distance, preparation time and rider load—to detect unusual operational combinations beyond order value alone. Strong positive skew (11.179683) and inflation of mean and standard deviation—from 758.641/432.479 (normal-only) to 1019.228/2721.371 overall—create masking risk. Yet Z-score had no masking-related failures: it detected all 120 anomalies with zero false positives and zero false negatives. Its perfect result reflects no overlap: normal values maxed at 2738; anomalies started at 14264. IF at 0.005 missed 60; at 0.02 it produced 120 false positives. At 0.01, it had one false positive and one miss. Validate this production preference on representative live data.


## Task 5: Item-based restaurant recommendations

Full user-restaurant matrix: 2996 users × 80 restaurants; 19694 observed ratings; sparsity=91.7832%.
Evaluation used a random 20% rating holdout (random_state=42). User means and item-item cosine similarities for held-out evaluation were fitted using training ratings only; unrated training entries were represented as zero. Matrix orientation was users × restaurants.
Prediction uses at most 10 restaurants rated by the user with strictly positive similarity, ordered by descending similarity then ascending restaurant_id. Exact formula: user mean + sum(similarity × centred rating) / sum(abs(similarity)). If none, use the user training mean; if the user has no training ratings, use the global training mean.
Held-out global-mean baseline RMSE=1.175105; item-based RMSE=1.005450.
After held-out RMSE evaluation, a separate model was refit on all interactions.csv ratings for final recommendations only. All restaurants rated by each user anywhere in interactions.csv were excluded. Recommendations were ranked by predicted rating rounded to six decimals (descending), with ties broken by ascending restaurant_id.

| User | Rank | Restaurant ID | Predicted rating |
|---:|---:|---:|---:|
| 1 | 1 | 71 | 2.469076 |
| 1 | 2 | 58 | 2.343936 |
| 1 | 3 | 56 | 2.288605 |
| 1 | 4 | 46 | 2.282392 |
| 1 | 5 | 6 | 2.278685 |
| 2 | 1 | 42 | 4.781524 |
| 2 | 2 | 68 | 4.723649 |
| 2 | 3 | 10 | 4.698831 |
| 2 | 4 | 8 | 4.680101 |
| 2 | 5 | 59 | 4.644614 |
| 3 | 1 | 1 | 4.000000 |
| 3 | 2 | 11 | 4.000000 |
| 3 | 3 | 12 | 4.000000 |
| 3 | 4 | 13 | 4.000000 |
| 3 | 5 | 14 | 4.000000 |




### Approved sparsity-based RMSE interpretation

The matrix is 91.7832% sparse (8.2168% observed). On the same held-out ratings, item-based collaborative filtering RMSE was 1.005450 versus 1.175105 for the global-mean baseline, a 14.44% reduction. This supports the item-based predictor on this split despite sparse observations; it is evidence from a synthetic rating panel, not proof of live performance.
