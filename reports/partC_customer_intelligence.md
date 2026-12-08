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