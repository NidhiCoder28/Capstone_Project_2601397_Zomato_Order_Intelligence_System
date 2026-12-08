# Verification Log`r`n`r`nRecord exact commands and actual outputs here. Do not claim checks passed until they have been run.

## Synthetic data generator

Command, run from the repository root:

```powershell
.\.venv\Scripts\python.exe data/generate_data.py
```

Observed output:

```text
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
```

The supplied generator was copied from the capstone document unchanged. It created the six CSV files and two JSON files described in the brief under `data/`.

## Part C Task 1: Customer segmentation

Manual VS Code execution: PASS
Command: & $py scripts\partC_customer_segmentation_step1.py
Observed: 1,800 customer rows; StandardScaler features monthly_orders, avg_order_value_inr, promo_share, late_night_share; KMeans K=2–7, n_init=10, random_state=42; six finite WCSS and exact Dunn rows; all clusters nonempty. Joblib physical-core warning was non-fatal.
Actual metrics (WCSS / exact Dunn / minimum cluster size):
| K | WCSS | Exact Dunn | Minimum cluster size |
|---:|---:|---:|---:|
| 2 | 3587.042519 | 0.174048 | 842 |
| 3 | 900.642647 | 0.334182 | 338 |
| 4 | 811.790502 | 0.010842 | 338 |
| 5 | 741.751326 | 0.013770 | 296 |
| 6 | 702.148664 | 0.028165 | 235 |
| 7 | 667.213076 | 0.028165 | 171 |

Elbow evidence K=3; maximum exact Dunn K=3 (0.334182). Approved K=3. Personal justification is reserved for the user. Detailed report: reports/partC_customer_intelligence.md.
Step 2 dependencies: use K=3 and the Task 1 standardized feature order/reusable functions; retain the manual justification from the user.
## Part C Task 2: Segment profiles and PCA

Manual VS Code execution: PASS (user-confirmed).
Command: `& $py scripts\partC_segment_profiles_pca_step2.py`
Observed results: 1,800 customers, three nonempty segments; counts sum to 1,800. Approved K=3 reused from Step 1 with matching WCSS 900.642647. StandardScaler feature order inherited from Step 1: monthly_orders, avg_order_value_inr, promo_share, late_night_share. PCA ratios PC1–PC4: 0.534105, 0.404573, 0.033699, 0.027622; three components retain at least 95% variance. Actual segment profiles, approved business names/actions, centroid coordinates and limitation are recorded in `reports/partC_customer_intelligence.md`.
Non-fatal warning reported by user: `UserWarning: X has feature names, but StandardScaler was fitted without feature names`.