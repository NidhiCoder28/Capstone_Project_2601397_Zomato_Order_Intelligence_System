# Part A: Data Foundation and Statistical Audit

This report is populated by scripts/partA_clean_and_audit.py from generated data. Counts below are measured at run time.

<!-- CLEANING_AUDIT_START -->
## Cleaning, outlier, and imputation step log

| Step | Rows after step | Missing cells in distance_km, prep_time_min, rider_load, weather | Details |
|---|---:|---:|---|
| Raw input | 12,400 | 1,245 | Loaded with keep_default_na=False and na_values=['']; weather text NA remains text. |
| Cleaning step 1: remove exact duplicates | 12,000 | 1,200 | Removed 400 exact duplicate rows; kept the first occurrence. |
| Cleaning step 2: standardize strings | 12,000 | 1,440 | Trimmed strings, title-cased city, mapped Bangalore to Bengaluru, and converted 240 weather text NA values to missing. |
| Cleaning step 3: correct types | 12,000 | 1,440 | Converted order_value_inr to float and parsed 9,600 year-first plus 2,400 day-first timestamps with separate explicit formats. |
| Cleaning step 4: remove impossible values | 11,960 | 1,437 | Removed 25 rows with items == 0 and 15 rows with negative distance_km (40 unique rows total). Extreme baskets were retained. |
| Task 4: stratified 80/20 train/test split | 11,960 | 1,437 | Seed 42; train=9,568, test=2,392; missing values retained. |
| Task 4: flag value outliers (keep rows) | 11,960 | 1,437 | Training-only IQR fences: [-576.38, 2,040.62]; flagged train=113, test=46; no rows removed or capped. |
| Task 4: impute from training statistics | 11,960 | 0 | Numeric train medians and weather train mode (clear); remaining missing cells: train=0, test=0. |
<!-- CLEANING_AUDIT_END -->

<!-- VALIDATION_RESULTS_START -->
## Post-cleaning validation queries

| Check/query | Result |
|---|---|
| Raw order rows | 12,400 |
| Cleaned order rows | 11,960 |
| Duplicate rows after cleaning | 0 |
| Standardized city values | Bengaluru, Delhi, Hyderabad, Mumbai, Pune |
| Parsed timestamp range | 2026-01-01 11:03:00 through 2026-04-30 23:04:00 |
| Timestamp parse failures | 0 |
| order_value_inr dtype | float64 |
| Rows with items == 0 after cleaning | 0 |
| Rows with negative distance after cleaning | 0 |
| Missing cells after cleaning by audited column | {'distance_km': 479, 'prep_time_min': 360, 'rider_load': 359, 'weather': 239} |
| Train/test row counts | 9,568 / 2,392 |
| Value outlier flags (train/test) | 113 / 46 |
| Anomaly-truth IDs retained after cleaning | 120 / 120 |
| Retained anomaly items and INR values unchanged | yes |
| Rows with items > 6 after cleaning | 120 |
| Rows with value >= INR 14,000 after cleaning | 120 |
| Missing cells after imputation (train + test) | 0 |
<!-- VALIDATION_RESULTS_END -->

<!-- PARTA_JOIN_TABLES_START -->
## Part A task 5: restaurant and customer joins

- Imputed training rows before joins: 9,568.
- Restaurant left-join matches: 9,568; left_only: 0.
- Customer left-join matches: 9,568; left_only: 0.
- Both joins use many-to-one validation; customers.city was dropped so the order city remains the grouping field.

### Mean delivery time, order count, and cancellation rate by city and weather

| city | weather | mean_delivery_time_min | order_count | cancellation_rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.80 | 1,379 | 5.87% |
| Bengaluru | heavy_rain | 65.95 | 148 | 14.19% |
| Bengaluru | rain | 57.16 | 433 | 4.85% |
| Delhi | clear | 51.50 | 1,292 | 5.73% |
| Delhi | heavy_rain | 64.99 | 149 | 15.44% |
| Delhi | rain | 56.87 | 400 | 3.50% |
| Hyderabad | clear | 51.40 | 1,255 | 5.98% |
| Hyderabad | heavy_rain | 66.37 | 113 | 15.04% |
| Hyderabad | rain | 57.25 | 341 | 7.04% |
| Mumbai | clear | 52.06 | 1,497 | 6.75% |
| Mumbai | heavy_rain | 64.84 | 182 | 15.38% |
| Mumbai | rain | 56.93 | 423 | 5.20% |
| Pune | clear | 51.72 | 1,361 | 5.07% |
| Pune | heavy_rain | 66.96 | 167 | 16.17% |
| Pune | rain | 56.95 | 428 | 6.78% |

### Percentage of orders with delivery_time_min above 60 by city

| city | order_count | orders_over_60_min | percentage_over_60 |
| --- | --- | --- | --- |
| Bengaluru | 1,960 | 595 | 30.36% |
| Delhi | 1,841 | 563 | 30.58% |
| Hyderabad | 1,709 | 478 | 27.97% |
| Mumbai | 2,102 | 632 | 30.07% |
| Pune | 1,956 | 596 | 30.47% |

## NumPy comparison with pandas

- City percentage maximum absolute difference: 0; asserted at tolerance 1e-6.
- 5x3 mean delivery-time matrix maximum absolute difference: 6.39488462184e-14; asserted at tolerance 1e-6.

### NumPy percentage of orders over 60 minutes by city

| city | percentage_over_60 |
| --- | --- |
| Bengaluru | 30.357143% |
| Delhi | 30.581206% |
| Hyderabad | 27.969573% |
| Mumbai | 30.066603% |
| Pune | 30.470348% |

### NumPy 5x3 mean delivery-time matrix

Rows are cities in alphabetical order; columns are clear, rain, heavy_rain.

| city | clear | rain | heavy_rain |
| --- | --- | --- | --- |
| Bengaluru | 51.804206 | 57.157506 | 65.950000 |
| Delhi | 51.495046 | 56.870000 | 64.991275 |
| Hyderabad | 51.397291 | 57.250440 | 66.371681 |
| Mumbai | 52.058584 | 56.930969 | 64.841758 |
| Pune | 51.723880 | 56.950000 | 66.957485 |
<!-- PARTA_JOIN_TABLES_END -->

<!-- PARTA_EXPLORATION_START -->
## Exploratory analysis

Skewness and correlations below use the 9,568-row imputed training set only. The log transform is natural log1p. Correlations are Pearson coefficients over numeric predictors after the Part A enrichment joins; IDs, targets, refund_issued, and the derived outlier flag are excluded.

### Skewness before and after log1p

| Feature | Skewness before log1p | Skewness after log1p | Training rows |
| --- | --- | --- | --- |
| delivery_time_min | 0.742197 | -0.080525 | 9,568 |
| order_value_inr | 11.179683 | 0.580436 | 9,568 |

### Three numeric features most correlated with delivery_time_min

| Feature | Pearson correlation |
| --- | --- |
| distance_km | 0.785193 |
| prep_time_min | 0.363326 |
| avg_prep_min | 0.329223 |

## Data-quality dimensions

Affected-row counts below audit the 12,000 unique raw orders after exact-duplicate removal and before cleaning.

| Dimension | Concrete defect | Affected rows | Cleaning step |
| --- | --- | --- | --- |
| Accuracy | 25 rows have items == 0; 15 have negative distance_km. | 40 | Cleaning step 4 removes these impossible rows; extreme baskets are retained. |
| Completeness | Missing cells by field: distance_km=480, prep_time_min=360, rider_load=360, weather text NA=240. | 1,382 | Step 2 converts weather text NA to missing; Task 4 imputes with train-only statistics. |
| Consistency | 2,400 day-first timestamps, 1,438 noncanonical city strings, and 1,200 INR-formatted values. | 4,408 | Step 2 trims/standardizes city; step 3 parses both date formats and converts INR values. |
| Timeliness | 0 timestamps outside 2026-01-01 00:00 to 2026-04-30 23:59; 0 after 2026-12-03. | 0 | None found; no cleaning step required. |
<!-- PARTA_EXPLORATION_END -->

<!-- PARTA_HYPOTHESIS_TESTS_START -->
## Hypothesis tests (imputed training set)

All tests use data/train_imputed.csv only (n=9568); significance level α=0.05. Normality samples use seed 42 and contain 500 rows per weather group.

### 1. Clear versus rain delivery time

| Weather sample | Shapiro–Wilk W | p-value | Normality conclusion |
| --- | --- | --- | --- |
| Clear | 0.973362 | 6.77261e-08 | Reject normality |
| Rain | 0.948785 | 3.88685e-12 | Reject normality |

Both samples do not both pass the Shapiro–Wilk check at α=0.05; therefore the selected comparison is Mann–Whitney U test (two-sided). This follows the requested rule. The comparison uses all imputed training rows for clear and rain.

| H₀ | H₁ | Test | Statistic | p-value | α | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Clear and rain delivery-time distributions are the same. | Clear and rain delivery-time distributions differ. | Mann–Whitney U test (two-sided) | U=5.30281e+06 | 8.09122e-55 | 0.05 | Reject H₀: evidence that delivery-time distributions differ by weather. |

For test 1, a Type I error is concluding clear and rain delivery times differ when the null is true, while a Type II error is failing to detect a real difference when the null is false.

### 2. Delivery time across cities

Using the step 1 normality decision, the selected test is Kruskal–Wallis test. The Shapiro–Wilk checks rejected normality for both weather samples, so Kruskal–Wallis was selected instead of ANOVA. Kruskal–Wallis compares rank distributions, not means directly; the city means below are descriptive.

| H₀ | H₁ | Test | Statistic | p-value | α | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Delivery-time distributions are the same across all five cities. | At least one city has a different delivery-time distribution. | Kruskal–Wallis test | H=3.79606 | 0.434309 | 0.05 | Fail to reject H₀: the data do not support prioritizing one city over another for delivery-time changes. |

### 3. Payment mode and cancellation

Observed frequencies:

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1820 | 97 |
| cod | 1617 | 249 |
| upi | 4648 | 244 |
| wallet | 857 | 36 |

Expected frequencies under independence:

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1791.578 | 125.422 |
| cod | 1743.914 | 122.086 |
| upi | 4571.934 | 320.066 |
| wallet | 834.574 | 58.426 |

| H₀ | H₁ | Test | Statistic | Degrees of freedom | p-value | α | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Payment mode and cancellation are independent. | Payment mode and cancellation are associated. | Chi-square test of independence | χ²=176.616 | 3 | 4.74586e-38 | 0.05 | Reject H₀: payment mode is associated with cancellation in this dataset. |

A significant association does not prove payment mode causes cancellation: other factors may affect both, and this observational analysis does not establish causation.

### 4. 95% confidence interval for mean delivery time

Using x̄ ± 1.96 × s / √n with sample standard deviation (ddof=1): n=9568, x̄=53.9511 minutes, s=14.6117 minutes, 95% interval [53.6584, 54.2439] minutes.

A 95% confidence interval means that if this sampling process were repeated many times, about 95% of intervals formed this way would contain the true population mean delivery time.
<!-- PARTA_HYPOTHESIS_TESTS_END -->
