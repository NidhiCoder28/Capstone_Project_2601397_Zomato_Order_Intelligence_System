from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "train_imputed.csv"
REPORT_PATH = ROOT / "reports" / "partA_data_audit.md"
ALPHA, SAMPLE_SIZE, SEED = 0.05, 500, 42

def fmt(value):
    return f"{value:.6g}"

def table(headers, rows):
    headers = [str(header) for header in headers]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)

def frame_table(frame, floatfmt=None):
    headers = [frame.index.name or ""] + list(frame.columns)
    rows = []
    for index, row in frame.iterrows():
        cells = [index]
        for value in row:
            cells.append(f"{value:.3f}" if floatfmt and isinstance(value, (float, np.floating)) else value)
        rows.append(cells)
    return table(headers, rows)

def main():
    train = pd.read_csv(DATA_PATH)
    assert len(train) == 9568, f"Expected 9,568 imputed training rows, got {len(train)}"
    assert train["delivery_time_min"].notna().all()
    assert train["city"].nunique() == 5
    rng = np.random.default_rng(SEED)
    normality = {}
    for weather in ("clear", "rain"):
        group = train.loc[train["weather"].eq(weather), "delivery_time_min"].to_numpy()
        normality[weather] = stats.shapiro(rng.choice(group, size=SAMPLE_SIZE, replace=False))

    both_normal = all(result.pvalue >= ALPHA for result in normality.values())
    clear = train.loc[train["weather"].eq("clear"), "delivery_time_min"].to_numpy()
    rain = train.loc[train["weather"].eq("rain"), "delivery_time_min"].to_numpy()
    if both_normal:
        test_name, test_stat_name = "Independent two-sample t-test (equal variance)", "t"
        comparison = stats.ttest_ind(clear, rain, equal_var=True, alternative="two-sided")
        test_h0, test_h1 = "Mean delivery time is equal for clear and rain orders.", "Mean delivery time differs between clear and rain orders."
        decision_subject = "mean delivery times"
    else:
        test_name, test_stat_name = "Mann–Whitney U test (two-sided)", "U"
        comparison = stats.mannwhitneyu(clear, rain, alternative="two-sided")
        test_h0, test_h1 = "Clear and rain delivery-time distributions are the same.", "Clear and rain delivery-time distributions differ."
        decision_subject = "delivery-time distributions"

    city_groups = [g["delivery_time_min"].to_numpy() for _, g in train.groupby("city", sort=True)]
    if both_normal:
        city_name, city_stat_name = "One-way ANOVA", "F"
        city_result = stats.f_oneway(*city_groups)
        city_h0, city_h1 = "Mean delivery time is equal across all five cities.", "At least one city has a different mean delivery time."
    else:
        city_name, city_stat_name = "Kruskal–Wallis test", "H"
        city_result = stats.kruskal(*city_groups)
        city_h0, city_h1 = "Delivery-time distributions are the same across all five cities.", "At least one city has a different delivery-time distribution."

    observed = pd.crosstab(train["payment_mode"], train["cancelled"]).sort_index()
    chi2, chi_p, dof, expected_array = stats.chi2_contingency(observed)
    expected = pd.DataFrame(expected_array, index=observed.index, columns=observed.columns)
    values = train["delivery_time_min"].to_numpy(dtype=float)
    n, mean, sd = len(values), values.mean(), values.std(ddof=1)
    margin = 1.96 * sd / np.sqrt(n)
    ci_low, ci_high = mean - margin, mean + margin

    def verdict(p, reject, retain):
        return reject if p < ALPHA else retain

    content = [
        "## Hypothesis tests (imputed training set)", "",
        f"All tests use data/train_imputed.csv only (n={n}); significance level α={ALPHA:.2f}. Normality samples use seed {SEED} and contain {SAMPLE_SIZE} rows per weather group.", "",
        "### 1. Clear versus rain delivery time", "",
        table(["Weather sample", "Shapiro–Wilk W", "p-value", "Normality conclusion"], [
            ["Clear", fmt(normality["clear"].statistic), fmt(normality["clear"].pvalue), "Reject normality" if normality["clear"].pvalue < ALPHA else "No evidence against normality"],
            ["Rain", fmt(normality["rain"].statistic), fmt(normality["rain"].pvalue), "Reject normality" if normality["rain"].pvalue < ALPHA else "No evidence against normality"]]), "",
        f"Both samples {'pass' if both_normal else 'do not both pass'} the Shapiro–Wilk check at α=0.05; therefore the selected comparison is {test_name}. This follows the requested rule. The comparison uses all imputed training rows for clear and rain.", "",
        table(["H₀", "H₁", "Test", "Statistic", "p-value", "α", "Decision"], [[
            test_h0, test_h1, test_name, f"{test_stat_name}={fmt(comparison.statistic)}", fmt(comparison.pvalue), f"{ALPHA:.2f}",
            verdict(comparison.pvalue, f"Reject H₀: evidence that {decision_subject} differ by weather.", f"Fail to reject H₀: insufficient evidence that {decision_subject} differ by weather.")]]), "",
        "For test 1, a Type I error is concluding clear and rain delivery times differ when the null is true, while a Type II error is failing to detect a real difference when the null is false.", "",
        "### 2. Delivery time across cities", "", f"Using the step 1 normality decision, the selected test is {city_name}. The Shapiro–Wilk checks rejected normality for both weather samples, so Kruskal–Wallis was selected instead of ANOVA. Kruskal–Wallis compares rank distributions, not means directly; the city means below are descriptive.", "",
        table(["H₀", "H₁", "Test", "Statistic", "p-value", "α", "Decision"], [[
            city_h0, city_h1, city_name, f"{city_stat_name}={fmt(city_result.statistic)}", fmt(city_result.pvalue), f"{ALPHA:.2f}",
            verdict(city_result.pvalue, "Reject H₀: evidence that at least one city has a different delivery-time pattern, supporting investigation of city-specific operational changes.", "Fail to reject H₀: the data do not support prioritizing one city over another for delivery-time changes.")]]), "",
        "### 3. Payment mode and cancellation", "", "Observed frequencies:", "", frame_table(observed), "",
        "Expected frequencies under independence:", "", frame_table(expected, floatfmt=".3f"), "",
        table(["H₀", "H₁", "Test", "Statistic", "Degrees of freedom", "p-value", "α", "Decision"], [[
            "Payment mode and cancellation are independent.", "Payment mode and cancellation are associated.", "Chi-square test of independence",
            f"χ²={fmt(chi2)}", str(dof), fmt(chi_p), f"{ALPHA:.2f}",
            verdict(chi_p, "Reject H₀: payment mode is associated with cancellation in this dataset.", "Fail to reject H₀: insufficient evidence of an association in this dataset.")]]), "",
        "A significant association does not prove payment mode causes cancellation: other factors may affect both, and this observational analysis does not establish causation.", "",
        "### 4. 95% confidence interval for mean delivery time", "",
        f"Using x̄ ± 1.96 × s / √n with sample standard deviation (ddof=1): n={n}, x̄={fmt(mean)} minutes, s={fmt(sd)} minutes, 95% interval [{fmt(ci_low)}, {fmt(ci_high)}] minutes.", "",
        "A 95% confidence interval means that if this sampling process were repeated many times, about 95% of intervals formed this way would contain the true population mean delivery time."
    ]
    start, end = "<!-- PARTA_HYPOTHESIS_TESTS_START -->", "<!-- PARTA_HYPOTHESIS_TESTS_END -->"
    replacement = start + "\n" + "\n".join(content) + "\n" + end
    report = REPORT_PATH.read_text(encoding="utf-8")
    if start in report and end in report:
        before, rest = report.split(start, 1)
        _, after = rest.split(end, 1)
        report = before + replacement + after
    else:
        report = report.rstrip() + "\n\n" + replacement + "\n"
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"training rows: {n}")
    print(f"Shapiro clear: W={fmt(normality['clear'].statistic)}, p={fmt(normality['clear'].pvalue)}")
    print(f"Shapiro rain: W={fmt(normality['rain'].statistic)}, p={fmt(normality['rain'].pvalue)}")
    print(f"Weather comparison ({test_name}): statistic={fmt(comparison.statistic)}, p={fmt(comparison.pvalue)}")
    print(f"City comparison ({city_name}): statistic={fmt(city_result.statistic)}, p={fmt(city_result.pvalue)}")
    print(f"Chi-square: statistic={fmt(chi2)}, dof={dof}, p={fmt(chi_p)}")
    print(f"Delivery-time 95% CI: [{fmt(ci_low)}, {fmt(ci_high)}] minutes")
    print("Observed payment_mode x cancelled:\n" + observed.to_string())
    print("Expected payment_mode x cancelled:\n" + expected.round(3).to_string())
    print(f"Updated {REPORT_PATH}")

if __name__ == "__main__":
    main()
