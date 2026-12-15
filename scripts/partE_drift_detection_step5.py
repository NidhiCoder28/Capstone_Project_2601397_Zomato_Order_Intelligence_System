"""Manual E5 drift detection runner. No fitting, model loading, or source writes."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from mlops.drift import (
    MODEL_FEATURE_STATUS,
    NUMERIC_FEATURES,
    WEATHER_CATEGORIES,
    build_reference_bins,
    compare_drift,
    file_sha256,
    format_markdown_table,
    format_weather_counts,
    make_shifted_test,
    validate_expected_evidence,
)


def run() -> None:
    train_path = ROOT / "data" / "train.csv"
    test_path = ROOT / "data" / "test.csv"
    before_hashes = {str(path): file_sha256(path) for path in (train_path, test_path)}
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    required = set(NUMERIC_FEATURES) | {"weather"}
    for label, frame in (("train", train), ("test", test)):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{label}.csv is missing required drift inputs: {sorted(missing)}")
    evidence = validate_expected_evidence(train, test)
    for warning in evidence["warnings"]:
        print("WARNING: " + warning)

    shifted_test, shift = make_shifted_test(test)
    reference_bins = build_reference_bins(train)
    original = compare_drift(train, test, "Reference train vs original test", reference_bins)
    shifted = compare_drift(train, shifted_test, "Reference train vs shifted test", reference_bins)
    if original.reference_bin_edges != shifted.reference_bin_edges:
        raise AssertionError("Original and shifted comparisons did not reuse identical reference bins.")

    for result in (original, shifted):
        if len(result.rows) != 7 or {row["feature"] for row in result.rows} != required:
            raise AssertionError(f"{result.name}: table does not contain all seven required inputs.")
        for row in result.rows:
            if row["psi"] < 0.0 or not __import__("math").isfinite(row["psi"]):
                raise AssertionError(f"{result.name}: invalid PSI for {row['feature']}: {row['psi']}")
            if row["feature"] != "weather":
                if row["actual_bin_count"] < 1 or row["ks_statistic"] is None or row["ks_p_value"] is None:
                    raise AssertionError(f"{result.name}: incomplete numeric metrics for {row['feature']}.")
                if not 0.0 <= row["ks_statistic"] <= 1.0 or not 0.0 <= row["ks_p_value"] <= 1.0:
                    raise AssertionError(f"{result.name}: KS metric outside valid range for {row['feature']}.")
            elif row["actual_bin_count"] != len(WEATHER_CATEGORIES) or row["ks_statistic"] is not None or row["ks_p_value"] is not None:
                raise AssertionError("Weather must use four categories and KS must be N/A.")

    promo_rows = [row for result in (original, shifted) for row in result.rows if row["feature"] == "promo_used"]
    if any(row["actual_bin_count"] != 1 or row["psi"] != 0.0 for row in promo_rows):
        raise AssertionError("promo_used must report one PSI bin and PSI=0 by convention.")
    original_significant = [row["feature"] for row in original.rows if row["psi"] > 0.2]
    shifted_distance = next(row for row in shifted.rows if row["feature"] == "distance_km")
    if original_significant:
        raise AssertionError(f"Unshifted comparison has significant drift: {original_significant}")
    if not shifted_distance["psi"] > 0.2:
        raise AssertionError(f"Shifted distance PSI must exceed 0.2; got {shifted_distance['psi']:.10f}.")
    if shift["final_heavy_rain_share"] != 0.25:
        raise AssertionError(f"Shifted heavy_rain share must equal 25%; got {shift['final_heavy_rain_share']:.12f}.")

    after_hashes = {str(path): file_sha256(path) for path in (train_path, test_path)}
    if before_hashes != after_hashes:
        raise AssertionError("Original train.csv or test.csv changed during drift calculation.")

    print("Validated current dataset evidence: " + str(evidence["observed"]))
    print("Inputs: data/train.csv and data/test.csv (pre-imputation); imputed datasets are not used.")
    print("Required numeric inputs: " + ", ".join(NUMERIC_FEATURES))
    print("Leakage-excluded required inputs: prep_time_min and rider_load are explicitly marked 'not a model feature'.")
    print("PSI smoothing: replace each zero share independently with 1e-4; retain positive shares unchanged; do not renormalize.")
    print("Numeric PSI: reference-only 10-quantile edges; duplicate edges dropped; [-inf, +inf] outer edges; actual bins reported.")
    print("Weather PSI categories: " + ", ".join(WEATHER_CATEGORIES) + "; missing is retained as its own category.")
    print("promo_used convention: one bin, PSI=0 by definition; KS metrics are still calculated.")

    for result in (original, shifted):
        print("\n" + result.name)
        print(format_markdown_table(result.rows))
        print("Weather category counts/shares:")
        print(format_weather_counts(result.weather_counts))

    print("\nShift validation:")
    print(f"Rows/order preserved: {shift['checks']['row_count_preserved']}/{shift['checks']['row_order_and_index_preserved']}; only distance_km and weather changed: {shift['checks']['only_distance_and_weather_changed']}.")
    print(f"Nonmissing distance +4: {shift['checks']['nonmissing_distance_increased_by_four']}; original heavy_rain preserved: {shift['checks']['original_heavy_rain_preserved']}.")
    print(f"Eligible rows including missing weather: {shift['eligible_rows_including_missing_weather']}; relabelled={shift['relabelled_rows']}; target heavy_rain={shift['target_heavy_rain']}/{len(test)}; final share={shift['final_heavy_rain_share']:.10f}.")
    print(f"Original data SHA-256 unchanged: {before_hashes == after_hashes}.")
    print("Current train.csv SHA-256: " + before_hashes[str(train_path)])
    print("Current test.csv SHA-256: " + before_hashes[str(test_path)])
    checks = {
        "both tables have seven required inputs": len(original.rows) == len(shifted.rows) == 7,
        "promo_used one-bin PSI convention": all(row["actual_bin_count"] == 1 and row["psi"] == 0.0 for row in promo_rows),
        "identical reference bins reused": original.reference_bin_edges == shifted.reference_bin_edges,
        "no original PSI exceeds 0.2": not original_significant,
        "shifted distance PSI exceeds 0.2": shifted_distance["psi"] > 0.2,
        "shifted weather share is 25%": shift["final_heavy_rain_share"] == 0.25,
        "source train/test files unchanged": before_hashes == after_hashes,
        "all model-feature statuses align with leakage register": all(row["model_feature_status"] == MODEL_FEATURE_STATUS[row["feature"]] for row in original.rows + shifted.rows),
    }
    print("Acceptance checks:")
    for name, passed in checks.items():
        print(f"- {'PASS' if passed else 'FAIL'}: {name}")
    if not all(checks.values()):
        raise AssertionError("One or more E5 acceptance checks failed.")
    print("Overall E5 validation: PASS")


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        print(f"Overall E5 validation: FAIL ({type(exc).__name__}: {exc})", flush=True)
        raise SystemExit(1) from exc



