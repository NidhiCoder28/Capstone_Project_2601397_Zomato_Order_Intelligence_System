"""Leakage-aware numeric and categorical drift calculations for Part E5."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import hashlib
import math

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC_FEATURES = (
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
)
WEATHER_FEATURE = "weather"
WEATHER_CATEGORIES = ("clear", "rain", "heavy_rain", "missing")
MODEL_FEATURE_STATUS = {
    "items": "model feature",
    "order_value_inr": "model feature",
    "distance_km": "model feature",
    "prep_time_min": "not a model feature",
    "rider_load": "not a model feature",
    "promo_used": "model feature",
    "weather": "model feature",
}
EXPECTED_ROWS = {"train": 9568, "test": 2392}
EXPECTED_WEATHER_COUNTS = {"train_missing": 193, "test_missing": 46, "test_heavy_rain": 184}
SMOOTHING_EPSILON = 1e-4
PSI_THRESHOLDS = ((0.1, "No drift"), (0.2, "Monitor"))


@dataclass(frozen=True)
class DriftComparison:
    name: str
    rows: tuple[dict[str, Any], ...]
    weather_counts: tuple[dict[str, Any], ...]
    reference_bin_edges: tuple[tuple[str, tuple[float, ...]], ...]


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _numeric_values(frame: pd.DataFrame, feature: str, role: str) -> np.ndarray:
    if feature not in frame.columns:
        raise ValueError(f"{role} data is missing required numeric input {feature!r}.")
    original = frame[feature]
    numeric = pd.to_numeric(original, errors="coerce")
    invalid = original.notna() & numeric.isna()
    if bool(invalid.any()):
        raise ValueError(f"{role} {feature!r} contains {int(invalid.sum())} invalid nonmissing numeric values.")
    values = numeric.dropna().to_numpy(dtype="float64")
    if values.size == 0:
        raise ValueError(f"{role} {feature!r} has no nonmissing numeric values.")
    if not np.isfinite(values).all():
        raise ValueError(f"{role} {feature!r} contains nonfinite values.")
    return values


def _quantile_edges(reference: np.ndarray, requested_bins: int = 10) -> np.ndarray:
    """Use reference quantiles only; duplicate edges collapse and infinite outer edges capture tails."""
    quantiles = np.linspace(0.0, 1.0, requested_bins + 1)
    raw = np.quantile(reference, quantiles, method="linear")
    unique = np.unique(raw)
    interior = unique[1:-1] if unique.size > 1 else np.asarray([], dtype="float64")
    edges = np.concatenate(([-np.inf], interior, [np.inf])).astype("float64")
    if edges.size < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("Reference-derived quantile bin edges are invalid.")
    return edges


def _shares_from_counts(counts: np.ndarray, total: int) -> np.ndarray:
    if total <= 0:
        raise ValueError("Cannot calculate shares from an empty sample.")
    shares = np.asarray(counts, dtype="float64") / float(total)
    # Exact convention: replace each zero share by epsilon; leave positive shares
    # unchanged and do not renormalize after smoothing.
    shares[shares == 0.0] = SMOOTHING_EPSILON
    return shares


def _psi(expected_counts: np.ndarray, actual_counts: np.ndarray) -> float:
    if expected_counts.shape != actual_counts.shape or expected_counts.size == 0:
        raise ValueError("PSI count vectors must have matching, nonempty shapes.")
    expected = _shares_from_counts(expected_counts, int(expected_counts.sum()))
    actual = _shares_from_counts(actual_counts, int(actual_counts.sum()))
    value = float(np.sum((actual - expected) * np.log(actual / expected)))
    if not math.isfinite(value) or value < -1e-12:
        raise ValueError(f"PSI is invalid: {value!r}.")
    return max(0.0, value)


def _drift_label(psi: float) -> str:
    # Compare the full-precision value; thresholds are not applied to rounded output.
    if psi < 0.1:
        return "No drift"
    if psi <= 0.2:
        return "Monitor"
    return "Significant drift"


def _categorical_weather(frame: pd.DataFrame, role: str) -> tuple[np.ndarray, dict[str, int]]:
    if WEATHER_FEATURE not in frame.columns:
        raise ValueError(f"{role} data is missing required categorical input 'weather'.")
    values = frame[WEATHER_FEATURE]
    invalid_values = set(values.dropna().unique()).difference(WEATHER_CATEGORIES[:-1])
    if invalid_values:
        raise ValueError(f"{role} weather contains unsupported categories: {sorted(map(str, invalid_values))}.")
    normalized = values.astype("object").where(values.notna(), "missing").to_numpy(dtype=object)
    counts = {category: int(np.count_nonzero(normalized == category)) for category in WEATHER_CATEGORIES}
    if sum(counts.values()) != len(frame):
        raise ValueError(f"{role} weather values could not be assigned to exactly four required categories.")
    return normalized, counts


def _weather_psi_counts(reference_counts: dict[str, int], comparison_counts: dict[str, int]) -> float:
    categories = WEATHER_CATEGORIES
    return _psi(
        np.asarray([reference_counts[key] for key in categories], dtype="int64"),
        np.asarray([comparison_counts[key] for key in categories], dtype="int64"),
    )


def build_reference_bins(reference: pd.DataFrame) -> dict[str, np.ndarray]:
    """Freeze one set of reference-only edges for reuse across comparisons."""
    bins: dict[str, np.ndarray] = {}
    for feature in NUMERIC_FEATURES:
        values = _numeric_values(reference, feature, "Reference")
        bins[feature] = (
            np.asarray([-np.inf, np.inf], dtype="float64")
            if feature == "promo_used"
            else _quantile_edges(values, requested_bins=10)
        )
    return bins


def _numeric_row(
    reference: pd.DataFrame,
    comparison: pd.DataFrame,
    feature: str,
    reference_edges: np.ndarray,
) -> dict[str, Any]:
    ref = _numeric_values(reference, feature, "Reference")
    comp = _numeric_values(comparison, feature, "Comparison")
    if feature == "promo_used":
        bin_count = 1
        psi = 0.0  # Requirement-specific single-bin convention.
    else:
        edges = reference_edges
        ref_counts = np.histogram(ref, bins=edges)[0]
        comp_counts = np.histogram(comp, bins=edges)[0]
        bin_count = int(edges.size - 1)
        psi = _psi(ref_counts, comp_counts)
    ks = ks_2samp(ref, comp, alternative="two-sided", method="auto")
    return {
        "feature": feature,
        "model_feature_status": MODEL_FEATURE_STATUS[feature],
        "reference_valid_count": int(ref.size),
        "comparison_valid_count": int(comp.size),
        "actual_bin_count": bin_count,
        "ks_statistic": float(ks.statistic),
        "ks_p_value": float(ks.pvalue),
        "psi": psi,
        "classification": _drift_label(psi),
    }


def compare_drift(
    reference: pd.DataFrame,
    comparison: pd.DataFrame,
    name: str,
    reference_bins: dict[str, np.ndarray] | None = None,
) -> DriftComparison:
    """Calculate all six numeric rows plus weather using fixed reference-derived bins."""
    if reference.empty or comparison.empty:
        raise ValueError(f"{name}: reference and comparison datasets must both be nonempty.")
    bins = build_reference_bins(reference) if reference_bins is None else reference_bins
    missing_bins = set(NUMERIC_FEATURES).difference(bins)
    if missing_bins:
        raise ValueError(f"Reference bins are missing required numeric inputs: {sorted(missing_bins)}")
    rows = [_numeric_row(reference, comparison, feature, bins[feature]) for feature in NUMERIC_FEATURES]
    _, reference_weather_counts = _categorical_weather(reference, "Reference")
    _, comparison_weather_counts = _categorical_weather(comparison, "Comparison")
    weather_psi = _weather_psi_counts(reference_weather_counts, comparison_weather_counts)
    rows.append({
        "feature": WEATHER_FEATURE,
        "model_feature_status": MODEL_FEATURE_STATUS[WEATHER_FEATURE],
        "reference_valid_count": len(reference),
        "comparison_valid_count": len(comparison),
        "actual_bin_count": len(WEATHER_CATEGORIES),
        "ks_statistic": None,
        "ks_p_value": None,
        "psi": weather_psi,
        "classification": _drift_label(weather_psi),
    })
    weather_details = tuple({
        "category": category,
        "reference_count": reference_weather_counts[category],
        "reference_share": reference_weather_counts[category] / len(reference),
        "comparison_count": comparison_weather_counts[category],
        "comparison_share": comparison_weather_counts[category] / len(comparison),
    } for category in WEATHER_CATEGORIES)
    frozen_edges = tuple(
        (feature, tuple(float(edge) for edge in bins[feature]))
        for feature in NUMERIC_FEATURES
    )
    return DriftComparison(
        name=name,
        rows=tuple(rows),
        weather_counts=weather_details,
        reference_bin_edges=frozen_edges,
    )


def validate_expected_evidence(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """Enforce structural/pre-imputation provenance; warn on split-specific reference counts."""
    required = set(NUMERIC_FEATURES) | {WEATHER_FEATURE, "order_id", "cancelled"}
    for label, frame in (("train", train), ("test", test)):
        missing_columns = required.difference(frame.columns)
        if missing_columns:
            raise ValueError(f"{label} dataset is missing provenance/drift columns: {sorted(missing_columns)}")
        if len(frame) != EXPECTED_ROWS[label]:
            raise ValueError(
                f"{label} row-count provenance failure: expected {EXPECTED_ROWS[label]}, got {len(frame)}."
            )
        if frame["order_id"].isna().any() or frame["order_id"].duplicated().any():
            raise ValueError(f"{label} order_id values are missing or duplicated.")
        if frame["cancelled"].isna().any() or not set(frame["cancelled"].unique()).issubset({0, 1}):
            raise ValueError(f"{label} cancelled labels must be nonmissing binary values.")
    overlap = set(train["order_id"]).intersection(test["order_id"])
    if overlap:
        raise ValueError(f"Train/test provenance failure: {len(overlap)} order_id values overlap.")

    _, train_weather = _categorical_weather(train, "Train")
    _, test_weather = _categorical_weather(test, "Test")
    observed = {
        "train_rows": len(train),
        "test_rows": len(test),
        "train_missing_weather": train_weather["missing"],
        "test_missing_weather": test_weather["missing"],
        "total_missing_weather": train_weather["missing"] + test_weather["missing"],
        "test_heavy_rain": test_weather["heavy_rain"],
        "train_unique_order_ids": int(train["order_id"].nunique()),
        "test_unique_order_ids": int(test["order_id"].nunique()),
        "overlap_order_ids": len(overlap),
    }
    expected_total_missing = (
        EXPECTED_WEATHER_COUNTS["train_missing"] + EXPECTED_WEATHER_COUNTS["test_missing"]
    )
    if observed["total_missing_weather"] != expected_total_missing:
        raise ValueError(
            "Pre-imputation weather provenance failure: expected total missing weather "
            f"{expected_total_missing}, got {observed['total_missing_weather']}."
        )
    warnings = []
    for key in ("train_missing_weather", "test_missing_weather", "test_heavy_rain"):
        expected = EXPECTED_WEATHER_COUNTS[key.removesuffix("_weather") if key.endswith("_weather") else key]
        if observed[key] != expected:
            warnings.append(
                f"Reference count discrepancy: {key} expected {expected}, observed {observed[key]}; "
                "using the untouched current pre-imputation dataset values."
            )
    return {"observed": observed, "warnings": tuple(warnings)}


def make_shifted_test(test: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return an in-memory shift with distance +4 and exact 25% heavy_rain share."""
    if test.empty:
        raise ValueError("Cannot shift an empty test dataset.")
    original = test.copy(deep=True)
    shifted = test.copy(deep=True)
    distance = _numeric_values(original, "distance_km", "Test")
    # Preserve missing distance entries while rejecting invalid/nonfinite values.
    original_distance = pd.to_numeric(original["distance_km"], errors="coerce")
    shifted_distance = original_distance + 4.0
    shifted.loc[:, "distance_km"] = shifted_distance
    target_heavy_count = round(0.25 * len(shifted))
    current_heavy_count = int((shifted[WEATHER_FEATURE] == "heavy_rain").sum())
    relabel_count = target_heavy_count - current_heavy_count
    eligible_mask = shifted[WEATHER_FEATURE].ne("heavy_rain")
    eligible_positions = np.flatnonzero(eligible_mask.to_numpy())
    if relabel_count < 0 or relabel_count > eligible_positions.size:
        raise ValueError("Requested heavy_rain target cannot be reached from eligible rows.")
    selected_positions = pd.Series(eligible_positions).sample(
        n=relabel_count, random_state=42, replace=False
    ).to_numpy(dtype="int64")
    shifted.iloc[selected_positions, shifted.columns.get_loc(WEATHER_FEATURE)] = "heavy_rain"

    expected_distance = original_distance + 4.0
    actual_distance = pd.to_numeric(shifted["distance_km"], errors="coerce")
    nonmissing = original_distance.notna()
    distance_ok = bool(np.isclose(
        actual_distance.loc[nonmissing].to_numpy(dtype="float64"),
        expected_distance.loc[nonmissing].to_numpy(dtype="float64"),
        rtol=0.0,
        atol=1e-12,
    ).all())
    unchanged_columns = [column for column in original.columns if column not in {"distance_km", "weather"}]
    only_allowed_columns_changed = original.loc[:, unchanged_columns].equals(shifted.loc[:, unchanged_columns])
    existing_heavy_preserved = bool(
        (shifted.loc[original[WEATHER_FEATURE].eq("heavy_rain"), WEATHER_FEATURE] == "heavy_rain").all()
    )
    actual_relabelled = int((shifted[WEATHER_FEATURE].eq("heavy_rain") & original[WEATHER_FEATURE].ne("heavy_rain")).sum())
    checks = {
        "row_count_preserved": len(shifted) == len(original),
        "row_order_and_index_preserved": shifted.index.equals(original.index),
        "only_distance_and_weather_changed": bool(only_allowed_columns_changed),
        "nonmissing_distance_increased_by_four": distance_ok,
        "original_heavy_rain_preserved": existing_heavy_preserved,
        "relabelled_eligible_rows": actual_relabelled == relabel_count,
        "target_heavy_rain_count": int(shifted[WEATHER_FEATURE].eq("heavy_rain").sum()) == target_heavy_count,
        "target_heavy_rain_share_25_percent": math.isclose(
            float(shifted[WEATHER_FEATURE].eq("heavy_rain").mean()), 0.25, rel_tol=0.0, abs_tol=1e-15
        ),
    }
    details = {
        "checks": checks,
        "original_heavy_rain": current_heavy_count,
        "target_heavy_rain": target_heavy_count,
        "relabelled_rows": actual_relabelled,
        "eligible_rows_including_missing_weather": int(eligible_mask.sum()),
        "final_heavy_rain_share": float(shifted[WEATHER_FEATURE].eq("heavy_rain").mean()),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f"Shift validation failed: {failed}; evidence={details}")
    # Explicitly validate all non-weather values remain in the exact same row order.
    _categorical_weather(shifted, "Shifted test")
    _numeric_values(shifted, "distance_km", "Shifted test")
    return shifted, details


def format_markdown_table(rows: tuple[dict[str, Any], ...] | list[dict[str, Any]]) -> str:
    columns = (
        ("Feature", "feature"),
        ("Model-feature status", "model_feature_status"),
        ("Reference valid n", "reference_valid_count"),
        ("Comparison valid n", "comparison_valid_count"),
        ("Actual bins/categories", "actual_bin_count"),
        ("KS statistic", "ks_statistic"),
        ("KS p-value", "ks_p_value"),
        ("PSI", "psi"),
        ("Classification", "classification"),
    )
    def display(value: Any, key: str) -> str:
        if value is None:
            return "N/A"
        if key in {"ks_statistic", "ks_p_value", "psi"}:
            return f"{float(value):.10f}"
        return str(value)
    header = "| " + " | ".join(label for label, _ in columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    body = ["| " + " | ".join(display(row[key], key) for _, key in columns) + " |" for row in rows]
    return "\n".join([header, divider, *body])


def format_weather_counts(details: tuple[dict[str, Any], ...]) -> str:
    header = "| Weather category | Reference count | Reference share | Comparison count | Comparison share |"
    divider = "|---|---:|---:|---:|---:|"
    body = [
        f"| {row['category']} | {row['reference_count']} | {row['reference_share']:.10f} | "
        f"{row['comparison_count']} | {row['comparison_share']:.10f} |"
        for row in details
    ]
    return "\n".join([header, divider, *body])
