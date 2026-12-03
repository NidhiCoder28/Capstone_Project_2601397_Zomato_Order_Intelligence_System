"""Part A order cleaning, outlier flags, imputation, and audit logging."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

MISSING_COLUMNS = ("distance_km", "prep_time_min", "rider_load", "weather")
REPORT_PATH = Path("reports/partA_data_audit.md")
_AUDIT_START = "<!-- CLEANING_AUDIT_START -->"
_AUDIT_END = "<!-- CLEANING_AUDIT_END -->"
_RESULTS_START = "<!-- VALIDATION_RESULTS_START -->"
_RESULTS_END = "<!-- VALIDATION_RESULTS_END -->"
_AUDIT_ROWS: list[dict[str, Any]] = []


def _missing_cells(frame: pd.DataFrame) -> int:
    return int(frame.loc[:, list(MISSING_COLUMNS)].isna().sum().sum())


def _update_report_block(start_marker: str, end_marker: str, body: str) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    text = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.exists() else ""
    start = text.find(start_marker)
    end = text.find(end_marker)
    block = f"{start_marker}\n{body.rstrip()}\n{end_marker}"
    if start >= 0 and end >= start:
        text = text[:start] + block + text[end + len(end_marker):]
    else:
        if "TODO:" in text or not text.strip():
            text = (
                "# Part A: Data Foundation and Statistical Audit\n\n"
                "This report is populated by scripts/partA_clean_and_audit.py "
                "from generated data. Counts below are measured at run time.\n\n"
            )
        else:
            text = text.rstrip() + "\n\n"
        text += block + "\n"
    REPORT_PATH.write_text(text, encoding="utf-8")


def _write_audit_table() -> None:
    lines = [
        "## Cleaning, outlier, and imputation step log",
        "",
        "| Step | Rows after step | Missing cells in distance_km, prep_time_min, rider_load, weather | Details |",
        "|---|---:|---:|---|",
    ]
    for row in _AUDIT_ROWS:
        detail = str(row["details"]).replace("|", "&#124;")
        lines.append(f"| {row['step']} | {row['rows']:,} | {row['missing']:,} | {detail} |")
    _update_report_block(_AUDIT_START, _AUDIT_END, "\n".join(lines))


def _record_audit(step: str, frame: pd.DataFrame, details: str) -> None:
    _AUDIT_ROWS.append(
        {"step": step, "rows": len(frame), "missing": _missing_cells(frame), "details": details}
    )
    _write_audit_table()


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the four specified cleaning steps in order and log measured counts.

    Missing values are left un-imputed, statistical outliers are retained, and
    items are not modified. order_value_inr is only parsed to a float.
    """
    required = {
        "order_id", "order_ts", "city", "items", "order_value_inr",
        *MISSING_COLUMNS, "cancelled",
    }
    missing_columns = required.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Orders data is missing columns: {sorted(missing_columns)}")

    cleaned = df.copy()
    _AUDIT_ROWS.clear()
    _record_audit(
        "Raw input",
        cleaned,
        "Loaded with keep_default_na=False and na_values=['']; weather text NA remains text.",
    )

    # Step 1: remove exact duplicate rows, keeping the first occurrence.
    before = len(cleaned)
    cleaned = cleaned.drop_duplicates(keep="first").copy()
    removed = before - len(cleaned)
    _record_audit(
        "Cleaning step 1: remove exact duplicates",
        cleaned,
        f"Removed {removed:,} exact duplicate rows; kept the first occurrence.",
    )

    # Step 2: trim strings; standardize city; convert weather text NA to missing.
    string_columns = cleaned.select_dtypes(include=["object", "string"]).columns
    for column in string_columns:
        cleaned[column] = cleaned[column].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )
    cleaned["city"] = cleaned["city"].astype("string").str.title()
    cleaned["city"] = cleaned["city"].replace({"Bangalore": "Bengaluru"})
    text_na_weather = cleaned["weather"].eq("NA").fillna(False)
    weather_na_count = int(text_na_weather.sum())
    cleaned.loc[text_na_weather, "weather"] = pd.NA
    _record_audit(
        "Cleaning step 2: standardize strings",
        cleaned,
        f"Trimmed strings, title-cased city, mapped Bangalore to Bengaluru, "
        f"and converted {weather_na_count:,} weather text NA values to missing.",
    )

    # Step 3: explicit parsing of each timestamp format avoids mixed-format ambiguity.
    value_text = cleaned["order_value_inr"].astype("string")
    value_text = value_text.str.replace(r"[^0-9.\-]", "", regex=True)
    cleaned["order_value_inr"] = pd.to_numeric(value_text, errors="raise").astype(float)

    timestamp_text = cleaned["order_ts"].astype("string").str.strip()
    year_first = timestamp_text.str.fullmatch(
        r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", na=False
    )
    day_first = timestamp_text.str.fullmatch(
        r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}", na=False
    )
    parsed = pd.Series(pd.NaT, index=cleaned.index, dtype="datetime64[ns]")
    parsed.loc[year_first] = pd.to_datetime(
        timestamp_text.loc[year_first], format="%Y-%m-%d %H:%M", errors="coerce"
    )
    parsed.loc[day_first] = pd.to_datetime(
        timestamp_text.loc[day_first], format="%d/%m/%Y %H:%M", errors="coerce"
    )
    cleaned["order_ts"] = parsed
    _record_audit(
        "Cleaning step 3: correct types",
        cleaned,
        f"Converted order_value_inr to float and parsed {int(year_first.sum()):,} "
        f"year-first plus {int(day_first.sum()):,} day-first timestamps with "
        "separate explicit formats.",
    )

    # Step 4: remove only zero item counts and negative distances.
    zero_items = cleaned["items"].eq(0).fillna(False)
    negative_distance = cleaned["distance_km"].lt(0).fillna(False)
    impossible = zero_items | negative_distance
    removed_zero = int(zero_items.sum())
    removed_negative = int(negative_distance.sum())
    removed_total = int(impossible.sum())
    cleaned = cleaned.loc[~impossible].copy()
    _record_audit(
        "Cleaning step 4: remove impossible values",
        cleaned,
        f"Removed {removed_zero:,} rows with items == 0 and "
        f"{removed_negative:,} rows with negative distance_km "
        f"({removed_total:,} unique rows total). Extreme baskets were retained.",
    )
    return cleaned


def record_split(train: pd.DataFrame, test: pd.DataFrame) -> None:
    combined = pd.concat([train, test], axis=0)
    _record_audit(
        "Task 4: stratified 80/20 train/test split",
        combined,
        f"Seed 42; train={len(train):,}, test={len(test):,}; missing values retained.",
    )


def flag_outliers(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flag value outliers using IQR fences learned only from train."""
    if "order_value_inr" not in train or "order_value_inr" not in test:
        raise ValueError("Both splits must contain order_value_inr.")
    train, test = train.copy(), test.copy()
    q1 = float(train["order_value_inr"].quantile(0.25))
    q3 = float(train["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower_fence, upper_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    for split in (train, test):
        split["is_value_outlier"] = (
            split["order_value_inr"].lt(lower_fence)
            | split["order_value_inr"].gt(upper_fence)
        ).astype("int8")
    _record_audit(
        "Task 4: flag value outliers (keep rows)",
        pd.concat([train, test], axis=0),
        f"Training-only IQR fences: [{lower_fence:,.2f}, {upper_fence:,.2f}]; "
        f"flagged train={int(train['is_value_outlier'].sum()):,}, "
        f"test={int(test['is_value_outlier'].sum()):,}; no rows removed or capped.",
    )
    return train, test


def impute_train_test(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Impute numeric medians and weather mode learned from train only."""
    train, test = train.copy(), test.copy()
    numeric_columns = train.select_dtypes(include=[np.number]).columns.tolist()
    medians = train[numeric_columns].median()
    train[numeric_columns] = train[numeric_columns].fillna(medians)
    test[numeric_columns] = test[numeric_columns].fillna(medians)

    if "weather" not in train or "weather" not in test:
        raise ValueError("Both splits must contain weather.")
    modes = train["weather"].mode(dropna=True)
    if modes.empty:
        raise ValueError("Cannot impute weather: the training-set mode is missing.")
    weather_mode = modes.iloc[0]
    train["weather"] = train["weather"].fillna(weather_mode)
    test["weather"] = test["weather"].fillna(weather_mode)
    train_missing = int(train.isna().sum().sum())
    test_missing = int(test.isna().sum().sum())
    if train_missing or test_missing:
        raise AssertionError(
            f"Imputation left missing cells: train={train_missing}, test={test_missing}."
        )
    _record_audit(
        "Task 4: impute from training statistics",
        pd.concat([train, test], axis=0),
        f"Numeric train medians and weather train mode ({weather_mode}); "
        f"remaining missing cells: train={train_missing}, test={test_missing}.",
    )
    return train, test


def write_validation_results(rows: list[tuple[str, str]]) -> None:
    lines = [
        "## Post-cleaning validation queries",
        "",
        "| Check/query | Result |",
        "|---|---|",
    ]
    for check, result in rows:
        check = check.replace("|", "&#124;")
        result = result.replace("|", "&#124;")
        lines.append(f"| {check} | {result} |")
    _update_report_block(_RESULTS_START, _RESULTS_END, "\n".join(lines))