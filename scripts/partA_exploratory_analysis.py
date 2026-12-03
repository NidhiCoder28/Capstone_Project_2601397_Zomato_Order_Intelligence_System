"""Training-only EDA and Part A source-data quality audit."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPORT_PATH = Path("reports/partA_data_audit.md")
START = "<!-- PARTA_EXPLORATION_START -->"
END = "<!-- PARTA_EXPLORATION_END -->"
WINDOW_START = pd.Timestamp("2026-01-01 00:00")
WINDOW_END = pd.Timestamp("2026-04-30 23:59")
AS_OF = pd.Timestamp("2026-12-03 23:59")


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def parse_timestamps(values: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    text = values.astype("string").str.strip()
    year_first = text.str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", na=False)
    day_first = text.str.fullmatch(r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}", na=False)
    parsed = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    parsed.loc[year_first] = pd.to_datetime(
        text.loc[year_first], format="%Y-%m-%d %H:%M", errors="coerce"
    )
    parsed.loc[day_first] = pd.to_datetime(
        text.loc[day_first], format="%d/%m/%Y %H:%M", errors="coerce"
    )
    return parsed, year_first, day_first


def update_report(body: str) -> None:
    text = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.exists() else (
        "# Part A: Data Foundation and Statistical Audit\n\n"
    )
    start = text.find(START)
    end = text.find(END)
    block = f"{START}\n{body.rstrip()}\n{END}"
    if start >= 0 and end >= start:
        text = text[:start] + block + text[end + len(END):]
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(text, encoding="utf-8")


def main() -> None:
    # EDA statistics use only the imputed training split.
    train = pd.read_csv("data/train_imputed.csv")
    assert len(train) == 9_568
    skew_rows = []
    for column in ("delivery_time_min", "order_value_inr"):
        values = train[column].astype(float)
        assert values.gt(-1).all(), f"log1p requires {column} > -1."
        before = float(values.skew())
        after = float(np.log1p(values).skew())
        skew_rows.append([column, f"{before:.6f}", f"{after:.6f}", f"{len(values):,}"])

    # Use joined training predictors, excluding identifiers, targets, and leakage.
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv").drop(columns=["city"])
    enriched = train.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one",
    ).merge(
        customers,
        on="customer_id",
        how="left",
        validate="many_to_one",
    )
    assert len(enriched) == len(train)
    excluded = {
        "order_id",
        "customer_id",
        "restaurant_id",
        "delivery_time_min",
        "cancelled",
        "refund_issued",
        "is_value_outlier",
    }
    numeric_features = [
        column
        for column in enriched.select_dtypes(include=np.number).columns
        if column not in excluded
    ]
    correlations = enriched[numeric_features].corrwith(enriched["delivery_time_min"])
    correlations = correlations.dropna()
    top_correlations = correlations.loc[
        correlations.abs().sort_values(ascending=False).head(3).index
    ]
    correlation_rows = [
        [feature, f"{coefficient:.6f}"]
        for feature, coefficient in top_correlations.items()
    ]

    # Data-quality counts are an audit of unique raw orders before cleaning.
    raw = pd.read_csv(
        "data/orders.csv",
        keep_default_na=False,
        na_values=[""],
    ).drop_duplicates(keep="first")
    assert len(raw) == 12_000
    parsed, year_first, day_first = parse_timestamps(raw["order_ts"])

    zero_items = raw["items"].eq(0).fillna(False)
    negative_distance = raw["distance_km"].lt(0).fillna(False)
    accuracy_mask = zero_items | negative_distance

    true_missing = raw[
        ["distance_km", "prep_time_min", "rider_load"]
    ].isna().any(axis=1)
    text_na_weather = raw["weather"].eq("NA").fillna(False)
    completeness_mask = true_missing | text_na_weather
    missing_by_field = {
        "distance_km": int(raw["distance_km"].isna().sum()),
        "prep_time_min": int(raw["prep_time_min"].isna().sum()),
        "rider_load": int(raw["rider_load"].isna().sum()),
        "weather text NA": int(text_na_weather.sum()),
    }

    city_raw = raw["city"].astype("string")
    city_standard = city_raw.str.strip().str.title().replace(
        {"Bangalore": "Bengaluru"}
    )
    city_variants = city_raw.ne(city_standard).fillna(False)
    text_values = raw["order_value_inr"].astype("string").str.contains(
        "INR", case=False, regex=False, na=False
    )
    consistency_mask = day_first | city_variants | text_values

    outside_window = parsed.lt(WINDOW_START) | parsed.gt(WINDOW_END)
    in_future = parsed.gt(AS_OF)
    timeliness_mask = parsed.isna() | outside_window | in_future

    quality_rows = [
        [
            "Accuracy",
            (
                f"{int(zero_items.sum())} rows have items == 0; "
                f"{int(negative_distance.sum())} have negative distance_km."
            ),
            f"{int(accuracy_mask.sum()):,}",
            "Cleaning step 4 removes these impossible rows; extreme baskets are retained.",
        ],
        [
            "Completeness",
            (
                "Missing cells by field: "
                + ", ".join(f"{name}={count:,}" for name, count in missing_by_field.items())
                + "."
            ),
            f"{int(completeness_mask.sum()):,}",
            "Step 2 converts weather text NA to missing; Task 4 imputes with train-only statistics.",
        ],
        [
            "Consistency",
            (
                f"{int(day_first.sum()):,} day-first timestamps, "
                f"{int(city_variants.sum()):,} noncanonical city strings, and "
                f"{int(text_values.sum()):,} INR-formatted values."
            ),
            f"{int(consistency_mask.sum()):,}",
            "Step 2 trims/standardizes city; step 3 parses both date formats and converts INR values.",
        ],
        [
            "Timeliness",
            (
                f"{int(outside_window.sum()):,} timestamps outside "
                "2026-01-01 00:00 to 2026-04-30 23:59; "
                f"{int(in_future.sum()):,} after 2026-12-03."
            ),
            f"{int(timeliness_mask.sum()):,}",
            "None found; no cleaning step required.",
        ],
    ]

    body = "\n".join(
        [
            "## Exploratory analysis",
            "",
            "Skewness and correlations below use the 9,568-row imputed training set only. "
            "The log transform is natural log1p. Correlations are Pearson coefficients "
            "over numeric predictors after the Part A enrichment joins; IDs, targets, "
            "refund_issued, and the derived outlier flag are excluded.",
            "",
            "### Skewness before and after log1p",
            "",
            markdown_table(
                [
                    "Feature",
                    "Skewness before log1p",
                    "Skewness after log1p",
                    "Training rows",
                ],
                skew_rows,
            ),
            "",
            "### Three numeric features most correlated with delivery_time_min",
            "",
            markdown_table(["Feature", "Pearson correlation"], correlation_rows),
            "",
            "## Data-quality dimensions",
            "",
            "Affected-row counts below audit the 12,000 unique raw orders after exact-duplicate removal and before cleaning.",
            "",
            markdown_table(
                ["Dimension", "Concrete defect", "Affected rows", "Cleaning step"],
                quality_rows,
            ),
            "",
        ]
    )
    update_report(body)

    print("Training rows used for EDA:", f"{len(train):,}")
    print("\nSkewness before and after log1p:")
    print(pd.DataFrame(
        skew_rows,
        columns=[
            "feature",
            "skew_before_log1p",
            "skew_after_log1p",
            "training_rows",
        ],
    ).to_string(index=False))
    print("\nThree most correlated numeric features:")
    print(pd.DataFrame(
        {"feature": top_correlations.index, "pearson_r": top_correlations.values}
    ).to_string(index=False))
    print("\nData-quality dimensions (unique raw orders):")
    print(pd.DataFrame(
        quality_rows,
        columns=["dimension", "defect", "affected_rows", "cleaning_step"],
    ).to_string(index=False))
    print("Part A exploratory analysis complete; results written to report.")


if __name__ == "__main__":
    main()