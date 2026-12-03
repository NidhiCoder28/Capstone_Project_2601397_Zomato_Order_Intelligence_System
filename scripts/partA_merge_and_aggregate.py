"""Join the imputed Part A training set and write the requested summaries."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPORT_PATH = Path("reports/partA_data_audit.md")
START = "<!-- PARTA_JOIN_TABLES_START -->"
END = "<!-- PARTA_JOIN_TABLES_END -->"


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def write_report_block(body: str) -> None:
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
    train = pd.read_csv("data/train_imputed.csv")
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")

    assert train["order_id"].is_unique
    assert restaurants["restaurant_id"].is_unique
    assert customers["customer_id"].is_unique

    merged = train.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant",
        validate="many_to_one",
    )
    restaurant_left_only = int(merged["_merge_restaurant"].eq("left_only").sum())
    assert restaurant_left_only == 0, (
        f"{restaurant_left_only} training rows have no restaurant match."
    )

    # Keep the order's city as the grouping field; customer city is redundant.
    customers_for_merge = customers.drop(columns=["city"])
    merged = merged.merge(
        customers_for_merge,
        on="customer_id",
        how="left",
        indicator="_merge_customer",
        validate="many_to_one",
    )
    customer_left_only = int(merged["_merge_customer"].eq("left_only").sum())
    assert customer_left_only == 0, (
        f"{customer_left_only} training rows have no customer match."
    )
    assert len(merged) == len(train), "A left join unexpectedly changed row count."
    assert merged.columns.is_unique, "The merge produced duplicate column names."

    by_city_weather = (
        merged.groupby(["city", "weather"], dropna=False)
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "count"),
            cancellation_rate=("cancelled", "mean"),
        )
        .reset_index()
        .sort_values(["city", "weather"], kind="stable")
    )
    by_city_weather["cancellation_rate_pct"] = (
        by_city_weather["cancellation_rate"].mul(100)
    )

    merged["_delivery_over_60"] = merged["delivery_time_min"].gt(60)
    by_city = (
        merged.groupby("city", dropna=False)
        .agg(
            order_count=("order_id", "count"),
            orders_over_60=("_delivery_over_60", "sum"),
        )
        .reset_index()
        .sort_values("city", kind="stable")
    )
    by_city["pct_orders_over_60"] = (
        by_city["orders_over_60"].div(by_city["order_count"]).mul(100)
    )

    # NumPy exercise: use arrays, Boolean masks, broadcasting, and axis reductions.
    # There is no Python loop over the order rows.
    city_values = np.array(sorted(merged["city"].unique()), dtype=object)
    weather_values = np.array(["clear", "rain", "heavy_rain"], dtype=object)
    delivery = merged["delivery_time_min"].to_numpy(dtype=np.float64)
    city_array = merged["city"].to_numpy()
    weather_array = merged["weather"].to_numpy()
    assert city_values.size == 5
    assert set(weather_array) == set(weather_values)

    city_mask = city_array[:, None] == city_values[None, :]
    city_counts = city_mask.sum(axis=0)
    over_60_counts = city_mask.astype(np.int64).T @ (delivery > 60).astype(np.int64)
    numpy_pct_over_60 = over_60_counts / city_counts * 100.0

    city_weather_mask = (
        (city_array[:, None, None] == city_values[None, :, None])
        & (weather_array[:, None, None] == weather_values[None, None, :])
    )
    city_weather_counts = city_weather_mask.sum(axis=0)
    assert (city_weather_counts > 0).all()
    city_weather_sums = np.where(
        city_weather_mask, delivery[:, None, None], 0.0
    ).sum(axis=0)
    numpy_mean_matrix = city_weather_sums / city_weather_counts

    pandas_pct_over_60 = (
        by_city.set_index("city")
        .reindex(city_values)["pct_orders_over_60"]
        .to_numpy(dtype=np.float64)
    )
    pandas_mean_matrix = (
        by_city_weather.pivot(
            index="city",
            columns="weather",
            values="mean_delivery_time_min",
        )
        .reindex(index=city_values, columns=weather_values)
        .to_numpy(dtype=np.float64)
    )
    np.testing.assert_allclose(
        numpy_pct_over_60, pandas_pct_over_60, rtol=0.0, atol=1e-6
    )
    np.testing.assert_allclose(
        numpy_mean_matrix, pandas_mean_matrix, rtol=0.0, atol=1e-6
    )
    pct_max_abs_diff = float(np.abs(numpy_pct_over_60 - pandas_pct_over_60).max())
    matrix_max_abs_diff = float(np.abs(numpy_mean_matrix - pandas_mean_matrix).max())

    first_rows = [
        [
            str(row.city),
            str(row.weather),
            f"{row.mean_delivery_time_min:.2f}",
            f"{int(row.order_count):,}",
            f"{row.cancellation_rate_pct:.2f}%",
        ]
        for row in by_city_weather.itertuples(index=False)
    ]
    second_rows = [
        [
            str(row.city),
            f"{int(row.order_count):,}",
            f"{int(row.orders_over_60):,}",
            f"{row.pct_orders_over_60:.2f}%",
        ]
        for row in by_city.itertuples(index=False)
    ]

    numpy_pct_rows = [
        [city, f"{value:.6f}%"]
        for city, value in zip(city_values, numpy_pct_over_60)
    ]
    numpy_mean_rows = [
        [city, *[f"{value:.6f}" for value in row]]
        for city, row in zip(city_values, numpy_mean_matrix)
    ]

    body = "\n".join(
        [
            "## Part A task 5: restaurant and customer joins",
            "",
            f"- Imputed training rows before joins: {len(train):,}.",
            f"- Restaurant left-join matches: {int(merged['_merge_restaurant'].eq('both').sum()):,}; left_only: {restaurant_left_only}.",
            f"- Customer left-join matches: {int(merged['_merge_customer'].eq('both').sum()):,}; left_only: {customer_left_only}.",
            "- Both joins use many-to-one validation; customers.city was dropped so the order city remains the grouping field.",
            "",
            "### Mean delivery time, order count, and cancellation rate by city and weather",
            "",
            markdown_table(
                [
                    "city",
                    "weather",
                    "mean_delivery_time_min",
                    "order_count",
                    "cancellation_rate",
                ],
                first_rows,
            ),
            "",
            "### Percentage of orders with delivery_time_min above 60 by city",
            "",
            markdown_table(
                ["city", "order_count", "orders_over_60_min", "percentage_over_60"],
                second_rows,
            ),
            "",
            "## NumPy comparison with pandas",
            "",
            f"- City percentage maximum absolute difference: {pct_max_abs_diff:.12g}; asserted at tolerance 1e-6.",
            f"- 5x3 mean delivery-time matrix maximum absolute difference: {matrix_max_abs_diff:.12g}; asserted at tolerance 1e-6.",
            "",
            "### NumPy percentage of orders over 60 minutes by city",
            "",
            markdown_table(["city", "percentage_over_60"], numpy_pct_rows),
            "",
            "### NumPy 5x3 mean delivery-time matrix",
            "",
            "Rows are cities in alphabetical order; columns are clear, rain, heavy_rain.",
            "",
            markdown_table(["city", *weather_values.tolist()], numpy_mean_rows),
            "",
        ]
    )
    write_report_block(body)

    print(f"Training rows before and after joins: {len(train):,} / {len(merged):,}")
    print(
        "Restaurant indicator counts:",
        merged["_merge_restaurant"].value_counts().sort_index().to_dict(),
    )
    print(
        "Customer indicator counts:",
        merged["_merge_customer"].value_counts().sort_index().to_dict(),
    )
    print("\nCity/weather aggregation:")
    print(by_city_weather.to_string(index=False))
    print("\nPer-city delivery over 60 minutes:")
    print(by_city.to_string(index=False))
    print("NumPy city-over-60 max absolute difference:", f"{pct_max_abs_diff:.12g}")
    print("NumPy 5x3 mean-matrix max absolute difference:", f"{matrix_max_abs_diff:.12g}")
    print("NumPy city-over-60 percentages:", dict(zip(city_values.tolist(), numpy_pct_over_60.tolist())))
    print("NumPy 5x3 mean matrix (city rows; clear, rain, heavy_rain columns):")
    print(numpy_mean_matrix)
    print("Part A pandas/NumPy comparison assertions passed at atol=1e-6.")
    print("Part A join assertions passed; report tables updated.")


if __name__ == "__main__":
    main()