"""Training/serving ETA feature construction."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from collections.abc import Mapping

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESTAURANTS_PATH = PROJECT_ROOT / "data" / "restaurants.csv"

RAW_FEATURE_COLUMNS = (
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "weather",
    "payment_mode",
    "promo_used",
)


@lru_cache(maxsize=1)
def _restaurant_lookup() -> pd.DataFrame:
    if not RESTAURANTS_PATH.is_file():
        raise FileNotFoundError(
            f"Required restaurant metadata file was not found: {RESTAURANTS_PATH}"
        )
    restaurants = pd.read_csv(RESTAURANTS_PATH)
    required = {
        "restaurant_id",
        "cuisine",
        "rating",
        "avg_prep_min",
        "price_tier",
    }
    missing = required.difference(restaurants.columns)
    if missing:
        raise ValueError(f"restaurants.csv is missing columns: {sorted(missing)}")
    if restaurants["restaurant_id"].duplicated().any():
        raise ValueError("restaurants.csv has duplicate restaurant_id values.")
    return restaurants.loc[:, sorted(required)].copy()


def build_features(
    df: pd.DataFrame,
    freq_counts: Mapping[object, int],
) -> pd.DataFrame:
    """Join restaurant attributes and create quote-time ETA predictors.

    This function deliberately accepts only pre-outcome source columns. The
    training-derived restaurant frequency map is supplied by the fitted
    FunctionTransformer so inference never recomputes it from request batches.
    """
    missing = set(RAW_FEATURE_COLUMNS).difference(df.columns)
    if missing:
        raise ValueError(f"ETA input is missing columns: {sorted(missing)}")

    features = df.loc[:, list(RAW_FEATURE_COLUMNS)].copy()
    timestamp = pd.to_datetime(
        features["order_ts"],
        format="%Y-%m-%d %H:%M:%S",
        errors="coerce",
    )
    if timestamp.isna().any():
        raise ValueError(
            f"ETA input contains {int(timestamp.isna().sum())} invalid order_ts values."
        )

    hour = timestamp.dt.hour.astype("int16")
    features["hour"] = hour
    features["is_peak_hour"] = hour.between(19, 21, inclusive="both").astype("int8")
    features["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    features["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

    normalized_counts = {
        int(key): int(value)
        for key, value in freq_counts.items()
        if not pd.isna(key)
    }
    restaurant_ids = pd.to_numeric(features["restaurant_id"], errors="coerce")
    features["restaurant_frequency"] = (
        restaurant_ids.map(normalized_counts).fillna(0).astype("float64")
    )

    weather_normalized = (
        features["weather"].astype("string").str.strip().str.lower()
    )
    rain_indicator = weather_normalized.isin(["rain", "heavy_rain"]).astype("float64")
    rain_indicator = rain_indicator.mask(weather_normalized.isna(), np.nan)
    distance = pd.to_numeric(features["distance_km"], errors="coerce")
    interaction = distance * rain_indicator
    interaction = interaction.mask(weather_normalized.isna(), np.nan)
    features["distance_rain_km"] = interaction
    features["distance_band"] = pd.cut(
        distance,
        bins=[-np.inf, 3.0, 8.0, np.inf],
        labels=["short", "medium", "long"],
        right=True,
    ).astype("object")

    original_rows = len(features)
    features = features.merge(
        _restaurant_lookup(),
        on="restaurant_id",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    if len(features) != original_rows:
        raise AssertionError("Restaurant join changed the ETA row count.")
    features = features.drop(columns=["restaurant_id", "order_ts"])
    return features
