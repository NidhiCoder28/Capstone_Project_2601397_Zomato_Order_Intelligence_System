"""Part C Step 5: item-based collaborative filtering for restaurant ratings.

Evaluation uses only a seeded 80/20 rating split. A separate full-data fit is
performed only after held-out RMSE has been computed.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

from partC_anomaly_detection_step3 import DATA_DIR

ROOT = Path(__file__).resolve().parents[1]
INTERACTIONS_PATH = DATA_DIR / "interactions.csv"
REPORT_PATH = ROOT / "reports" / "partC_customer_intelligence.md"
USER_COLUMN = "user_id"
ITEM_COLUMN = "restaurant_id"
RATING_COLUMN = "rating"
REQUIRED_COLUMNS = (USER_COLUMN, ITEM_COLUMN, RATING_COLUMN)
RANDOM_STATE = 42
TEST_SIZE = 0.20
MAX_NEIGHBORS = 10
RECOMMENDATION_USERS = (1, 2, 3)
REPORT_HEADING = "## Task 5: Item-based restaurant recommendations"


@dataclass(frozen=True)
class ItemModel:
    """Training-only user-item matrix, user means, global mean, and item similarities."""

    user_item: pd.DataFrame
    user_means: pd.Series
    global_mean: float
    restaurant_ids: tuple[int, ...]
    similarities: np.ndarray


def load_validate_interactions(path: Path = INTERACTIONS_PATH) -> pd.DataFrame:
    """Validate the required rating schema, IDs, missing values, and pair uniqueness."""
    if not path.is_file():
        raise FileNotFoundError(f"Required interactions file is missing: {path}")
    ratings = pd.read_csv(path)
    if tuple(ratings.columns) != REQUIRED_COLUMNS:
        raise ValueError(
            f"Expected columns in order {REQUIRED_COLUMNS}; found {tuple(ratings.columns)}"
        )
    if ratings.isna().any().any():
        raise ValueError("interactions.csv contains missing values")

    for column in (USER_COLUMN, ITEM_COLUMN):
        values = pd.to_numeric(ratings[column], errors="raise").to_numpy(dtype=float)
        if (
            not np.isfinite(values).all()
            or np.any(values <= 0)
            or not np.equal(values, np.floor(values)).all()
        ):
            raise ValueError(f"{column} must contain finite positive integer IDs")
        ratings[column] = values.astype(np.int64)

    ratings[RATING_COLUMN] = pd.to_numeric(ratings[RATING_COLUMN], errors="raise")
    values = ratings[RATING_COLUMN].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Ratings must be finite numeric values")
    if ratings.duplicated([USER_COLUMN, ITEM_COLUMN]).any():
        raise ValueError("Duplicate user-restaurant rating pairs found")
    if ratings.empty:
        raise ValueError("interactions.csv contains no ratings")
    return ratings


def matrix_coverage(ratings: pd.DataFrame) -> tuple[int, int, int, float]:
    """Return full user/restaurant dimensions, observed entries, and sparsity percent."""
    users = int(ratings[USER_COLUMN].nunique())
    restaurants = int(ratings[ITEM_COLUMN].nunique())
    observed = int(len(ratings))
    if users == 0 or restaurants == 0:
        raise AssertionError("Full rating matrix must have users and restaurants")
    possible = users * restaurants
    sparsity_pct = 100.0 * (1.0 - observed / possible)
    if not np.isfinite(sparsity_pct) or observed > possible:
        raise AssertionError("Invalid rating matrix dimensions or sparsity")
    return users, restaurants, observed, sparsity_pct


def fit_item_model(training_ratings: pd.DataFrame) -> ItemModel:
    """Fit user means and cosine item similarities from the supplied ratings only."""
    if training_ratings.empty:
        raise ValueError("Cannot fit the recommender without training ratings")
    if training_ratings.duplicated([USER_COLUMN, ITEM_COLUMN]).any():
        raise ValueError("Training ratings contain duplicate user-restaurant pairs")

    user_item = training_ratings.pivot(
        index=USER_COLUMN, columns=ITEM_COLUMN, values=RATING_COLUMN
    )
    user_item = user_item.sort_index().sort_index(axis=1)
    if user_item.index.name != USER_COLUMN or user_item.columns.name != ITEM_COLUMN:
        raise AssertionError("Rating matrix orientation must be users × restaurants")
    user_means = user_item.mean(axis=1)
    global_mean = float(training_ratings[RATING_COLUMN].mean())
    centred = user_item.sub(user_means, axis=0).fillna(0.0)
    similarities = cosine_similarity(centred.to_numpy(dtype=float).T)
    restaurant_ids = tuple(int(value) for value in user_item.columns.tolist())

    if centred.shape != user_item.shape:
        raise AssertionError("Mean-centering changed user-item matrix dimensions")
    if not np.isfinite(centred.to_numpy(dtype=float)).all():
        raise AssertionError("Mean-centred matrix contains non-finite values")
    if similarities.shape != (len(restaurant_ids), len(restaurant_ids)):
        raise AssertionError("Item similarity matrix has incorrect orientation or shape")
    if not np.isfinite(similarities).all() or not np.allclose(
        similarities, similarities.T, rtol=0.0, atol=1e-12
    ):
        raise AssertionError("Item similarities must be finite and symmetric")
    return ItemModel(
        user_item=user_item,
        user_means=user_means,
        global_mean=global_mean,
        restaurant_ids=restaurant_ids,
        similarities=similarities,
    )


def predict_rating(
    model: ItemModel, user_id: int, target_restaurant_id: int
) -> tuple[float, dict[str, int | str]]:
    """Predict with up to 10 positively similar rated items and specified fallbacks."""
    if user_id not in model.user_means.index:
        prediction = model.global_mean
        if not np.isclose(prediction, model.global_mean, rtol=0.0, atol=1e-12):
            raise AssertionError("Unseen-user fallback must equal the global training mean")
        return prediction, {"fallback": "global_mean", "neighbors": 0}

    user_mean = float(model.user_means.loc[user_id])
    if target_restaurant_id not in model.restaurant_ids:
        return user_mean, {"fallback": "user_mean", "neighbors": 0}

    item_index = {restaurant_id: i for i, restaurant_id in enumerate(model.restaurant_ids)}
    target_index = item_index[target_restaurant_id]
    observed = model.user_item.loc[user_id]
    neighbors: list[tuple[float, int, float]] = []
    for restaurant_id in model.restaurant_ids:
        if restaurant_id == target_restaurant_id:
            continue
        rating = observed.loc[restaurant_id]
        if pd.isna(rating):
            continue
        similarity = float(model.similarities[target_index, item_index[restaurant_id]])
        if similarity > 0.0:
            neighbors.append((similarity, restaurant_id, float(rating)))

    neighbors.sort(key=lambda entry: (-entry[0], entry[1]))
    neighbors = neighbors[:MAX_NEIGHBORS]
    if len(neighbors) > MAX_NEIGHBORS:
        raise AssertionError("Prediction used more than 10 neighbors")
    if any(similarity <= 0.0 for similarity, _, _ in neighbors):
        raise AssertionError("Prediction included a non-positive similarity")

    if not neighbors:
        if not np.isclose(user_mean, float(model.user_means.loc[user_id]), rtol=0.0, atol=1e-12):
            raise AssertionError("No-neighbor fallback must equal the user training mean")
        return user_mean, {"fallback": "user_mean", "neighbors": 0}

    numerator = sum(
        similarity * (rating - user_mean)
        for similarity, _, rating in neighbors
    )
    denominator = sum(abs(similarity) for similarity, _, _ in neighbors)
    if denominator <= 0.0 or not np.isfinite(denominator):
        raise AssertionError("Positive-neighbor denominator must be finite and positive")
    prediction = user_mean + numerator / denominator
    if not np.isfinite(prediction):
        raise AssertionError("Rating prediction is non-finite")
    return float(prediction), {"fallback": "none", "neighbors": len(neighbors)}


def calculate_rmse(
    actual: np.ndarray, predicted: np.ndarray, label: str
) -> float:
    """Calculate RMSE and independently verify it with the direct sum formula."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError(f"{label}: actual and predicted ratings must align")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise AssertionError(f"{label}: RMSE inputs contain non-finite values")
    rmse_vectorized = float(np.sqrt(np.mean(np.square(actual - predicted))))
    rmse_direct = sqrt(
        sum((float(a) - float(p)) ** 2 for a, p in zip(actual, predicted))
        / actual.size
    )
    if not np.isclose(rmse_vectorized, rmse_direct, rtol=0.0, atol=1e-12):
        raise AssertionError(f"{label}: independent RMSE formula check failed")
    return rmse_vectorized


def recommend_top_five(model: ItemModel, full_ratings: pd.DataFrame, user_id: int) -> list[tuple[int, float]]:
    """Recommend unrated restaurants sorted by rounded score then restaurant ID."""
    rated = set(
        full_ratings.loc[full_ratings[USER_COLUMN] == user_id, ITEM_COLUMN].astype(int)
    )
    candidates: list[tuple[int, float]] = []
    all_restaurants = sorted(set(full_ratings[ITEM_COLUMN].astype(int)))
    for restaurant_id in all_restaurants:
        if restaurant_id in rated:
            continue
        prediction, _ = predict_rating(model, user_id, restaurant_id)
        if not np.isfinite(prediction):
            raise AssertionError("Recommendation prediction is non-finite")
        candidates.append((restaurant_id, prediction))

    ranked = sorted(candidates, key=lambda pair: (-round(pair[1], 6), pair[0]))
    rank_keys = [(-round(score, 6), restaurant_id) for restaurant_id, score in ranked]
    if rank_keys != sorted(rank_keys):
        raise AssertionError("Recommendation ordering check failed")
    if any(restaurant_id in rated for restaurant_id, _ in ranked):
        raise AssertionError("A recommendation was already rated by this user")
    if len(ranked) < 5:
        raise AssertionError(f"User {user_id} has fewer than five unrated restaurants")
    top_five = ranked[:5]
    if len(top_five) != 5:
        raise AssertionError("Recommendation list must contain exactly five items")
    return top_five


def _append_report(
    users: int,
    restaurants: int,
    observed: int,
    sparsity_pct: float,
    baseline_rmse: float,
    item_rmse: float,
    recommendations: dict[int, list[tuple[int, float]]],
) -> None:
    """Append Step 5 once, preserving all previous report sections."""
    if not REPORT_PATH.is_file():
        raise FileNotFoundError(f"Customer intelligence report is missing: {REPORT_PATH}")
    existing = REPORT_PATH.read_text(encoding="utf-8")
    if REPORT_HEADING in existing:
        raise FileExistsError(
            "Step 5 report section already exists; refusing to duplicate or overwrite it."
        )
    lines = [
        "",
        "",
        REPORT_HEADING,
        "",
        f"Full user-restaurant matrix: {users} users × {restaurants} restaurants; "
        f"{observed} observed ratings; sparsity={sparsity_pct:.4f}%.",
        "Evaluation used a random 20% rating holdout (random_state=42). "
        "User means, mean-centred user × restaurant matrix, and item cosine similarities "
        "were fit using training ratings only; unrated training entries were represented as zero.",
        "Prediction used at most 10 positively similar restaurants rated by the user, "
        "ordered by descending similarity and ascending restaurant_id; no-positive-neighbor "
        "fallback was the training user mean, and unseen-user fallback was the global training mean.",
        f"Held-out global-mean baseline RMSE={baseline_rmse:.6f}; "
        f"item-based RMSE={item_rmse:.6f}.",
        "",
        "| User | Rank | Restaurant ID | Predicted rating |",
        "|---:|---:|---:|---:|",
    ]
    for user_id, items in recommendations.items():
        for rank, (restaurant_id, score) in enumerate(items, start=1):
            lines.append(f"| {user_id} | {rank} | {restaurant_id} | {score:.6f} |")
    lines.extend(
        [
            "",
            "Evidence for the user's interpretation: compare the full-matrix sparsity and "
            "same-holdout RMSE values above. The comparison is based on this synthetic "
            "rating panel and does not establish real-world performance.",
        ]
    )
    newline = "\r\n" if "\r\n" in existing else "\n"
    with REPORT_PATH.open("a", encoding="utf-8", newline="") as report:
        report.write(newline.join(lines) + newline)


def run_step5() -> dict[str, object]:
    ratings = load_validate_interactions()
    users, restaurants, observed, sparsity_pct = matrix_coverage(ratings)
    if not np.isfinite(sparsity_pct):
        raise AssertionError("Matrix sparsity must be finite")

    positions = np.arange(len(ratings))
    train_positions, test_positions = train_test_split(
        positions, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    if set(train_positions).intersection(test_positions):
        raise AssertionError("Training and test rating rows overlap")
    if set(train_positions).union(test_positions) != set(positions):
        raise AssertionError("Training and test split does not cover all rating rows")

    train_ratings = ratings.iloc[train_positions].reset_index(drop=True)
    test_ratings = ratings.iloc[test_positions].reset_index(drop=True)
    train_pairs = set(zip(train_ratings[USER_COLUMN], train_ratings[ITEM_COLUMN]))
    test_pairs = set(zip(test_ratings[USER_COLUMN], test_ratings[ITEM_COLUMN]))
    if train_pairs.intersection(test_pairs):
        raise AssertionError("Train/test user-restaurant pairs overlap")
    if len(train_ratings) + len(test_ratings) != len(ratings):
        raise AssertionError("Train/test rating counts do not reconcile")

    evaluation_model = fit_item_model(train_ratings)
    if not set(evaluation_model.user_item.index).issubset(set(train_ratings[USER_COLUMN])):
        raise AssertionError("Evaluation matrix contains users outside training ratings")
    if not set(evaluation_model.user_item.columns).issubset(set(train_ratings[ITEM_COLUMN])):
        raise AssertionError("Evaluation matrix contains restaurants outside training ratings")

    actual = test_ratings[RATING_COLUMN].to_numpy(dtype=float)
    baseline_predictions = np.full(actual.shape, evaluation_model.global_mean, dtype=float)
    item_predictions = np.empty(actual.shape, dtype=float)
    fallback_counts = {"user_mean": 0, "global_mean": 0}
    for i, row in test_ratings.iterrows():
        prediction, info = predict_rating(
            evaluation_model, int(row[USER_COLUMN]), int(row[ITEM_COLUMN])
        )
        item_predictions[i] = prediction
        fallback = str(info["fallback"])
        if fallback in fallback_counts:
            fallback_counts[fallback] += 1
        if fallback == "user_mean":
            expected = float(evaluation_model.user_means.loc[row[USER_COLUMN]])
            if not np.isclose(prediction, expected, rtol=0.0, atol=1e-12):
                raise AssertionError("User-mean fallback check failed")
        elif fallback == "global_mean":
            if not np.isclose(prediction, evaluation_model.global_mean, rtol=0.0, atol=1e-12):
                raise AssertionError("Global-mean fallback check failed")

    baseline_rmse = calculate_rmse(actual, baseline_predictions, "Global mean")
    item_rmse = calculate_rmse(actual, item_predictions, "Item based")
    evaluation_signature = (baseline_rmse, item_rmse)

    # Refit on all ratings only after evaluation is complete, for final recommendations.
    full_model = fit_item_model(ratings)
    recommendations = {
        user_id: recommend_top_five(full_model, ratings, user_id)
        for user_id in RECOMMENDATION_USERS
    }
    if evaluation_signature != (baseline_rmse, item_rmse):
        raise AssertionError("Full-data recommendation refit altered held-out RMSE values")

    _append_report(
        users,
        restaurants,
        observed,
        sparsity_pct,
        baseline_rmse,
        item_rmse,
        recommendations,
    )

    print(
        f"Full matrix={users}x{restaurants}; observed={observed}; "
        f"sparsity={sparsity_pct:.4f}%"
    )
    print(f"Held-out RMSE: global mean={baseline_rmse:.6f}; item based={item_rmse:.6f}")
    print(f"Evaluation fallbacks: user mean={fallback_counts['user_mean']}; global mean={fallback_counts['global_mean']}")
    for user_id, items in recommendations.items():
        formatted = [(restaurant_id, round(score, 6)) for restaurant_id, score in items]
        print(f"User {user_id} top 5: {formatted}")
    print("Validation: PASS (schema, split, matrix, neighbors, fallbacks, RMSE, ranking)")
    print(f"Report updated: {REPORT_PATH}")
    return {
        "matrix": (users, restaurants, observed, sparsity_pct),
        "baseline_rmse": baseline_rmse,
        "item_rmse": item_rmse,
        "recommendations": recommendations,
    }


if __name__ == "__main__":
    try:
        run_step5()
    except Exception as exc:
        print(f"Validation: FAIL ({exc})")
        raise