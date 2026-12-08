"""Part C Task 1: customer clustering evaluation with reusable exact metrics."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURE_COLUMNS = (
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
)
K_VALUES = tuple(range(2, 8))
RANDOM_STATE = 42
N_INIT = 10


def standardize_customer_features(
    customers: pd.DataFrame,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
) -> tuple[StandardScaler, np.ndarray]:
    """Fit one StandardScaler and return dense standardized feature rows."""
    missing = set(feature_columns).difference(customers.columns)
    if missing:
        raise ValueError(f"Customer data is missing required features: {sorted(missing)}")
    values = customers.loc[:, list(feature_columns)].to_numpy(dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Clustering features must be finite and complete.")
    scaler = StandardScaler()
    scaled = scaler.fit_transform(values)
    return scaler, scaled


def exact_pairwise_euclidean_distances(scaled_features: np.ndarray) -> np.ndarray:
    """Calculate the exact all-points Euclidean distance matrix once."""
    distances = squareform(pdist(scaled_features, metric="euclidean"))
    if not np.isfinite(distances).all():
        raise ValueError("Pairwise distance matrix contains non-finite values.")
    return distances


def exact_dunn_index(
    distance_matrix: np.ndarray,
    labels: np.ndarray,
) -> float:
    """Exact Dunn = minimum cross-cluster point distance / maximum cluster diameter."""
    labels = np.asarray(labels)
    if distance_matrix.shape != (len(labels), len(labels)):
        raise ValueError("Distance matrix and label dimensions do not match.")
    clusters = np.unique(labels)
    if len(clusters) < 2:
        raise ValueError("Dunn index requires at least two nonempty clusters.")

    members = [np.flatnonzero(labels == cluster) for cluster in clusters]
    if any(len(indices) == 0 for indices in members):
        raise ValueError("Dunn index received an empty cluster.")

    maximum_intra_cluster_distance = 0.0
    for indices in members:
        if len(indices) > 1:
            diameter = float(distance_matrix[np.ix_(indices, indices)].max())
            maximum_intra_cluster_distance = max(
                maximum_intra_cluster_distance, diameter
            )
    if maximum_intra_cluster_distance <= 0:
        raise ValueError("Dunn index is undefined when all cluster diameters are zero.")

    minimum_inter_cluster_distance = float("inf")
    for left in range(len(members)):
        for right in range(left + 1, len(members)):
            separation = float(
                distance_matrix[np.ix_(members[left], members[right])].min()
            )
            minimum_inter_cluster_distance = min(
                minimum_inter_cluster_distance, separation
            )
    return minimum_inter_cluster_distance / maximum_intra_cluster_distance


def evaluate_kmeans_range(
    scaled_features: np.ndarray,
    distance_matrix: np.ndarray,
    k_values: tuple[int, ...] = K_VALUES,
) -> list[dict[str, float | int]]:
    """Fit each requested K and reuse the same distance matrix for exact Dunn."""
    results: list[dict[str, float | int]] = []
    for k in k_values:
        estimator = KMeans(
            n_clusters=k,
            n_init=N_INIT,
            random_state=RANDOM_STATE,
        )
        labels = estimator.fit_predict(scaled_features)
        cluster_sizes = np.bincount(labels, minlength=k)
        if len(np.unique(labels)) != k or np.any(cluster_sizes == 0):
            raise AssertionError(f"KMeans produced an empty cluster for K={k}.")
        wcss = float(estimator.inertia_)
        dunn = float(exact_dunn_index(distance_matrix, labels))
        if not np.isfinite(wcss) or not np.isfinite(dunn):
            raise AssertionError(f"Non-finite metric for K={k}.")
        results.append(
            {
                "k": int(k),
                "wcss": wcss,
                "dunn": dunn,
                "min_cluster_size": int(cluster_sizes.min()),
            }
        )
    if len(results) != 6:
        raise AssertionError(f"Expected six K results, got {len(results)}.")
    return results


def elbow_k_by_endpoint_chord(
    results: list[dict[str, float | int]],
) -> int:
    """Return the interior K farthest from the normalized endpoint chord."""
    ks = np.asarray([row["k"] for row in results], dtype=np.float64)
    wcss = np.asarray([row["wcss"] for row in results], dtype=np.float64)
    span = float(wcss[0] - wcss[-1])
    if span <= 0:
        raise ValueError("Cannot locate an elbow when WCSS does not decrease.")
    x = (ks - ks[0]) / (ks[-1] - ks[0])
    y = (wcss - wcss[-1]) / span
    distance_from_chord = np.abs(y - (1.0 - x)) / np.sqrt(2.0)
    interior = distance_from_chord[1:-1]
    return int(ks[1:-1][int(np.argmax(interior))])


def propose_k_from_dunn(
    results: list[dict[str, float | int]],
) -> int:
    """Propose the K with the highest exact Dunn index; ties choose lower K."""
    return int(max(results, key=lambda row: (row["dunn"], -row["k"]))["k"])


def write_customer_intelligence_report(
    results: list[dict[str, float | int]],
    customer_count: int,
    elbow_k: int,
    proposed_k: int,
    report_path: Path,
) -> None:
    """Create the Task 1 report; never overwrite an existing report."""
    if report_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing report without permission: {report_path}"
        )
    best_dunn = max(results, key=lambda row: (row["dunn"], -row["k"]))
    lines = [
        "| K | WCSS (inertia) | Exact Dunn index | Minimum cluster size |",
        "|---:|---:|---:|---:|",
    ]
    lines.extend(
        f"| {row['k']} | {row['wcss']:.6f} | {row['dunn']:.6f} | "
        f"{row['min_cluster_size']} |"
        for row in results
    )
    section = f"""# Part C Customer Intelligence

## Task 1: Customer segmentation metrics

Input rows: {customer_count}. Features were standardized with StandardScaler in this order: {", ".join(FEATURE_COLUMNS)}. KMeans used n_init={N_INIT} and random_state={RANDOM_STATE} for K=2 through K=7.

The exact Euclidean pairwise distance matrix was computed once from standardized features and reused for every K. Dunn index is the minimum inter-cluster point distance divided by the maximum intra-cluster point distance; no centroid approximation was used.

{chr(10).join(lines)}

Elbow evidence: the maximum-distance-to-endpoint-chord estimate is K={elbow_k}. Dunn evidence: the highest exact Dunn index is at K={int(best_dunn["k"])} ({float(best_dunn["dunn"]):.6f}). Proposed K={proposed_k}, selected by highest exact Dunn; compare this proposal with the elbow evidence. This is a proposal only. Task 2 must wait for the user's K approval and personal justification.
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8") as report:
        report.write(section)


def main() -> None:
    customers_path = ROOT / "data" / "customers.csv"
    report_path = ROOT / "reports" / "partC_customer_intelligence.md"
    script_path = Path(__file__)
    if not customers_path.is_file():
        raise FileNotFoundError(f"Required customer data not found: {customers_path}")

    customers = pd.read_csv(customers_path)
    scaler, scaled_features = standardize_customer_features(customers)
    distances = exact_pairwise_euclidean_distances(scaled_features)
    results = evaluate_kmeans_range(scaled_features, distances)
    elbow_k = elbow_k_by_endpoint_chord(results)
    proposed_k = propose_k_from_dunn(results)

    if len(results) != 6:
        raise AssertionError("Expected exactly six result rows.")
    if not all(
        np.isfinite(float(row["wcss"])) and np.isfinite(float(row["dunn"]))
        for row in results
    ):
        raise AssertionError("All WCSS and Dunn metrics must be finite.")

    write_customer_intelligence_report(
        results,
        customer_count=len(customers),
        elbow_k=elbow_k,
        proposed_k=proposed_k,
        report_path=report_path,
    )
    print(f"Customer rows: {len(customers)}")
    print(f"Standardized features: {', '.join(FEATURE_COLUMNS)}")
    print("KMeans: n_init=10, random_state=42, K=2..7")
    print("Pairwise Euclidean distances computed once and reused.")
    print("K | WCSS (inertia) | exact Dunn | minimum cluster size")
    for row in results:
        print(
            f"{row['k']} | {row['wcss']:.6f} | "
            f"{row['dunn']:.6f} | {row['min_cluster_size']}"
        )
    print(f"Elbow evidence K: {elbow_k}")
    print(f"Highest-Dunn proposed K: {proposed_k}")
    print(f"PASS: six rows, finite metrics, nonempty clusters for every K.")
    print(f"Report saved: {report_path}")


if __name__ == "__main__":
    main()
