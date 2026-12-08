"""Part C Task 2: approved-K customer profiles and PCA summaries."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from partC_customer_segmentation_step1 import (  # noqa: E402
    FEATURE_COLUMNS,
    N_INIT,
    RANDOM_STATE,
    standardize_customer_features,
)

APPROVED_K = 3
EXPECTED_STEP1_K3_WCSS = 900.642647
EXPECTED_CUSTOMERS = 1800

PROFILE_RULES = {
    "monthly_orders": {
        "high": (
            "Frequent orderers",
            "Offer a loyalty streak reward to encourage retention of frequent ordering.",
        ),
        "low": (
            "Occasional orderers",
            "Send a targeted win-back reminder with a limited-time return offer.",
        ),
    },
    "avg_order_value_inr": {
        "high": (
            "Higher-basket customers",
            "Test premium add-ons or bundles and track average basket value.",
        ),
        "low": (
            "Value-focused customers",
            "Promote value bundles and measure conversion without broad discounting.",
        ),
    },
    "promo_share": {
        "high": (
            "Promotion-responsive customers",
            "Use targeted offers with a holdout to measure incremental orders and discount cost.",
        ),
        "low": (
            "Low-promotion customers",
            "Prioritize loyalty or convenience messages over broad discounts.",
        ),
    },
    "late_night_share": {
        "high": (
            "Late-night orderers",
            "Align late-night availability messages and support coverage with this segment.",
        ),
        "low": (
            "Low late-night-ordering customers",
            "Test campaigns outside late-night periods; do not infer a precise meal-time preference.",
        ),
    },
}


def fit_approved_k3(
    customers: pd.DataFrame,
) -> tuple[object, np.ndarray, KMeans]:
    """Reuse Step 1 scaling and refit only the approved deterministic K=3 solution."""
    scaler, standardized = standardize_customer_features(customers)
    model = KMeans(
        n_clusters=APPROVED_K,
        n_init=N_INIT,
        random_state=RANDOM_STATE,
    )
    labels = model.fit_predict(standardized)
    if not np.isclose(
        model.inertia_, EXPECTED_STEP1_K3_WCSS, rtol=0, atol=1e-4
    ):
        raise AssertionError(
            "Recreated K=3 WCSS differs from approved Step 1 result; "
            "stopping to protect the approved clustering."
        )
    return scaler, standardized, model


def build_segment_profiles(
    customers: pd.DataFrame,
    labels: np.ndarray,
    scaler,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return unscaled feature means and standardized segment mean evidence."""
    if len(customers) != len(labels):
        raise ValueError("Customer rows and cluster labels differ in length.")
    tagged = customers.copy()
    tagged["segment"] = np.asarray(labels, dtype=np.int64) + 1
    profiles = (
        tagged.groupby("segment", sort=True)
        .agg(
            customer_count=("customer_id", "size"),
            **{
                column: (column, "mean")
                for column in FEATURE_COLUMNS
            },
        )
        .reset_index()
    )
    raw_means = profiles.loc[:, list(FEATURE_COLUMNS)]
    standardized_means = pd.DataFrame(
        scaler.transform(raw_means),
        columns=FEATURE_COLUMNS,
        index=profiles["segment"],
    )
    return profiles, standardized_means


def propose_profile_names_and_actions(
    profiles: pd.DataFrame,
    standardized_means: pd.DataFrame,
) -> list[dict[str, str | int | float]]:
    """Create evidence-based candidate names/actions for user approval."""
    proposals = []
    for _, profile in profiles.iterrows():
        segment = int(profile["segment"])
        z_means = standardized_means.loc[segment]
        dominant_feature = str(z_means.abs().idxmax())
        z_score = float(z_means[dominant_feature])
        direction = "high" if z_score >= 0 else "low"
        name, action = PROFILE_RULES[dominant_feature][direction]
        raw_mean = float(profile[dominant_feature])
        evidence = (
            f"{dominant_feature} is the strongest standardized segment distinction "
            f"({z_score:+.3f} SD from the overall mean; unscaled segment mean "
            f"{raw_mean:.4f})."
        )
        proposals.append(
            {
                "segment": segment,
                "candidate_name": name,
                "evidence": evidence,
                "proposed_action": action,
            }
        )
    return proposals


def build_pca_summary(
    standardized: np.ndarray,
    cluster_centers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Fit four-component PCA and project the three standardized K=3 centroids."""
    pca = PCA(n_components=len(FEATURE_COLUMNS), svd_solver="full")
    pca.fit(standardized)
    ratios = pca.explained_variance_ratio_
    ratio_sum = float(ratios.sum())
    if len(ratios) != 4 or abs(ratio_sum - 1.0) > 1e-6:
        raise AssertionError(
            f"PCA variance-ratio check failed: count={len(ratios)}, sum={ratio_sum}."
        )
    cumulative = np.cumsum(ratios)
    components_95 = int(np.searchsorted(cumulative, 0.95, side="left") + 1)
    centroid_coordinates = pca.transform(cluster_centers)[:, :2]
    if centroid_coordinates.shape != (APPROVED_K, 2):
        raise AssertionError("Expected PC1/PC2 coordinates for all three centroids.")
    return ratios, centroid_coordinates, components_95, float(cumulative[1])


def replace_task2_section(report: str, section: str) -> str:
    """Append or replace only Task 2 while preserving the entire Task 1 section."""
    match = re.search(r"(?m)^## Task 2:", report)
    if match is None:
        return report.rstrip() + "\n\n" + section.rstrip() + "\n"
    next_heading = re.search(r"(?m)^## Task \d+:", report[match.end():])
    end = match.end() + next_heading.start() if next_heading else len(report)
    updated = report[:match.start()] + section.rstrip() + "\n\n" + report[end:].lstrip("\n")
    if not updated.startswith(report[:match.start()]):
        raise AssertionError("Task 2 update altered preceding report content.")
    return updated


def format_profile_table(profiles: pd.DataFrame) -> str:
    headers = ["Segment", "Customers", *FEATURE_COLUMNS]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in profiles.iterrows():
        cells = [
            str(int(row["segment"])),
            str(int(row["customer_count"])),
            *(f"{float(row[column]):.4f}" for column in FEATURE_COLUMNS),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def format_candidate_table(
    proposals: list[dict[str, str | int | float]],
) -> str:
    lines = [
        "| Segment | Candidate business name | Evidence from actual profile | One proposed action |",
        "|---:|---|---|---|",
    ]
    for proposal in proposals:
        lines.append(
            f"| {proposal['segment']} | {proposal['candidate_name']} | "
            f"{proposal['evidence']} | {proposal['proposed_action']} |"
        )
    return "\n".join(lines)


def format_pca_tables(
    ratios: np.ndarray,
    centroid_coordinates: np.ndarray,
) -> tuple[str, str]:
    ratio_lines = [
        "| Component | Explained variance ratio | Cumulative ratio |",
        "|---|---:|---:|",
    ]
    cumulative = np.cumsum(ratios)
    ratio_lines.extend(
        f"| PC{index + 1} | {ratio:.6f} | {cumulative[index]:.6f} |"
        for index, ratio in enumerate(ratios)
    )
    centroid_lines = [
        "| Segment | PC1 | PC2 |",
        "|---:|---:|---:|",
    ]
    centroid_lines.extend(
        f"| {segment} | {point[0]:.6f} | {point[1]:.6f} |"
        for segment, point in enumerate(centroid_coordinates, start=1)
    )
    return "\n".join(ratio_lines), "\n".join(centroid_lines)


def main() -> None:
    customers_path = ROOT / "data" / "customers.csv"
    report_path = ROOT / "reports" / "partC_customer_intelligence.md"
    if not customers_path.is_file():
        raise FileNotFoundError(f"Missing customer data: {customers_path}")
    if not report_path.is_file():
        raise FileNotFoundError(
            f"Run Step 1 first; expected report is missing: {report_path}"
        )

    report = report_path.read_text(encoding="utf-8")
    if "User-approved K=3 for Task 2." not in report:
        raise AssertionError("Task 1 report does not record user approval of K=3.")
    customers = pd.read_csv(customers_path)
    if len(customers) != EXPECTED_CUSTOMERS:
        raise AssertionError(
            f"Expected {EXPECTED_CUSTOMERS} customers, got {len(customers)}."
        )

    scaler, standardized, model = fit_approved_k3(customers)
    labels = model.labels_
    segment_counts = np.bincount(labels, minlength=APPROVED_K)
    if len(segment_counts) != 3 or np.any(segment_counts == 0):
        raise AssertionError("Approved K=3 must produce three nonempty segments.")
    if int(segment_counts.sum()) != EXPECTED_CUSTOMERS:
        raise AssertionError("Segment counts do not sum to 1,800.")

    profiles, standardized_means = build_segment_profiles(
        customers, labels, scaler
    )
    if len(profiles) != 3 or int(profiles["customer_count"].sum()) != 1800:
        raise AssertionError("Profile table must contain three segments totaling 1,800.")
    proposals = propose_profile_names_and_actions(profiles, standardized_means)

    ratios, centroid_coordinates, components_95, pc12_ratio = build_pca_summary(
        standardized, model.cluster_centers_
    )
    if abs(float(ratios.sum()) - 1.0) > 1e-6:
        raise AssertionError("PCA explained-variance ratios do not sum to one.")

    profile_table = format_profile_table(profiles)
    candidate_table = format_candidate_table(proposals)
    ratio_table, centroid_table = format_pca_tables(ratios, centroid_coordinates)
    limitation = (
        f"The PC1-PC2 projection retains {pc12_ratio:.1%} of total variance, "
        f"so {1.0 - pc12_ratio:.1%} of variation is not visible in two dimensions. "
        "PCA maximizes overall variance without using cluster labels, so separation "
        "or overlap in the projection does not by itself validate segment quality."
    )
    section = f"""## Task 2: Segment profiles and PCA

Approved K=3 was reproduced with Step 1's standardization function, feature order, n_init={N_INIT}, and random_state={RANDOM_STATE}. Only K=3 was fitted; the K=2-7 sweep was not repeated. Recreated WCSS={model.inertia_:.6f}, matching the approved Step 1 result. Assertions passed: total customers={len(customers)}, three nonempty segments, and all profile counts sum to 1,800.

### Segment profiles: means in original units

{profile_table}

### Candidate business names and actions for user approval

These names and actions are evidence-based proposals, not approved labels or decisions.

{candidate_table}

### PCA on the same four standardized features

Explained variance:

{ratio_table}

Minimum components retaining at least 95% of variance: **{components_95}**.

K=3 centroid coordinates in PC1/PC2:

{centroid_table}

PCA limitation evidence (two sentences): {limitation}
"""
    updated_report = replace_task2_section(report, section)
    report_path.write_text(updated_report, encoding="utf-8")

    print(f"Approved clustering: K=3; reproduced WCSS={model.inertia_:.6f}")
    print(f"Segment counts: {segment_counts.tolist()}; total={int(segment_counts.sum())}")
    print("Original-scale segment profiles:")
    print(profile_table)
    print("Candidate names, evidence, and actions are included in the Task 2 report for approval.")
    print(f"PCA explained-variance ratios: {ratios.tolist()}")
    print(f"Components retaining at least 95% variance: {components_95}")
    print(f"PC1/PC2 centroid coordinates:\n{centroid_table}")
    print(f"PCA two-dimensional retained variance: {pc12_ratio:.6f}")
    print("PASS: 1,800 customers, three nonempty segments, PCA ratio sum within 1e-6.")
    print(f"Appended Task 2 results without changing Task 1: {report_path}")


if __name__ == "__main__":
    main()
