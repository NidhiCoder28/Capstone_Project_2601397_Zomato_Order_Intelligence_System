"""Reproducible Part B Stage 1 ETA regression workflow.

Run from the repository root with the project Python environment:
    python scripts/partB_eta_regression_steps1_8.py
The test split is loaded only after all model choices have been made.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import RAW_FEATURE_COLUMNS, build_features  # noqa: E402
from src.models.eta import make_eta_pipeline  # noqa: E402

TARGET = "delivery_time_min"
ALPHAS = np.logspace(-4, 3, 10)
CV = KFold(n_splits=5, shuffle=True, random_state=42)
LOG_FIELDS = [
    "run_id", "model", "data_version", "params_json", "cv_rmse_mean",
    "cv_rmse_std", "val_rmse", "test_rmse", "test_mae", "test_r2", "notes",
]


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def cv_summary(pipe, X, y, cv=CV):
    scores = -cross_val_score(
        pipe, X, y, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1
    )
    return float(scores.mean()), float(scores.std())


def markdown_table(frame):
    if frame.empty:
        return "_(No rows.)_"
    out = frame.copy()
    for col in out.select_dtypes(include=["float"]).columns:
        out[col] = out[col].map(lambda x: "" if pd.isna(x) else f"{x:.6f}")
    header = "| " + " | ".join(map(str, out.columns)) + " |"
    sep = "| " + " | ".join(["---"] * len(out.columns)) + " |"
    body = ["| " + " | ".join(map(str, row)) + " |" for row in out.fillna("").itertuples(index=False, name=None)]
    return "\n".join([header, sep, *body])


def main():
    start = time.time()
    data = ROOT / "data"
    train_path = data / "train.csv"
    train = pd.read_csv(train_path)
    if TARGET not in train:
        raise ValueError(f"{train_path} has no {TARGET} column")
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    data_hash = hashlib.sha256(train_path.read_bytes()).hexdigest()
    X = train.drop(columns=[TARGET])
    y = train[TARGET].astype(float)

    # This is the one ETA holdout split. All CV, model comparisons, and XGBoost
    # early stopping use the remaining 80%; the test file is not read here.
    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    records, val_candidates = [], []

    def record(model, params, cv_mean, cv_std, val_score, notes=""):
        run_id = f"{model}_{len(records)+1:03d}"
        records.append({
            "run_id": run_id, "model": model, "data_version": data_hash,
            "params_json": json.dumps(params, sort_keys=True),
            "cv_rmse_mean": cv_mean, "cv_rmse_std": cv_std,
            "val_rmse": val_score, "test_rmse": "", "test_mae": "",
            "test_r2": "", "notes": notes,
        })
        return run_id

    def evaluate_candidate(name, estimator, params, linear=False, cv=CV, notes=""):
        pipe = make_eta_pipeline(estimator, freq_counts, linear_family=linear)
        cv_mean, cv_std = cv_summary(pipe, X_fit, y_fit, cv=cv)
        fitted = clone(pipe).fit(X_fit, y_fit)
        validation_rmse = rmse(y_val, fitted.predict(X_val))
        run_id = record(name, params, cv_mean, cv_std, validation_rmse, notes)
        val_candidates.append({
            "name": name, "params": params, "val_rmse": validation_rmse,
            "cv_mean": cv_mean, "cv_std": cv_std, "run_id": run_id,
            "linear": linear,
        })
        return fitted, cv_mean, cv_std, validation_rmse

    baseline = float(y_fit.mean())
    baseline_full_train = float(y.mean())
    baseline_val = rmse(y_val, np.repeat(baseline, len(y_val)))
    record("training_mean_baseline", {"prediction": "eta_fit mean"}, np.nan, np.nan, baseline_val,
           "Mean baseline learned on ETA fit partition only.")

    # The rank check is on the dense training-only linear design, intercept included.
    linear_template = make_eta_pipeline(LinearRegression(), freq_counts, linear_family=True)
    fit_features = linear_template.named_steps["features"].transform(X_fit)
    fit_preprocessor = linear_template.named_steps["preprocess"]
    design = fit_preprocessor.fit_transform(fit_features)
    if hasattr(design, "toarray"):
        design = design.toarray()
    design_with_intercept = np.column_stack([np.ones(len(design)), design])
    rank = int(np.linalg.matrix_rank(design_with_intercept))
    expected_rank = design_with_intercept.shape[1]
    print(f"Linear design rank including intercept: {rank} / {expected_rank}")
    if rank != expected_rank:
        raise AssertionError("Linear-family design matrix is not full column rank.")

    linear_fit, _, _, _ = evaluate_candidate(
        "LinearRegression", LinearRegression(), {}, linear=True
    )
    linear_names = linear_fit.named_steps["preprocess"].get_feature_names_out()
    coefs = linear_fit.named_steps["model"].coef_
    top_coef = pd.DataFrame({"feature": linear_names, "coefficient_minutes": coefs})
    top_coef["abs_coefficient"] = top_coef.coefficient_minutes.abs()
    top_coef = top_coef.nlargest(3, "abs_coefficient")

    knn_rows = []
    for k in range(3, 32, 2):
        fitted, cm, cs, vm = evaluate_candidate(
            "KNeighborsRegressor", KNeighborsRegressor(n_neighbors=k, n_jobs=-1),
            {"n_neighbors": k}, linear=True,
        )
        knn_rows.append({"k": k, "cv_rmse_mean": cm, "cv_rmse_std": cs, "val_rmse": vm})
    knn_cv_best_k = min(knn_rows, key=lambda row: row["cv_rmse_mean"])["k"]

    regularization_rows = []
    reg_best = {}
    for family, constructor in [
        ("Ridge", lambda a: Ridge(alpha=a)),
        ("Lasso", lambda a: Lasso(alpha=a, max_iter=20000, tol=1e-4)),
        ("ElasticNet", lambda a: ElasticNet(alpha=a, l1_ratio=0.5, max_iter=20000, tol=1e-4)),
    ]:
        family_results = []
        for alpha in ALPHAS:
            est = constructor(float(alpha))
            fitted, cm, cs, vm = evaluate_candidate(
                family, est, {"alpha": float(alpha), **({"l1_ratio": 0.5} if family == "ElasticNet" else {})},
                linear=True,
            )
            row = {"model": family, "alpha": float(alpha), "cv_rmse_mean": cm,
                   "cv_rmse_std": cs, "val_rmse": vm}
            family_results.append((vm, row, fitted))
            regularization_rows.append(row)
        reg_best[family] = min(family_results, key=lambda item: item[1]["cv_rmse_mean"])
    chosen_lasso = reg_best["Lasso"][2].named_steps["model"]
    lasso_names = reg_best["Lasso"][2].named_steps["preprocess"].get_feature_names_out()
    zero_features = list(np.asarray(lasso_names)[chosen_lasso.coef_ == 0.0])

    # Exhaustive Ridge grid (5-fold CV on eta_fit) and randomized RF search
    # (20 configurations, 3-fold CV on eta_fit). No CV estimator has early stopping.
    from sklearn.model_selection import GridSearchCV
    ridge_grid = GridSearchCV(
        make_eta_pipeline(Ridge(), freq_counts, linear_family=True),
        {"model__alpha": ALPHAS}, scoring="neg_root_mean_squared_error", cv=CV,
        n_jobs=-1, refit=False,
    ).fit(X_fit, y_fit)
    rf_space = {
        "model__n_estimators": [30, 50, 80],
        "model__max_depth": [8, 14, None],
        "model__min_samples_leaf": [3, 8, 15],
        "model__max_features": [0.7, 1.0],
    }
    rf_cv = KFold(n_splits=3, shuffle=True, random_state=42)
    rf_search = RandomizedSearchCV(
        make_eta_pipeline(RandomForestRegressor(random_state=42, n_jobs=1), freq_counts),
        rf_space, n_iter=20, scoring="neg_root_mean_squared_error", cv=rf_cv,
        random_state=42, n_jobs=-1, refit=False,
    ).fit(X_fit, y_fit)
    rf_rows = []
    for i, params in enumerate(rf_search.cv_results_["params"]):
        clean_params = {k.replace("model__", ""): v for k, v in params.items()}
        est = RandomForestRegressor(random_state=42, n_jobs=1, **clean_params)
        cv_mean = float(-rf_search.cv_results_["mean_test_score"][i])
        cv_std = float(rf_search.cv_results_["std_test_score"][i])
        fitted = make_eta_pipeline(est, freq_counts).fit(X_fit, y_fit)
        vm = rmse(y_val, fitted.predict(X_val))
        run_id = record("RandomForestRegressor", clean_params, cv_mean, cv_std, vm,
                        "Randomized-search sample; 3-fold CV on ETA fit partition.")
        val_candidates.append({"name": "RandomForestRegressor", "params": clean_params,
                               "val_rmse": vm, "cv_mean": cv_mean, "cv_std": cv_std,
                               "run_id": run_id, "linear": False})
        rf_rows.append({"params": json.dumps(clean_params, sort_keys=True),
                        "cv_rmse_mean": cv_mean, "cv_rmse_std": cv_std, "val_rmse": vm})

    # XGBoost early stopping is fitted only against the one ETA validation set.
    xgb_template = make_eta_pipeline(
        XGBRegressor(n_estimators=1000, learning_rate=0.04, max_depth=5,
                     subsample=0.9, colsample_bytree=0.9, objective="reg:squarederror",
                     eval_metric="rmse", early_stopping_rounds=40, random_state=42,
                     n_jobs=-1, verbosity=0), freq_counts,
    )
    xf = xgb_template.named_steps["features"].transform(X_fit)
    xv = xgb_template.named_steps["features"].transform(X_val)
    pp = xgb_template.named_steps["preprocess"]
    xfit = pp.fit_transform(xf, y_fit)
    xval = pp.transform(xv)
    xgb = xgb_template.named_steps["model"]
    xgb.fit(xfit, y_fit, eval_set=[(xval, y_val)], verbose=False)
    xgb_vm = rmse(y_val, xgb.predict(xval))
    best_iteration = int(xgb.best_iteration)
    xgb_params = {"n_estimators": best_iteration + 1, "learning_rate": 0.04,
                  "max_depth": 5, "subsample": 0.9, "colsample_bytree": 0.9}
    xgb_run = record("XGBRegressor_early_stop", xgb_params, np.nan, np.nan, xgb_vm,
                     f"Direct fit with early stopping on the shared ETA validation set; best_iteration={best_iteration}; not used in CV/search.")
    val_candidates.append({"name": "XGBRegressor", "params": xgb_params, "val_rmse": xgb_vm,
                           "cv_mean": np.nan, "cv_std": np.nan, "run_id": xgb_run,
                           "linear": False})

    # The RF CV winner's OOB score and two importance views use only eta_fit/eta_val.
    rf_winner = min([c for c in val_candidates if c["name"] == "RandomForestRegressor"], key=lambda c: c["cv_mean"])
    rf_model = RandomForestRegressor(random_state=42, n_jobs=-1, oob_score=True,
                                     **rf_winner["params"])
    rf_pipe = make_eta_pipeline(rf_model, freq_counts).fit(X_fit, y_fit)
    rf_val_r2 = float(r2_score(y_val, rf_pipe.predict(X_val)))
    rf_oob_r2 = float(rf_pipe.named_steps["model"].oob_score_)
    rf_names = rf_pipe.named_steps["preprocess"].get_feature_names_out()
    rf_impurity = pd.DataFrame({"feature": rf_names,
                                "importance": rf_pipe.named_steps["model"].feature_importances_}).nlargest(5, "importance")
    perm = permutation_importance(rf_pipe, X_val, y_val, n_repeats=5,
                                  random_state=42, scoring="neg_root_mean_squared_error", n_jobs=-1)
    # Permutation is computed on the original pre-feature columns; report those names directly.
    rf_permutation = pd.DataFrame({"feature": X_val.columns,
                                   "importance": perm.importances_mean}).nlargest(5, "importance")

    # Hyperparameters within a family are selected by CV; the shared validation
    # set compares those family winners and the early-stopped XGBoost challenger.
    family_candidates = [
        candidate for candidate in val_candidates
        if candidate["name"] not in {
            "KNeighborsRegressor", "Ridge", "Lasso", "ElasticNet", "RandomForestRegressor"
        }
        or (candidate["name"] == "KNeighborsRegressor" and candidate["params"]["n_neighbors"] == knn_cv_best_k)
        or (candidate["name"] in reg_best and candidate["params"]["alpha"] == reg_best[candidate["name"]][1]["alpha"])
        or (candidate["name"] == "RandomForestRegressor" and candidate["params"] == rf_winner["params"])
    ]
    chosen = min(family_candidates, key=lambda candidate: candidate["val_rmse"])
    chosen_name, chosen_params = chosen["name"], chosen["params"]
    if chosen_name == "XGBRegressor":
        final_estimator = XGBRegressor(
            n_estimators=chosen_params["n_estimators"], learning_rate=chosen_params["learning_rate"],
            max_depth=chosen_params["max_depth"], subsample=chosen_params["subsample"],
            colsample_bytree=chosen_params["colsample_bytree"], objective="reg:squarederror",
            eval_metric="rmse", random_state=42, n_jobs=-1, verbosity=0,
        )
        final_pipe = make_eta_pipeline(final_estimator, freq_counts).fit(X, y)
    elif chosen_name == "RandomForestRegressor":
        final_pipe = make_eta_pipeline(
            RandomForestRegressor(random_state=42, n_jobs=-1, **chosen_params), freq_counts
        ).fit(X, y)
    elif chosen_name == "KNeighborsRegressor":
        final_pipe = make_eta_pipeline(
            KNeighborsRegressor(n_neighbors=int(chosen_params["n_neighbors"]), n_jobs=-1),
            freq_counts, linear_family=True,
        ).fit(X, y)
    else:
        ests = {"LinearRegression": LinearRegression, "Ridge": Ridge,
                "Lasso": Lasso, "ElasticNet": ElasticNet}
        kw = dict(chosen_params)
        if chosen_name == "Lasso": kw.update(max_iter=20000, tol=1e-4)
        if chosen_name == "ElasticNet": kw.update(max_iter=20000, tol=1e-4)
        final_pipe = make_eta_pipeline(ests[chosen_name](**kw), freq_counts, linear_family=True).fit(X, y)

    # Test is first loaded after selection and full-training refit.
    test = pd.read_csv(data / "test.csv")
    X_test, y_test = test.drop(columns=[TARGET]), test[TARGET].astype(float)
    pred = final_pipe.predict(X_test)
    test_rmse, test_mae, test_r2 = rmse(y_test, pred), float(mean_absolute_error(y_test, pred)), float(r2_score(y_test, pred))
    baseline_test = rmse(y_test, np.repeat(float(y.mean()), len(y_test)))
    reduction = 1 - test_rmse / baseline_test
    residual = y_test.to_numpy() - pred
    test_out = test.copy()
    test_out["residual"] = residual
    city_rmse = test_out.groupby("city", dropna=False).apply(
        lambda g: rmse(g[TARGET], g[TARGET] - g.residual), include_groups=False
    ).rename("rmse_minutes").reset_index()
    distance = pd.to_numeric(test_out["distance_km"], errors="coerce")
    test_out["distance_segment"] = pd.cut(distance, [-np.inf, 3, 8, np.inf], labels=["short (≤3 km)", "medium (>3–8 km)", "long (>8 km)"])
    band_rows = []
    for band, group in test_out.dropna(subset=["distance_segment"]).groupby("distance_segment", observed=False):
        band_rows.append({"segment": str(band), "n": len(group), "rmse_minutes": rmse(group[TARGET], group[TARGET]-group.residual),
                          "residual_std_minutes": float(group.residual.std(ddof=1))})
    missing_distance = test_out[distance.isna()]
    band_rows.append({"segment": "distance missing", "n": len(missing_distance),
                      "rmse_minutes": rmse(missing_distance[TARGET], missing_distance[TARGET]-missing_distance.residual),
                      "residual_std_minutes": float(missing_distance.residual.std(ddof=1))})
    band_table = pd.DataFrame(band_rows)
    chosen_record = next(r for r in records if r["run_id"] == chosen["run_id"])
    records.remove(chosen_record)
    chosen_record["run_id"] = "FINAL"
    chosen_record["test_rmse"], chosen_record["test_mae"], chosen_record["test_r2"] = test_rmse, test_mae, test_r2
    # Only the FINAL row receives test metrics.
    records.append(chosen_record)
    (ROOT / "experiments").mkdir(exist_ok=True)
    pd.DataFrame(records, columns=LOG_FIELDS).to_csv(ROOT / "experiments" / "experiment_log.csv", index=False)

    artifact = ROOT / "models" / "eta_pipeline.joblib"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, artifact, compress=3)
    artifact_bytes = artifact.stat().st_size
    artifact_hash = hashlib.sha256(artifact.read_bytes()).hexdigest()
    reloaded = joblib.load(artifact)
    smoke = reloaded.predict(X_test.head(5))
    if len(smoke) != 5 or not np.isfinite(smoke).all():
        raise AssertionError("Saved ETA artifact failed its five-row prediction check.")
    if artifact_bytes >= 25 * 1024 * 1024:
        raise AssertionError(f"ETA artifact exceeds 25 MB: {artifact_bytes} bytes")

    # Linear coefficient dummy interpretation uses the OHE dropped category.
    cat_encoder = linear_fit.named_steps["preprocess"].named_transformers_["categorical"].named_steps["onehot"]
    categorical_columns = linear_fit.named_steps["features"].transform(X_fit).select_dtypes(include=object).columns
    cat_baselines = "; ".join(
        f"{column}={categories[0]}"
        for column, categories in zip(categorical_columns, cat_encoder.categories_)
    )
    feature_names = list(linear_names)
    category_base_note = "One-hot coefficients compare a category with its dropped first category."
    reg_table = pd.DataFrame(regularization_rows)
    rf_cv_table = pd.DataFrame(rf_rows)
    knn_table = pd.DataFrame(knn_rows)
    excluded = [
        ("order_id", "Unique identifier; no reusable signal."),
        ("customer_id", "Customer identity; excluded for privacy/generalisation."),
        ("cancelled", "Post-order outcome; target leakage."),
        ("refund_issued", "Post-order outcome; target leakage."),
        ("delivery_time_min", "Prediction target."),
        ("prep_time_min", "Excluded: final preparation duration is unknown when ETA is quoted."),
        ("rider_load", "Excluded: actual rider workload is not known at quote time."),
        ("is_value_outlier", "Audit flag derived from target-related order value; not needed at serving."),
        ("restaurant_id", "Raw ID replaced by training-only frequency encoding."),
    ]
    used = set(RAW_FEATURE_COLUMNS)
    leakage = [(c, "Used as quote-time predictor." if c in used else next((r for x, r in excluded if x == c), "Not in serving feature set.")) for c in train.columns]
    limitations = (
        "The model learns historical associations and can be less accurate when traffic, weather, restaurant operations, or demand differ from the training period.\n"
        f"The least reliable reported segment is {band_table.loc[band_table.rmse_minutes.idxmax(), 'segment']} by RMSE; missing-distance orders cannot be segmented by trip length."
    )
    # 95th residual absolute error provides a plain-language typical-error companion.
    typical = float(np.median(np.abs(residual)))
    report = f"""# Part B Stage 1 — Delivery-time regression

## Framing and protocol

The product goal is to show customers a delivery-time estimate they can trust. This is supervised regression with `delivery_time_min` as the target. RMSE is measured in minutes. The baseline predicts the full Part A training-set mean ({baseline_full_train:.3f} minutes) for every order; its test RMSE is **{baseline_test:.3f} minutes**. The success criterion is at least 30% lower test RMSE than this baseline. The final model {'meets' if reduction >= .30 else 'does not meet'} that criterion ({reduction:.1%} reduction), using the `FINAL` experiment-log row.

The Part A `train.csv` was divided once into an 80% ETA-fit partition and a 20% ETA-validation partition with seed 42. Cross-validation, model comparison, and XGBoost early stopping use only the ETA-fit partition and that shared validation partition. Test data was not loaded until selection and full-training refit were complete. Imputation, scaling, and one-hot categories are fitted inside each training fold/pipeline. Restaurant frequencies use only training `restaurant_id` counts and no target; those counts are stored in the fitted FunctionTransformer.

## Feature and leakage register

`build_features` is the first pipeline step. It joins restaurant metadata, derives hour, peak hour (19–21 inclusive), hour sine/cosine, training restaurant frequency, distance×rain interaction, and distance bands. Unknown restaurant IDs map to 0. `prep_time_min` and `rider_load` are excluded because these final observed values are unavailable when an ETA is first shown.

| orders.csv column | Decision / reason |
|---|---|
""" + "\n".join(f"| `{col}` | {reason} |" for col, reason in leakage) + f"""

Linear-family pipelines use `OneHotEncoder(drop="first", handle_unknown="ignore")`; tree pipelines use full one-hot encoding. Linear design rank with intercept: **{rank} / {expected_rank}** (full column rank). Numeric values use median imputation and scaling; categorical values use most-frequent imputation and one-hot encoding.

## Linear and KNN validation

Five-fold shuffled CV (seed 42) on ETA-fit chose KNN k={min(knn_rows,key=lambda r:r['cv_rmse_mean'])['k']}. A numeric coefficient is the change in predicted minutes per one standard-deviation change in that scaled feature, holding other features fixed. A one-hot coefficient is a difference in minutes from that variable's named dropped baseline, not an absolute effect. Dropped baselines: {cat_baselines}.

Largest linear coefficients by absolute size:

{markdown_table(top_coef[['feature','coefficient_minutes']])}

KNN validation grid:

{markdown_table(knn_table)}

## Regularisation and tuning

The exhaustive Ridge grid and the Lasso/ElasticNet logarithmic grids each use the ten alpha values below and five-fold CV on ETA-fit. L1 regularisation (Lasso) can set coefficients exactly to zero; L2 (Ridge) shrinks coefficients but ordinarily does not make them exactly zero. Lasso selected alpha={reg_best['Lasso'][1]['alpha']:.6g}, with {len(zero_features)} exact zeros: {', '.join(map(str, zero_features)) if zero_features else 'none'}.

| Model | Selected alpha | Validation RMSE |
|---|---:|---:|
""" + "\n".join(f"| {m} | {reg_best[m][1]['alpha']:.6g} | {reg_best[m][1]['val_rmse']:.6f} |" for m in reg_best) + f"""

Full regularisation grid results:

{markdown_table(reg_table)}

Exhaustive Ridge search sampled {len(ridge_grid.cv_results_['params'])} configurations. Randomized forest search evaluated {len(rf_search.cv_results_['params'])} configurations with three-fold CV and seed 42; no early stopping was used inside cross-validation or search.

## Tree ensemble diagnostics

The random forest OOB R² on ETA-fit is **{rf_oob_r2:.6f}**; its R² on the shared ETA-validation set is **{rf_val_r2:.6f}**. XGBoost early stopping used the same ETA-validation split and selected best iteration **{best_iteration}**. Impurity importance favours features used for many/splitting gains, while permutation importance measures validation-score loss after shuffling; they can disagree because of correlated predictors and different importance definitions.

Random forest impurity importance:

{markdown_table(rf_impurity)}

Random forest validation permutation importance:

{markdown_table(rf_permutation)}

## Final test evaluation and error analysis

Chosen model by ETA-validation RMSE: **{chosen_name}** with `{json.dumps(chosen_params, sort_keys=True)}`. Test RMSE **{test_rmse:.3f} min**, MAE **{test_mae:.3f} min**, and R² **{test_r2:.4f}**. A typical absolute error is about **{typical:.1f} minutes** (median absolute error).

Residual is actual minus predicted. Test residual mean: **{residual.mean():.3f} min**; sample standard deviation: **{residual.std(ddof=1):.3f} min**.

RMSE by city:

{markdown_table(city_rmse)}

Distance bands use short ≤3 km, medium >3 to 8 km, and long >8 km. Missing distances are excluded from these bands and shown separately.

{markdown_table(band_table)}

Distance-band RMSEs {'show' if band_table.iloc[:3].rmse_minutes.is_monotonic_increasing else 'do not show'} a widening pattern with distance in this test run. Present estimates with appropriate uncertainty, especially for the least reliable segment identified above.

{limitations}

## Experiment log and artefact

The experiment log contains {len(records)} runs and records the SHA-256 of `data/train.csv` ({data_hash}). All test columns are blank except the single `FINAL` row. `val_rmse` is always calculated on the shared validation set from a fit on ETA-fit; the FINAL value is from the selected configuration before full-training refit.

Saved pipeline: `models/eta_pipeline.joblib`; size **{artifact_bytes:,} bytes** ({artifact_bytes/1024/1024:.2f} MiB); SHA-256 **`{artifact_hash}`**. It was reloaded and used to predict five rows from `data/test.csv`. Never load a model file from an untrusted source.

Runtime: {time.time()-start:.1f} seconds.
"""
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "partB_eta_model.md").write_text(report, encoding="utf-8")
    print(f"Chosen model: {chosen_name}; test RMSE={test_rmse:.3f}; baseline RMSE={baseline_test:.3f}; improvement={reduction:.1%}")
    print(f"Experiment rows={len(records)}; FINAL is the sole row with test metrics.")
    print(f"Artifact size={artifact_bytes} bytes; SHA-256={artifact_hash}; five-row reload prediction passed.")


if __name__ == "__main__":
    main()
