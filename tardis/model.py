"""Train, select and evaluate one- and two-month-ahead models of route delays.

Protocol (validated before training):

- temporal split: train 2018-01..2023-12, validation 2024, test 2025-01..2026-09;
- only rows where every history feature of the horizon is present are modelled;
- the Covid period (2020-03..2021-06) is kept or removed from the training *targets*,
  and the choice is made on the validation set (its values still feed later lags);
- hyper-parameters are tuned on the training period only, with a time-series split over
  blocks of whole months (route statistics are refitted inside each fold by the pipeline);
- the model and the Covid treatment are selected on validation MAE;
- 80 % split-conformal intervals are calibrated on validation residuals of the model trained
  on the training period only (constant width vs width normalised by the route std);
- the test set is evaluated once, at the end.

Usage:
    python -m tardis.model --stage validation   # selection only, the test is not touched
    python -m tardis.model --stage full         # + test evaluation and artifacts
"""

from __future__ import annotations

import argparse
import json
import platform
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tardis.features import (
    ROUTE,
    TARGET,
    RouteStatsEncoder,
    add_history_features,
    add_n_circulated,
    complete_rows,
    model_input_columns,
)

DATA_PATH = Path("data/processed/tgv_regularity_clean.csv")
MODEL_PATH = Path("model.joblib")
METRICS_PATH = Path("results/metrics.json")

SPLITS = {
    "train": ("2018-01-01", "2023-12-01"),
    "validation": ("2024-01-01", "2024-12-01"),
    "test": ("2025-01-01", "2026-09-01"),
}
COVID = ("2020-03-01", "2021-06-01")
HORIZONS = (1, 2)
ALPHA = 0.2  # 80 % intervals
MIN_TRAINS = 30
CV_SPLITS = 4
SEED = 0


# --------------------------------------------------------------------------- data


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the clean dataset and add the number of trains run."""
    return add_n_circulated(pd.read_csv(path, parse_dates=["month"]))


def split_frames(df: pd.DataFrame, horizon: int) -> dict[str, pd.DataFrame]:
    """Feature frames per split, restricted to rows with every history feature present.

    The test rows excluded by that rule are kept under ``"test_excluded"`` (reporting only).
    """
    feats = add_history_features(df, horizon)
    complete = complete_rows(feats, horizon)
    out = {}
    for name, (start, end) in SPLITS.items():
        in_split = (feats["month"] >= start) & (feats["month"] <= end)
        out[name] = feats[in_split & complete].sort_values(["month", *ROUTE])
        out[name] = out[name].reset_index(drop=True)
        if name == "test":
            out["test_excluded"] = feats[in_split & ~complete].reset_index(drop=True)
    return out


def drop_covid(train: pd.DataFrame) -> pd.DataFrame:
    """Remove the Covid months from the training targets."""
    in_covid = train["month"].between(*COVID)
    return train[~in_covid].reset_index(drop=True)


# --------------------------------------------------------------------------- metrics


def regression_metrics(y, pred, weights=None) -> dict[str, float]:
    """MAE, RMSE and R², optionally weighted."""
    return {
        "mae": round(float(mean_absolute_error(y, pred, sample_weight=weights)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y, pred, sample_weight=weights))), 4),
        "r2": round(float(r2_score(y, pred, sample_weight=weights)), 4),
        "n": int(len(y)),
    }


def scoped_metrics(frame: pd.DataFrame, pred) -> dict[str, dict[str, float]]:
    """Metrics on all rows, on rows with >= MIN_TRAINS trains, and weighted by trains run."""
    pred = np.asarray(pred)
    y = frame[TARGET].to_numpy()
    big = (frame["n_circulated"] >= MIN_TRAINS).to_numpy()
    return {
        "all_rows": regression_metrics(y, pred),
        f"min_{MIN_TRAINS}_trains": regression_metrics(y[big], pred[big]),
        "weighted_by_trains": regression_metrics(y, pred, frame["n_circulated"].to_numpy()),
    }


# --------------------------------------------------------------------------- baselines


def baseline_predictions(train: pd.DataFrame, frame: pd.DataFrame, horizon: int) -> dict:
    """(1) training mean, (2) last known month (lag h), (3) same month last year (lag 12)."""
    last_known = "previous_month" if horizon == 1 else f"last_known_month_lag_{horizon}"
    return {
        "baseline_train_mean": np.full(len(frame), train[TARGET].mean()),
        f"baseline_{last_known}": frame[f"lag_{horizon}"].to_numpy(),
        "baseline_same_month_last_year": frame["lag_12"].to_numpy(),
    }


# --------------------------------------------------------------------------- models


def candidate_models() -> dict[str, tuple[Pipeline, dict]]:
    """Pipelines (route stats are always the first step) and their search grids."""
    return {
        "ridge": (
            Pipeline(
                [
                    ("route_stats", RouteStatsEncoder()),
                    ("scale", StandardScaler()),
                    ("model", Ridge()),
                ]
            ),
            {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
        ),
        "random_forest": (
            Pipeline(
                [
                    ("route_stats", RouteStatsEncoder()),
                    ("model", RandomForestRegressor(n_estimators=300, random_state=SEED)),
                ]
            ),
            {
                "model__max_depth": [10, None],
                "model__min_samples_leaf": [5, 20],
                "model__max_features": [0.33, 1.0],
            },
        ),
        "gradient_boosting": (
            Pipeline(
                [
                    ("route_stats", RouteStatsEncoder()),
                    ("model", HistGradientBoostingRegressor(max_iter=300, random_state=SEED)),
                ]
            ),
            {
                "model__learning_rate": [0.03, 0.1],
                "model__max_leaf_nodes": [15, 31],
                "model__min_samples_leaf": [20, 50],
                "model__l2_regularization": [0.0, 1.0],
            },
        ),
    }


def month_block_folds(months: pd.Series, n_splits: int = CV_SPLITS) -> list:
    """TimeSeriesSplit over whole months: a month is never split between train and test."""
    unique = np.sort(months.unique())
    folds = []
    for tr_m, te_m in TimeSeriesSplit(n_splits=n_splits).split(unique):
        tr = np.flatnonzero(months.isin(unique[tr_m]).to_numpy())
        te = np.flatnonzero(months.isin(unique[te_m]).to_numpy())
        folds.append((tr, te))
    return folds


def tune(pipeline: Pipeline, grid: dict, train: pd.DataFrame, horizon: int) -> GridSearchCV:
    """Grid search on the training period with month-block time-series folds."""
    search = GridSearchCV(
        pipeline,
        grid,
        cv=month_block_folds(train["month"]),
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
        refit=True,
    )
    search.fit(train[model_input_columns(horizon)], train[TARGET])
    return search


# --------------------------------------------------------------------------- intervals


def conformal_quantile(scores: np.ndarray, alpha: float = ALPHA) -> float:
    """Split-conformal quantile with the finite-sample correction."""
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def route_sigma(pipeline: Pipeline, X: pd.DataFrame, floor: float) -> np.ndarray:
    """Route std of the target from the training period, floored to avoid zero widths."""
    enc = pipeline.named_steps["route_stats"]
    return np.maximum(enc.transform(X)["route_std_train"].to_numpy(), floor)


def sigma_floor(pipeline: Pipeline) -> float:
    """10th percentile of the training route stds."""
    stds = pipeline.named_steps["route_stats"].stats_["route_std_train"].dropna()
    return float(np.quantile(stds, 0.10))


def interval(pred, q: float, sigma=None) -> tuple[np.ndarray, np.ndarray]:
    """Lower / upper bounds: pred ± q (constant) or pred ± q * sigma (normalised)."""
    half = q if sigma is None else q * np.asarray(sigma)
    return np.asarray(pred) - half, np.asarray(pred) + half


def interval_report(y, lo, hi, alpha: float = ALPHA) -> dict[str, float]:
    """Observed coverage, mean width and mean interval (Winkler) score."""
    y, lo, hi = map(np.asarray, (y, lo, hi))
    width = hi - lo
    penalty = (2 / alpha) * ((lo - y) * (y < lo) + (y - hi) * (y > hi))
    return {
        "coverage": round(float(np.mean((y >= lo) & (y <= hi))), 4),
        "mean_width_min": round(float(np.mean(width)), 4),
        "interval_score": round(float(np.mean(width + penalty)), 4),
        "n": int(len(y)),
    }


def compare_interval_methods(
    y: np.ndarray, pred: np.ndarray, sigma: np.ndarray, months: pd.Series
) -> dict:
    """Cross-calibration inside the validation year (first half <-> second half).

    Each half calibrates the interval evaluated on the other half; reports are averaged.
    The method with the lowest interval score is kept.
    """
    first = (months.dt.month <= 6).to_numpy()
    results = {}
    for method in ("constant", "normalized"):
        s = None if method == "constant" else sigma
        scores = np.abs(y - pred) / (1 if s is None else s)
        reports = []
        for cal, ev in ((first, ~first), (~first, first)):
            q = conformal_quantile(scores[cal])
            lo, hi = interval(pred[ev], q, None if s is None else s[ev])
            reports.append(interval_report(y[ev], lo, hi))
        results[method] = {
            k: round(float(np.mean([r[k] for r in reports])), 4)
            for k in ("coverage", "mean_width_min", "interval_score")
        }
    best = min(results, key=lambda m: results[m]["interval_score"])
    return {"cross_calibration_on_validation": results, "selected": best}


# --------------------------------------------------------------------------- explainability


def grouped_permutation_importance(
    pipeline: Pipeline, frame: pd.DataFrame, horizon: int, n_repeats: int = 10, seed: int = SEED
) -> pd.DataFrame:
    """Increase in MAE when a feature (or the route, as one group) is shuffled."""
    cols = model_input_columns(horizon)
    X, y = frame[cols].reset_index(drop=True), frame[TARGET].to_numpy()
    base = mean_absolute_error(y, pipeline.predict(X))
    groups = {"route (train mean / std)": ROUTE}
    groups |= {c: [c] for c in cols if c not in ROUTE}
    rng = np.random.default_rng(seed)
    rows = []
    for name, group in groups.items():
        deltas = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[group] = X[group].iloc[perm].to_numpy()
            deltas.append(mean_absolute_error(y, pipeline.predict(Xp)) - base)
        rows.append({"feature": name, "mae_increase": np.mean(deltas), "std": np.std(deltas)})
    return pd.DataFrame(rows).sort_values("mae_increase", ascending=False, ignore_index=True)


# --------------------------------------------------------------------------- experiment


@dataclass
class HorizonResult:
    horizon: int
    frames: dict
    validation: dict = field(default_factory=dict)
    selected: dict = field(default_factory=dict)
    pipeline: Pipeline | None = None
    interval: dict = field(default_factory=dict)
    importance: pd.DataFrame | None = None
    test: dict = field(default_factory=dict)
    predictions: dict = field(default_factory=dict)


def select_on_validation(df: pd.DataFrame, horizon: int) -> HorizonResult:
    """Tune every model with and without Covid months, pick the best on validation MAE."""
    frames = split_frames(df, horizon)
    train_all, val = frames["train"], frames["validation"]
    X_val = val[model_input_columns(horizon)]
    res = HorizonResult(horizon=horizon, frames=frames)

    res.validation["rows"] = {k: int(len(frames[k])) for k in SPLITS}
    res.validation["baselines"] = {
        name: scoped_metrics(val, pred)
        for name, pred in baseline_predictions(train_all, val, horizon).items()
    }

    candidates = {}
    for covid in ("with_covid", "without_covid"):
        train = train_all if covid == "with_covid" else drop_covid(train_all)
        for name, (pipe, grid) in candidate_models().items():
            search = tune(pipe, grid, train, horizon)
            pred = search.best_estimator_.predict(X_val)
            key = f"{name}__{covid}"
            candidates[key] = search.best_estimator_
            res.validation[key] = {
                "train_rows": int(len(train)),
                "best_params": {k: v for k, v in search.best_params_.items()},
                "cv_mae": round(float(-search.best_score_), 4),
                "validation": scoped_metrics(val, pred),
            }

    model_keys = [k for k in res.validation if "__" in k]
    best = min(model_keys, key=lambda k: res.validation[k]["validation"]["all_rows"]["mae"])
    best_baseline = min(
        res.validation["baselines"],
        key=lambda k: res.validation["baselines"][k]["all_rows"]["mae"],
    )
    res.pipeline = candidates[best]
    model_name, covid = best.split("__")
    res.selected = {
        "model": model_name,
        "covid_treatment": covid,
        "best_params": res.validation[best]["best_params"],
        "validation_mae": res.validation[best]["validation"]["all_rows"]["mae"],
        "best_baseline": best_baseline,
        "best_baseline_validation_mae": res.validation["baselines"][best_baseline]["all_rows"][
            "mae"
        ],
    }

    # Intervals: calibrated on validation residuals of the train-only model.
    pred_val = res.pipeline.predict(X_val)
    floor = sigma_floor(res.pipeline)
    sigma_val = route_sigma(res.pipeline, X_val, floor)
    comparison = compare_interval_methods(val[TARGET].to_numpy(), pred_val, sigma_val, val["month"])
    method = comparison["selected"]
    scale = 1 if method == "constant" else sigma_val
    q = conformal_quantile(np.abs(val[TARGET].to_numpy() - pred_val) / scale)
    res.interval = {
        "alpha": ALPHA,
        "nominal_coverage": 1 - ALPHA,
        **comparison,
        "method": method,
        "q": round(q, 6),
        "sigma_floor": round(floor, 6),
    }
    res.importance = grouped_permutation_importance(res.pipeline, val, horizon)
    res.predictions["validation"] = val.assign(prediction=pred_val)
    return res


def evaluate_on_test(res: HorizonResult) -> None:
    """Single evaluation on the test period: point metrics and interval coverage."""
    h = res.horizon
    test, train_all = res.frames["test"], res.frames["train"]
    X_test = test[model_input_columns(h)]
    pred = res.pipeline.predict(X_test)
    preds = baseline_predictions(train_all, test, h) | {"selected_model": pred}
    res.test["point"] = {name: scoped_metrics(test, p) for name, p in preds.items()}

    sigma = None
    if res.interval["method"] == "normalized":
        sigma = route_sigma(res.pipeline, X_test, res.interval["sigma_floor"])
    lo, hi = interval(pred, res.interval["q"], sigma)
    y = test[TARGET].to_numpy()
    seen = res.pipeline.named_steps["route_stats"].is_seen(X_test)
    big = (test["n_circulated"] >= MIN_TRAINS).to_numpy()
    res.test["interval"] = {
        "all_rows": interval_report(y, lo, hi),
        f"min_{MIN_TRAINS}_trains": interval_report(y[big], lo[big], hi[big]),
        "routes_seen_in_train": interval_report(y[seen], lo[seen], hi[seen]),
        "routes_unseen_in_train": interval_report(y[~seen], lo[~seen], hi[~seen])
        if (~seen).any()
        else {"n": 0},
        "unseen_routes_count": int(test.loc[~seen, ROUTE].drop_duplicates().shape[0]),
    }
    excluded = res.frames["test_excluded"]
    excluded_unseen = ~res.pipeline.named_steps["route_stats"].is_seen(excluded)
    res.test["excluded_by_history_rule"] = {
        "rows": int(len(excluded)),
        "rows_on_routes_unseen_in_train": int(excluded_unseen.sum()),
        "routes_unseen_in_train": int(
            excluded.loc[excluded_unseen, ROUTE].drop_duplicates().shape[0]
        ),
        "note": "No prediction is made for these rows: they lack at least one history feature "
        "(routes unseen in train start in 2025 and have no 12-month history), so interval "
        "coverage cannot be measured for them under the validated protocol.",
    }
    res.predictions["test"] = test.assign(prediction=pred, lower=lo, upper=hi, seen_route=seen)


def library_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    }


def to_json(results: dict[int, HorizonResult], with_test: bool) -> dict:
    out = {
        "target": TARGET,
        "splits": {k: [v[0][:7], v[1][:7]] for k, v in SPLITS.items()},
        "covid_period": [COVID[0][:7], COVID[1][:7]],
        "min_trains_scope": MIN_TRAINS,
        "selection_metric": "validation MAE (all rows)",
        "library_versions": library_versions(),
        "horizons": {},
    }
    for h, r in results.items():
        imp = r.importance.round(4).to_dict(orient="records") if r.importance is not None else []
        out["horizons"][f"{h}_month_ahead"] = {
            "validation": r.validation,
            "selected": r.selected,
            "interval": r.interval,
            "permutation_importance_validation": imp,
            "test": r.test if with_test else "not evaluated",
        }
    return out


def save_model(results: dict[int, HorizonResult], path: Path = MODEL_PATH) -> None:
    bundle = {
        "target": TARGET,
        "trained_on": [SPLITS["train"][0][:7], SPLITS["train"][1][:7]],
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "library_versions": library_versions(),
        "horizons": {
            h: {
                "pipeline": r.pipeline,
                "input_columns": model_input_columns(h),
                "selected": r.selected,
                "interval": {k: r.interval[k] for k in ("method", "q", "sigma_floor", "alpha")},
            }
            for h, r in results.items()
        },
    }
    joblib.dump(bundle, path, compress=3)


def run_experiment(stage: str = "full", data_path: Path = DATA_PATH) -> dict[int, HorizonResult]:
    df = load_dataset(data_path)
    results = {h: select_on_validation(df, h) for h in HORIZONS}
    if stage == "full":
        for r in results.values():
            evaluate_on_test(r)
        METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
        METRICS_PATH.write_text(json.dumps(to_json(results, True), indent=2))
        save_model(results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the delay models.")
    parser.add_argument("--stage", choices=["validation", "full"], default="full")
    args = parser.parse_args()
    results = run_experiment(args.stage)
    print(json.dumps(to_json(results, args.stage == "full"), indent=2))


if __name__ == "__main__":
    main()
