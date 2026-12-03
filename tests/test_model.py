"""Protocol helpers of tardis.model: splits, folds, baselines, metrics, conformal intervals."""

import numpy as np
import pandas as pd
import pytest

from tardis.features import TARGET
from tardis.model import (
    SPLITS,
    baseline_predictions,
    conformal_quantile,
    drop_covid,
    interval,
    interval_report,
    month_block_folds,
    regression_metrics,
)


def test_splits_are_ordered_and_do_not_overlap():
    ends = [pd.Timestamp(SPLITS[s][1]) for s in ("train", "validation", "test")]
    starts = [pd.Timestamp(SPLITS[s][0]) for s in ("train", "validation", "test")]
    for end, next_start in zip(ends[:-1], starts[1:], strict=True):
        assert end < next_start


def test_month_block_folds_never_split_a_month_and_train_precedes_test():
    months = pd.Series(np.repeat(pd.date_range("2020-01", periods=10, freq="MS"), 3))
    folds = month_block_folds(months, n_splits=4)
    assert len(folds) == 4
    for tr, te in folds:
        train_months, test_months = set(months.iloc[tr]), set(months.iloc[te])
        assert not train_months & test_months
        assert max(train_months) < min(test_months)
        assert len(te) % 3 == 0  # whole months (3 rows each)


def test_drop_covid_removes_march_2020_to_june_2021():
    train = pd.DataFrame({"month": pd.date_range("2020-01", "2021-08", freq="MS")})
    kept = drop_covid(train)["month"].dt.strftime("%Y-%m").tolist()
    assert kept == ["2020-01", "2020-02", "2021-07", "2021-08"]


def test_baselines_use_only_known_values():
    train = pd.DataFrame({TARGET: [2.0, 4.0]})
    frame = pd.DataFrame({"lag_1": [1.0, 5.0], "lag_2": [7.0, 8.0], "lag_12": [3.0, 6.0]})
    h1 = baseline_predictions(train, frame, horizon=1)
    assert h1["baseline_train_mean"].tolist() == [3.0, 3.0]
    assert h1["baseline_previous_month"].tolist() == [1.0, 5.0]
    assert h1["baseline_same_month_last_year"].tolist() == [3.0, 6.0]
    h2 = baseline_predictions(train, frame, horizon=2)
    assert h2["baseline_last_known_month_lag_2"].tolist() == [7.0, 8.0]


def test_regression_metrics():
    m = regression_metrics([1.0, 2.0, 3.0], [2.0, 2.0, 5.0])
    assert m["mae"] == pytest.approx(1.0)
    assert m["rmse"] == pytest.approx(round(np.sqrt(5 / 3), 4))
    assert m["n"] == 3
    weighted = regression_metrics([0.0, 0.0], [1.0, 3.0], weights=[3, 1])
    assert weighted["mae"] == pytest.approx(1.5)


def test_conformal_quantile_is_at_least_the_textbook_order_statistic():
    # Textbook split conformal: k-th smallest score, k = ceil((n + 1) * (1 - alpha)).
    # The implementation takes np.quantile(level = k / n, method="higher"), which can return
    # the next order statistic: slightly wider intervals, coverage guarantee preserved.
    scores = np.arange(1, 11, dtype=float)  # n = 10, alpha = 0.2 -> k = 9
    k = int(np.ceil((len(scores) + 1) * 0.8))
    textbook = np.sort(scores)[k - 1]
    assert textbook == 9.0
    assert conformal_quantile(scores, alpha=0.2) == 10.0  # current, conservative behaviour
    assert conformal_quantile(scores, alpha=0.2) >= textbook
    assert conformal_quantile(np.array([1.0, 2.0]), alpha=0.2) == 2.0  # level capped at 1


def test_conformal_interval_covers_at_least_nominal_on_exchangeable_data():
    rng = np.random.default_rng(0)
    calib, test = rng.normal(size=2000), rng.normal(size=20000)
    q = conformal_quantile(np.abs(calib), alpha=0.2)
    lo, hi = interval(np.zeros_like(test), q)
    assert interval_report(test, lo, hi)["coverage"] == pytest.approx(0.8, abs=0.02)


def test_interval_constant_and_normalized():
    lo, hi = interval([10.0, 10.0], q=2.0)
    assert lo.tolist() == [8.0, 8.0] and hi.tolist() == [12.0, 12.0]
    lo, hi = interval([10.0, 10.0], q=2.0, sigma=[1.0, 3.0])
    assert lo.tolist() == [8.0, 4.0] and hi.tolist() == [12.0, 16.0]


def test_interval_report_coverage_width_and_winkler_score():
    r = interval_report(y=[5.0, 12.0], lo=[4.0, 8.0], hi=[6.0, 10.0], alpha=0.2)
    assert r["coverage"] == 0.5
    assert r["mean_width_min"] == 2.0
    # second point is 2 above the upper bound: penalty 2 / 0.2 * 2 = 20
    assert r["interval_score"] == pytest.approx((2 + 2 + 20) / 2)
