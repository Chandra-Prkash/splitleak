import numpy as np
import pandas as pd
import pytest

from splitleak import FAIL, check_folds

# 24 month-end snapshots, 5 rows each
DATA = pd.DataFrame({"date": np.repeat(pd.date_range("2020-01-31", periods=24, freq="ME"), 5),
                     "x": np.arange(120)})


def fold(train_months, test_month):
    return np.arange(train_months * 5), np.arange(test_month * 5, test_month * 5 + 5)


def windows(findings):
    return [f for f in findings if f.check == "outcome-window" and f.level == FAIL]


def test_every_leaking_fold_is_named():
    # fold 1 leaves a 6-month gap, fold 2 none
    found = windows(check_folds(DATA, [fold(6, 12), fold(18, 18)], date="date", horizon="6mo"))
    assert len(found) == 1 and found[0].message.startswith("fold 2: ")


def test_gap_as_long_as_the_horizon_passes():
    folds = (fold(n, n + 6) for n in (6, 12))  # a generator, as splitter.split() returns
    assert not windows(check_folds(DATA, folds, date="date", horizon="6mo"))


def test_no_folds_is_an_error():
    with pytest.raises(ValueError, match="nothing was checked"):
        check_folds(DATA, [], date="date")


def test_scikit_learn_splitter():
    try:
        from sklearn.model_selection import TimeSeriesSplit
    except ImportError as e:
        pytest.skip(f"scikit-learn unavailable: {e}")
    plain = TimeSeriesSplit(n_splits=3, test_size=10)
    gapped = TimeSeriesSplit(n_splits=3, test_size=10, gap=35)  # gap is counted in rows
    args = {"date": "date", "horizon": "6mo"}
    assert len(windows(check_folds(DATA, plain.split(DATA), **args))) == 3
    assert not windows(check_folds(DATA, gapped.split(DATA), **args))
