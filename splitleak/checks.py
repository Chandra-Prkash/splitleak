"""Checks for leakage between a training table and a test table."""
from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

FAIL, WARN, INFO = "FAIL", "WARN", "INFO"


@dataclass(frozen=True)
class Finding:
    level: str
    check: str
    message: str


def parse_horizon(text: str) -> pd.DateOffset:
    """'30d', '4w', '6mo' or '1y' -> a date offset."""
    m = re.fullmatch(r"\s*(\d+)\s*(d|w|mo|y)\s*", str(text).lower())
    if not m or int(m[1]) == 0:
        raise ValueError(f"horizon must look like 30d, 4w, 6mo or 1y, not {text!r}")
    unit = {"d": "days", "w": "weeks", "mo": "months", "y": "years"}[m[2]]
    return pd.DateOffset(**{unit: int(m[1])})


def _dates(df: pd.DataFrame, col: str, name: str) -> pd.Series:
    try:
        d = pd.to_datetime(df[col])
    except (ValueError, TypeError) as e:
        raise ValueError(f"{name}: column {col!r} is not a date: {e}") from None
    if d.isna().any():
        raise ValueError(f"{name}: column {col!r} has {int(d.isna().sum())} empty dates")
    return d


def check_time(train, test, date, horizon=None) -> list[Finding]:
    tr, te = _dates(train, date, "train"), _dates(test, date, "test")
    start = te.min()
    out = []
    late = int((tr >= start).sum())
    if late:
        out.append(Finding(FAIL, "time-order",
            f"{late:,} of {len(tr):,} training rows are dated on or after the first test date "
            f"({start.date()}). The model learns from the period it is tested on."))
    if horizon is None:
        out.append(Finding(INFO, "outcome-window",
            "Not checked. If the target describes what happens after the date "
            "(churn, default, readmission), pass the horizon, e.g. --horizon 6mo."))
        return out
    offset = parse_horizon(horizon)
    ends = tr + offset
    bad = (ends > start) & (tr < start)
    if bad.any():
        days = (ends[bad].max() - start).days
        safe = (start - offset).date()
        # DateOffset month arithmetic is not exactly reversible at month ends
        while pd.Timestamp(safe) + offset > start:
            safe = (pd.Timestamp(safe) - pd.Timedelta(days=1)).date()
        out.append(Finding(FAIL, "outcome-window",
            f"{int(bad.sum()):,} training labels are decided by events up to {days} days after "
            f"the first test date ({start.date()}). Those events had not happened when the model "
            f"would first be used. Keep training rows dated {safe} or earlier."))
    return out


def check_duplicates(train, test, ignore=()) -> list[Finding]:
    cols = [c for c in train.columns if c in test.columns]
    out = []

    def share(columns):
        key = lambda df: pd.util.hash_pandas_object(df[columns].astype(str), index=False)
        return int(key(test).isin(set(key(train))).sum())

    exact = share(cols)
    if exact:
        out.append(Finding(FAIL, "duplicates",
            f"{exact:,} test rows also appear, identical in every column, in the training data."))
        return out
    rest = [c for c in cols if c not in ignore]
    if rest and len(rest) < len(cols):
        same = share(rest)
        if same:
            out.append(Finding(WARN, "duplicates",
                f"{same:,} test row(s) ({same / len(test):.1%}) match a training row on everything "
                "except id and date. Normal if your columns take few values; a leak if the same "
                "record was saved twice."))
    return out


def check_entities(train, test, entity, timed) -> list[Finding]:
    both = test[entity].isin(set(train[entity].dropna()))
    if not both.any():
        return []
    n = int(test.loc[both, entity].nunique())
    share = both.mean()
    if timed:
        return [Finding(INFO, "shared-entities",
            f"{n:,} values of {entity!r} are in both sets ({share:.0%} of test rows). Expected for "
            "a split by time. It is a problem only if the model must work on new ones.")]
    return [Finding(WARN, "shared-entities",
        f"{n:,} values of {entity!r} are in both sets ({share:.0%} of test rows). The model can "
        "recognise them instead of learning the pattern. Split by group if it must work on new ones.")]


def _auc(score: pd.Series, y: pd.Series) -> float:
    pos = int(y.sum())
    neg = len(y) - pos
    return (score.rank()[y].sum() - pos * (pos + 1) / 2) / (pos * neg)


def check_proxies(train, test, target, ignore=(), threshold=0.98) -> list[Finding]:
    """Flag a single column that predicts the test target almost perfectly."""
    y_tr, y_te = train[target], test[target]
    classes = pd.concat([y_tr, y_te]).dropna().unique()
    binary = len(classes) == 2
    if not binary and not pd.api.types.is_numeric_dtype(y_te):
        return [Finding(INFO, "target-proxy", "Not checked: only two-class or numeric targets.")]
    if binary:
        positive = sorted(classes)[1]
        y_tr, y_te = y_tr == positive, y_te == positive
        if y_te.nunique() < 2:
            return [Finding(INFO, "target-proxy", "Not checked: the test set has only one class.")]
    out = []
    for col in test.columns:
        if col == target or col in ignore or col not in train.columns:
            continue
        if pd.api.types.is_numeric_dtype(train[col]) and pd.api.types.is_numeric_dtype(test[col]):
            x = test[col].astype(float)
            x = x.fillna(train[col].median())
        else:
            # learn each category's mean target on train only, then score the test rows
            means = y_tr.astype(float).groupby(train[col].astype(str)).mean()
            x = test[col].astype(str).map(means).fillna(y_tr.mean())
        candidates = [(x, "values")]
        if test[col].isna().any():
            candidates.append((test[col].isna().astype(float), "empty cells"))
        for series, what in candidates:
            if series.nunique(dropna=True) < 2:
                continue
            if binary:
                strength, label = max(a := _auc(series, y_te), 1 - a), "ROC-AUC"
            else:
                strength = abs(series.rank().corr(y_te.rank()))
                label = "rank correlation"
            if strength >= threshold:
                out.append(Finding(FAIL, "target-proxy",
                    f"Column {col!r} ({what}) alone predicts the target on test with {label} "
                    f"{strength:.3f}. Check that it is known before the outcome happens."))
                break
    return out


def check(train: pd.DataFrame, test: pd.DataFrame, *, target=None, date=None, horizon=None,
          entity=None) -> list[Finding]:
    """Run every check that the arguments allow. FAIL findings mean the score can't be trusted."""
    if not len(train) or not len(test):
        raise ValueError("train and test must both have rows")
    for col in filter(None, (target, date, entity)):
        for name, df in (("train", train), ("test", test)):
            if col not in df.columns:
                raise ValueError(f"{name} has no column {col!r}. Columns: {', '.join(map(str, df.columns))}")
    if horizon and not date:
        raise ValueError("a horizon needs a date column")
    ids = tuple(c for c in (date, entity) if c)
    findings = []
    if date:
        findings += check_time(train, test, date, horizon)
    findings += check_duplicates(train, test, ignore=ids)
    if entity:
        findings += check_entities(train, test, entity, timed=bool(date))
    if target:
        findings += check_proxies(train, test, target, ignore=ids)
    return sorted(findings, key=lambda f: [FAIL, WARN, INFO].index(f.level))


def check_folds(data: pd.DataFrame, folds, **kwargs) -> list[Finding]:
    """Run check() on every cross-validation fold.

    ``folds`` yields (train_positions, test_positions), as ``splitter.split(data)`` does in
    scikit-learn. Takes the same keyword arguments as check(). Each message starts with the fold
    number, counted from 1.
    """
    findings = []
    number = 0
    for number, (train_at, test_at) in enumerate(folds, start=1):
        for f in check(data.iloc[train_at], data.iloc[test_at], **kwargs):
            findings.append(Finding(f.level, f.check, f"fold {number}: {f.message}"))
    if not number:
        raise ValueError("folds is empty, so nothing was checked")
    return sorted(findings, key=lambda f: [FAIL, WARN, INFO].index(f.level))
