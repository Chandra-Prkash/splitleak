# splitleak

[![CI](https://github.com/Chandra-Prkash/splitleak/actions/workflows/ci.yml/badge.svg)](https://github.com/Chandra-Prkash/splitleak/actions/workflows/ci.yml)

**[▶ Try it in your browser](https://splitleak.streamlit.app/)**

**Your train and test dates don't overlap. Your model can still be cheating.**

If a model predicts what happens *next* (churn, loan default, readmission), each training label is
decided by events *after* its date. When that window runs into the test period, the model learns from
the future it is tested on. Comparing dates alone does not show it. `splitleak` does.

## I found this in my own project

My [churn model](https://github.com/Chandra-Prkash/customer-churn-rfm-sql) trained on a 30 Sep 1997
snapshot and tested on 31 Dec 1997. The dates looked fine. The 6-month outcome windows were not:

```text
FAIL  outcome-window: 23,500 training labels are decided by events up to 89 days after the first
      test date (1997-12-31). ... Keep training rows dated 1997-06-30 or earlier.
```

With the leak, gradient boosting scored highest (ROC-AUC 0.807, logistic regression 0.806). After
fixing it, logistic regression won (0.805) and boosting fell to 0.794. Reproduce the check:

```bash
python examples/churn_leak.py
```

## Use it

```bash
pip install git+https://github.com/Chandra-Prkash/splitleak
splitleak train.csv test.csv --target churned --date snapshot_date --horizon 6mo --entity customer_id
```

The exit code is 1 when a check fails, so it can stop a CI pipeline. From Python:

```python
from splitleak import check

findings = check(train_df, test_df, target="churned", date="snapshot_date", horizon="6mo")
```

## Cross-validation

A time-series splitter keeps folds in date order but can still leak through the outcome window.
Check every fold:

```python
from sklearn.model_selection import TimeSeriesSplit
from splitleak import check_folds

df = df.sort_values("snapshot_date").reset_index(drop=True)
splitter = TimeSeriesSplit(n_splits=5)
findings = check_folds(df, splitter.split(df), date="snapshot_date", horizon="6mo")
```

`TimeSeriesSplit(gap=...)` counts rows, not days, so a gap that looks large enough may not be.

## What it checks

| Check | Fails or warns when | Needs |
|---|---|---|
| `outcome-window` | training outcomes run past the first test date | `--date`, `--horizon` |
| `time-order` | training rows are dated in the test period | `--date` |
| `duplicates` | the same row is in both sets (warns if only id or date differ) | nothing |
| `shared-entities` | the same customer or patient is in both, with no time split | `--entity` |
| `target-proxy` | one column alone predicts the target almost perfectly | `--target` |

## Limits

- It reads finished tables. It can't see a feature that was calculated using later data unless that
  feature predicts the target almost perfectly.
- No failures means these checks found nothing, not that the data is leak-free.
- The target check covers two-class and numeric targets.
- `check` expects test data that comes after training. Cross-validation folds go through `check_folds`,
  which is available from Python only, not the command line.

For broader audits, including your code and notebooks, see
[LeakLens](https://github.com/eyadstein/leaklens) and [Deepchecks](https://github.com/deepchecks/deepchecks).
`splitleak` is a small tool for the outcome-window problem.

MIT licence.
