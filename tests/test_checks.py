import numpy as np
import pandas as pd
import pytest

from splitleak import FAIL, INFO, WARN, check, parse_horizon
from splitleak.__main__ import main


def table(date, n=200, seed=0, start_id=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return pd.DataFrame({"customer_id": np.arange(start_id, start_id + n), "date": date,
                         "spend": rng.normal(100 + 10 * y, 20), "churned": y})


def levels(findings, name):
    return [f.level for f in findings if f.check == name]


ARGS = {"target": "churned", "date": "date", "entity": "customer_id"}


def test_clean_split_has_no_failures():
    found = check(table("1997-06-30"), table("1997-12-31", seed=1, start_id=1000),
                  horizon="6mo", **ARGS)
    assert not [f for f in found if f.level != INFO]


def test_outcome_window_overlap_fails_and_suggests_a_safe_date():
    found = check(table("1997-09-30"), table("1997-12-31", seed=1), horizon="6mo", **ARGS)
    [f] = [f for f in found if f.check == "outcome-window"]
    assert f.level == FAIL and "200 training labels" in f.message and "1997-06-30" in f.message


@pytest.mark.parametrize("test_date", ["1997-12-31", "1997-08-31", "1998-02-28", "1997-03-01"])
@pytest.mark.parametrize("horizon", ["1mo", "6mo", "90d", "1y"])
def test_suggested_date_is_really_safe(test_date, horizon):
    found = check(table("1997-02-28" if test_date == "1997-03-01" else "1997-03-01"),
                  table(test_date, seed=1), date="date", horizon=horizon)
    for f in found:
        if f.check == "outcome-window" and f.level == FAIL:
            safe = pd.Timestamp(f.message.split("dated ")[1].split(" or")[0])
            assert safe + parse_horizon(horizon) <= pd.Timestamp(test_date)


def test_without_horizon_says_it_did_not_check():
    found = check(table("1997-09-30"), table("1997-12-31", seed=1), date="date")
    assert levels(found, "outcome-window") == [INFO]


def test_training_rows_from_the_test_period_fail():
    assert levels(check(table("1998-01-15"), table("1997-12-31", seed=1), date="date"),
                  "time-order") == [FAIL]


def test_identical_rows_fail():
    t = table("1997-06-30")
    assert levels(check(t, t.head(20), target="churned"), "duplicates") == [FAIL]


def test_copy_with_a_new_id_warns():
    t = table("1997-06-30")
    copy = t.head(20).assign(customer_id=lambda d: d.customer_id + 5000)
    assert levels(check(t, copy, entity="customer_id"), "duplicates") == [WARN]


def test_shared_ids_warn_only_without_a_time_split():
    a, b = table("1997-06-30"), table("1997-12-31", seed=1)
    assert levels(check(a, b, entity="customer_id"), "shared-entities") == [WARN]
    assert levels(check(a, b, entity="customer_id", date="date"), "shared-entities") == [INFO]


def proxy(column):
    tr, te = table("1997-06-30"), table("1997-12-31", seed=1, start_id=1000)
    tr["x"], te["x"] = column(tr), column(te)
    return levels(check(tr, te, **ARGS), "target-proxy")


def test_numeric_category_and_empty_cell_proxies_fail():
    assert proxy(lambda d: d.churned * 5 + 1) == [FAIL]
    assert proxy(lambda d: -d.churned) == [FAIL]
    assert proxy(lambda d: d.churned.map({0: "active", 1: "closed"})) == [FAIL]
    assert proxy(lambda d: pd.Series(np.where(d.churned == 1, 1.0, np.nan))) == [FAIL]


def test_unique_text_column_is_not_a_proxy():
    assert proxy(lambda d: "row-" + d.customer_id.astype(str)) == []


def test_numeric_target_proxy():
    tr = pd.DataFrame({"price": range(50), "tax": [v * 0.18 for v in range(50)]})
    te = pd.DataFrame({"price": range(50, 90), "tax": [v * 0.18 for v in range(50, 90)]})
    assert levels(check(tr, te, target="price"), "target-proxy") == [FAIL]


@pytest.mark.parametrize("kwargs", [{"target": "nope"}, {"horizon": "6mo"},
                                    {"date": "date", "horizon": "soon"}, {"date": "spend_x"}])
def test_bad_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        check(table("1997-06-30"), table("1997-12-31"), **kwargs)


def test_cli_exit_codes(tmp_path, capsys):
    a, b = tmp_path / "train.csv", tmp_path / "test.csv"
    table("1997-09-30").to_csv(a, index=False)
    table("1997-12-31", seed=1).to_csv(b, index=False)
    base = [str(a), str(b), "--date", "date"]
    assert main(base + ["--horizon", "6mo"]) == 1
    assert main(base) == 0
    assert main(base + ["--target", "nope"]) == 2
    assert "outcome-window" in capsys.readouterr().out
