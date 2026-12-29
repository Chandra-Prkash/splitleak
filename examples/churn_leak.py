"""A real leak: the first version of my churn model (customer-churn-rfm-sql).

Training snapshot 30 Sep 1997, test snapshot 31 Dec 1997, target "no purchase in the next 6 months".
Both target periods cover January to March 1998.

    python examples/churn_leak.py
"""
import pandas as pd

from splitleak import check

URL = ("https://raw.githubusercontent.com/Chandra-Prkash/customer-churn-rfm-sql/"
       "main/data/raw/CDNOW_master.txt")


def snapshot(orders: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """One row per customer known at the cutoff, with what they did in the next 6 months."""
    day = pd.Timestamp(cutoff)
    past = orders[orders.date <= day]
    future = orders[(orders.date > day) & (orders.date <= day + pd.DateOffset(months=6))]
    t = past.groupby("customer_id").agg(last=("date", "max"), frequency=("date", "size"),
                                        monetary=("amount", "sum"))
    t["recency_days"] = (day - t.pop("last")).dt.days
    t["churned"] = (~t.index.isin(future.customer_id)).astype(int)
    return t.reset_index().assign(snapshot_date=cutoff)


def load_orders() -> pd.DataFrame:
    """The CDNOW orders, cleaned the way the churn project cleans them."""
    orders = pd.read_csv(URL, sep=r"\s+", header=None, skiprows=1, dtype={"date": str},
                         names=["customer_id", "date", "items", "amount"])
    orders["date"] = pd.to_datetime(orders["date"], format="%Y%m%d")
    # drop free lines, one order per customer per day
    return orders[orders.amount > 0].groupby(["customer_id", "date"], as_index=False).amount.sum()


def main() -> None:
    orders = load_orders()
    test = snapshot(orders, "1997-12-31")
    for label, cutoff in (("FIRST VERSION", "1997-09-30"), ("FIXED", "1997-06-30")):
        print(f"\n{label}: training snapshot {cutoff}")
        for f in check(snapshot(orders, cutoff), test, target="churned", date="snapshot_date",
                       horizon="6mo", entity="customer_id"):
            print(f"  {f.level:<4}  {f.check}: {f.message}")


if __name__ == "__main__":
    main()
