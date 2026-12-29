"""Web demo for splitleak. Run locally with: streamlit run app.py"""
import pandas as pd
import streamlit as st

from examples.churn_leak import load_orders, snapshot
from splitleak import FAIL, WARN, check

REPO = "https://github.com/Chandra-Prkash/splitleak"
NONE = "(none)"

st.set_page_config(page_title="splitleak: find data leakage", page_icon="🔍")
st.title("splitleak")
st.write("**Is your model learning from the future?** Training and test dates can look separate while "
         "the outcomes behind the training labels run into the test period.")
st.markdown(f"[Code and documentation]({REPO})")


def show(findings):
    fails = sum(f.level == FAIL for f in findings)
    if fails:
        st.markdown(f"**{fails} failing check(s).** The test score can't be trusted yet.")
    else:
        st.markdown("**No leakage found by the checks that ran.**")
    for f in findings:
        box = st.error if f.level == FAIL else st.warning if f.level == WARN else st.info
        box(f"**{f.level} · {f.check}**: {f.message}")


@st.cache_data(show_spinner="Downloading the churn data and running the checks...")
def churn_demo():
    orders = load_orders()
    test = snapshot(orders, "1997-12-31")
    return [check(snapshot(orders, cutoff), test, target="churned", date="snapshot_date",
                  horizon="6mo", entity="customer_id")
            for cutoff in ("1997-09-30", "1997-06-30")]


example, own = st.tabs(["Try a real example", "Check your own files"])

with example:
    st.write("My churn model predicts who will not buy again in the next 6 months. It was tested on a "
             "31 December 1997 snapshot. The first version trained on 30 September 1997.")
    if st.button("Run on the churn example", type="primary"):
        try:
            first, fixed = churn_demo()
        except OSError as e:
            st.error(f"Could not download the data: {e}")
        else:
            st.subheader("First version: trained on 30 Sep 1997")
            show(first)
            st.subheader("Fixed: trained on 30 Jun 1997")
            show(fixed)

with own:
    st.caption("Files are processed on the server that runs this page. Don't upload private or "
               "personal data; run splitleak on your own computer for that.")
    train_file = st.file_uploader("Training CSV", type="csv")
    test_file = st.file_uploader("Test CSV", type="csv")
    if train_file and test_file:
        try:
            train, test = pd.read_csv(train_file), pd.read_csv(test_file)
        except ValueError as e:
            st.error(f"Could not read a file: {e}")
            st.stop()
        columns = [NONE] + [c for c in train.columns if c in test.columns]
        target = st.selectbox("Column the model predicts", columns)
        date = st.selectbox("Date each prediction is made", columns)
        horizon = st.text_input("How far ahead the target looks (30d, 4w, 6mo, 1y)",
                                disabled=date == NONE)
        entity = st.selectbox("ID column, such as customer_id", columns)
        if st.button("Check for leakage", type="primary"):
            pick = lambda value: None if value == NONE else value
            try:
                findings = check(train, test, target=pick(target), date=pick(date),
                                 horizon=horizon.strip() if date != NONE and horizon.strip() else None,
                                 entity=pick(entity))
            except (ValueError, TypeError) as e:
                st.error(str(e))
            else:
                show(findings)
