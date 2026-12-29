from pathlib import Path

import pytest

APP = str(Path(__file__).parents[1] / "app.py")


def test_demo_button_shows_the_leak_and_the_fix():
    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file(APP, default_timeout=90).run()
    assert not app.exception
    app.button[0].click().run()  # downloads the churn data
    assert not app.exception
    assert [e.value.startswith("**FAIL · outcome-window**") for e in app.error] == [True]
    assert any("No leakage found" in m.value for m in app.markdown)
