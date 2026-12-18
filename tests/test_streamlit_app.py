"""UC-10 Streamlit UI access control: when DQ_UI_PASSWORD is set, nothing renders until the right password is typed.

Uses Streamlit's headless AppTest. The full UI walkthrough with the real models is in test_end_to_end.py.
"""
import os

import pytest
from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


@pytest.fixture
def locked(monkeypatch):
    monkeypatch.setenv("DQ_UI_PASSWORD", "letmein")
    return AppTest.from_file(APP, default_timeout=120)


def test_password_gate_hides_the_app(locked):
    at = locked.run()
    assert not at.exception
    assert [t.label for t in at.text_input] == ["Password"]
    assert len(at.sidebar.button) == 0          # the data sidebar is not rendered


def test_wrong_password_is_rejected(locked):
    at = locked.run()
    at.text_input[0].input("wrong").run()
    assert any("Wrong password" in e.value for e in at.error)
    assert len(at.sidebar.button) == 0
