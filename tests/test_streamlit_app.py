"""Smoke test for the Streamlit client.

``streamlit.testing.v1.AppTest`` executes the real script in a headless harness,
so an import error, a broken f-string or a bad API call surfaces here instead
of in front of a reviewer with a browser.

The happy path needs a live API, so what is asserted here is the contract that
must hold *without* one: the client degrades to a readable message and does not
raise. The happy path is covered by the API tests plus ``make api``/``make ui``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

# AppTest resolves relative paths against THIS file, so pass an absolute one.
SCRIPT = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def test_client_degrades_gracefully_when_api_is_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Port 1 is reserved and never listening: a deterministic connection refusal.
    monkeypatch.setenv("XRAY_API_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("XRAY_API_TIMEOUT", "2")

    app = AppTest.from_file(SCRIPT, default_timeout=30).run()

    assert not app.exception
    assert app.error, "the client must explain that the API is unreachable"
    assert "Cannot reach the inference API" in app.error[0].value
    assert "uvicorn api.main:app" in app.error[0].value
