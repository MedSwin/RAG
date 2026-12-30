"""UI audit fixes for the fallback page web/public/index.html (UI-01, UI-02, UI-03, UI-04, UI-07, UI-22, UI-23)."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "web/public/index.html"


def _page():
    return PAGE.read_text(encoding="utf-8")


def _function(text, header):
    """The source of a top-level JS function: from its header to the next line that closes it at four spaces."""
    start = text.index(header)
    end = text.index("\n    }", start)
    return text[start:end]


def test_unauthorised_answer_keeps_the_question_it_says_is_kept():
    """UI-01: a 401 used to clear the question box and then say 'your question is kept'."""
    text = _page()
    expired = _function(text, "function expired(")
    # signOut() clears the question box, so the 401 path must put the question back after it.
    assert "const question = t.question" in expired
    assert "signOut();" in expired and expired.index("signOut();") < expired.index("value = question")
    assert "document.getElementById('query').value = question" in expired
    # The message is set directly: the turn is already closed by then, so a thrown error would be dropped.
    assert "err.textContent = `${message} Sign in, then ask again; your question is kept.`" in expired


def test_the_question_field_stays_focused_while_an_answer_runs():
    """UI-02: disabling the focused textarea moved focus to the page body."""
    text = _page()
    set_busy = _function(text, "function setBusy(")
    assert "query" in set_busy and "readOnly" in set_busy
    assert "el.disabled = busy" in set_busy and "SELECT" in set_busy
    assert "el.readOnly = busy" in set_busy and "'org', 'user'" in set_busy


def test_cancel_message_claims_only_what_the_page_knows():
    """UI-02: the page cannot confirm the server stopped the request; it only knows it was asked to."""
    text = _page()
    assert "Cancelled. The server was asked to stop." in text
    assert "the server stopped the request" not in text


def test_the_medication_alerts_are_drawn_above_the_withheld_reason():
    """UI-04: React draws the alerts first; a long gap list pushed the fallback's alerts below the fold."""
    text = _page()
    renderer = text[text.index("function renderOne(") :]
    alerts = renderer.index("Medication alerts")
    assert alerts < renderer.index("Why the answer was withheld")
    assert alerts < renderer.index("Gaps in the evidence")
    assert alerts < renderer.index("Facet coverage")


def test_each_question_is_answered_on_its_own_and_escape_cancels_a_run():
    """UI-03 (cheap part): say that follow-ups are not linked, and let Escape cancel a running question."""
    text = _page()
    # Follow-ups now continue the session, so the notice that said they did not is gone.
    assert "Each question is answered on its own" not in text
    assert "Follow-up questions continue this conversation" in text
    assert "e.key === 'Escape'" in text
    escape = text[text.index("e.key === 'Escape'") - 200 : text.index("e.key === 'Escape'") + 300]
    assert "inFlight" in escape and "cancelBtn" in escape


def test_status_is_in_a_small_polite_live_region_and_the_answer_is_not():
    """UI-23: the whole answer and trace were one live announcement."""
    text = _page()
    out_tag = re.search(r'<div id="out"[^>]*>', text).group(0)
    assert "aria-live" not in out_tag and "role=" not in out_tag
    status_tag = re.search(r'<p id="status"[^>]*>', text).group(0)
    assert 'role="status"' in status_tag and 'aria-live="polite"' in status_tag and "sr-only" in status_tag
    assert ".sr-only" in text
    settle = text[text.index("async function settle(") :]
    assert "liveStatus.textContent" in settle


def test_compare_marks_a_missing_arm_like_the_react_page():
    """UI-22: React says 'No result came back for this pipeline.'; the fallback showed an empty pending chip."""
    text = _page()
    assert "No result came back for this pipeline." in text
    react = (ROOT / "web/src/components/TurnView.tsx").read_text(encoding="utf-8")
    assert "No result came back for this pipeline." in react


def test_degraded_flags_change_the_headline_and_say_what_did_not_run():
    """UI-07: only the error flag changed the page; the other flags were a sentence lower down."""
    text = _page()
    assert "answer with checks missing" in text
    basis = (ROOT / "app/medswin/basis.py").read_text(encoding="utf-8")
    block = basis[basis.index("_DEGRADED_TEXT = {") :]
    block = block[: block.index("\n}")]
    pairs = re.findall(r'"([a-z_]+)": "([^"]+)"', block)
    keys = {k for k, _ in pairs if k != "error"}
    js = text[text.index("const DEGRADED_TEXT") :]
    js = js[: js.index("};")]
    js_keys = set(re.findall(r"([a-z_]+):\s*['\"]", js))
    assert js_keys == keys
    for key, sentence in pairs:
        if key != "error":
            assert sentence in js, sentence


def test_the_conversation_engine_runs_against_a_fake_server():
    """UI-03 parity: streaming, sessions, run resume, cancel and the stored-state rules, run in a VM with a fake fetch."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    result = subprocess.run([node, str(ROOT / "tests/fallback_page_harness.mjs")], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "all fallback page checks passed" in result.stdout


def test_the_page_uses_the_same_stream_stages_and_routes_as_the_react_app():
    text = _page()
    react = (ROOT / "web/src/api.ts").read_text(encoding="utf-8") + (ROOT / "web/src/components/TurnView.tsx").read_text(encoding="utf-8")
    for route in ("/chat/stream", "/chat/runs/", "/cancel", "X-Medswin-Run"):
        assert route in text and route in react, route
    for stage in ("understanding", "searching", "checking_evidence", "writing", "checking_answer"):
        assert f"'{stage}'" in text and f'"{stage}"' in react, stage
    assert "New conversation" in text and "answer with checks missing" in text
