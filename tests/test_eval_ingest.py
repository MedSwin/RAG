"""The quality eval must index the scientific passage, including text after the first 1,200 characters."""

from scripts.eval_quality import passages_for_eval


def test_eval_ingest_keeps_a_conclusion_that_starts_after_1200_characters():
    body = ("BACKGROUND: " + ("word " * 260)) + "CONCLUSIONS: Istiratumab failed to improve efficacy."
    assert len(body) > 1200
    chunks = passages_for_eval({"doc_id": "31912800", "source_type": "LIT", "text": body, "metadata": {}})
    joined = " ".join(chunk["text"] for chunk in chunks)
    assert "Istiratumab failed to improve efficacy." in joined
    assert all(chunk["doc_id"] == "31912800" for chunk in chunks)
    assert len(chunks) >= 2
