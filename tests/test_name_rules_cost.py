"""The name rules must stay quick on long text and keep the drug or result on the line after a title."""

import time

import pytest

from app.safety.deidentify import deidentify_patient_text, speak_of_the_patient


@pytest.mark.parametrize("function", [deidentify_patient_text, speak_of_the_patient])
@pytest.mark.parametrize("text", [
    "Mr\n" * 8000,
    "Mrs Ab, " * 3000,
    "Seen by Dr Lee. Mr Wexford takes warfarin 5 mg daily.\n" * 800,
], ids=["title-per-line", "title-list", "long-chart"])
def test_long_text_is_read_quickly(function, text):
    started = time.perf_counter()
    function(text)
    assert time.perf_counter() - started < 2.0


@pytest.mark.parametrize("text, kept", [
    ("Is Mr\nLithium level 0.8 safe?", "Lithium"),
    ("Dr\nHbA1c 7.4% on metformin", "HbA1c"),
    ("Refer to Dr\nAmoxicillin 500 mg", "Amoxicillin"),
])
def test_a_drug_or_result_after_a_line_ending_title_is_kept(text, kept):
    assert kept in deidentify_patient_text(text)
    assert kept in speak_of_the_patient(text)


def test_a_name_on_the_next_line_is_still_removed():
    assert "Wexford" not in deidentify_patient_text("Seen today with Mr\nWexford for review.")
