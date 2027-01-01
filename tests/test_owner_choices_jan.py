"""Choices the owner made on 1 January 2027."""

import pytest

from app.medswin.topical import question_in_scope
from app.safety.deidentify import speak_of_the_patient
from app.safety.drug_rules import find_drugs


@pytest.mark.parametrize(
    "question",
    ["What is the capital of France?", "What is the capital of New Zealand?", "Who won the 2022 World Cup?"],
)
def test_a_geography_or_sport_question_is_out_of_scope(question):
    assert not question_in_scope(question)


@pytest.mark.parametrize(
    "question",
    [
        "What is RANKL?",
        "What is mervantine?",
        "What is Marburg virus disease?",
        "What causes West Nile fever?",
        "What is the incidence of tuberculosis in India?",
        "What is the capital treatment for malaria in Kenya?",
    ],
)
def test_a_medical_question_that_names_a_place_stays_in_scope(question):
    assert question_in_scope(question)


def test_a_later_name_in_an_allergy_list_is_also_a_current_medicine():
    assert find_drugs("Allergies: aspirin, Zocor.") == ["simvastatin"]
    assert find_drugs("Allergic to penicillin, amoxicillin.") == ["amoxicillin"]
    # The first name, and an "and"/"or" list, are the allergy only.
    assert find_drugs("Allergies: aspirin.") == []
    assert find_drugs("Allergic to aspirin or ibuprofen.") == []
    # What the text says after the comma still applies.
    assert find_drugs("Allergy to penicillin, avoid amoxicillin.") == []
    assert find_drugs("Allergic to aspirin, stopped warfarin.") == []


def test_two_people_in_one_question_stay_two_people():
    both = speak_of_the_patient("Can Mr [REDACTED_NAME] and Mrs [REDACTED_NAME] both take apixaban?")
    assert both == "Can the patient and another patient both take apixaban?"
    again = speak_of_the_patient("Mr [REDACTED_NAME] is on warfarin. Can Mr [REDACTED_NAME] take aspirin?")
    assert again == "The patient is on warfarin. Can the patient take aspirin?"
