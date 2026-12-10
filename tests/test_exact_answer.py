from app.services.prompts.benchmark import normalise_exact_answer as n

Q = "Does Jarid2 play a role in early embryo development?"


def test_yes_and_no_pass_through_and_leading_yes_no_wins():
    assert n("Yes", Q) == "yes" and n("no.", Q) == "no"
    assert n("Yes, it does.", Q) == "yes" and n(["No"], Q) == "no"


def test_a_restating_affirmative_is_yes_and_a_negated_one_is_no():
    assert n("Jarid2 plays a role in early embryo development.", Q) == "yes"
    assert n("Jarid2 does not play a role in early embryo development.", Q) == "no"
    assert n("Ineffective", "Is NicVAX vaccine effective for smoking cessation?") == "no"


def test_a_listed_bare_affirmative_is_yes():
    assert n("Effective", "Is apremilast effective for psoriasis?") == "yes"
    assert n("Valid", "Is the claim valid?") == "yes"


def test_uncertain_or_unrelated_replies_are_left_alone():
    assert n("Unclear", Q) == "Unclear"
    assert n("Insufficient evidence to say", Q) == "Insufficient evidence to say"
    assert n("Possibly", Q) == "Possibly"


def test_non_yes_no_questions_are_untouched():
    assert n("Effective", "Which drug treats psoriasis?") == "Effective"
    assert n(["a", "b"], "List the genes") == ["a", "b"]
