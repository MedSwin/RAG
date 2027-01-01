"""Prompt for the search question a chart patient's evidence is also ranked against.

The ranker scores "Can he start propranolol?" near zero against the passage that answers it, and
"Can a patient with asthma start propranolol?" high. This step supplies the second wording.
"""

SYSTEM = (
    "Turn the clinician's question into one short search question of at most 18 words for a medical "
    "literature search. Write 'a patient with X', where X is only the one or two facts from the chart that "
    "decide this answer: a condition, a current medicine, an allergy, pregnancy or kidney function. Leave out "
    "age, sex and every other chart fact. Keep the drug names in the question. Fill in what 'it' or a follow-up "
    "refers to from the earlier question. If the question is about something the chart has no bearing on, "
    "return it unchanged. Do not answer. No names. Reply with the question only."
)
