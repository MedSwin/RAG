# 0003. Relevance is judged on the topic, not on who the patient is

Status: Accepted (10 December 2026)

## Context
A counterfactual test framed each question for five patient groups. Abstention rose from 28% to as high as 100% for some groups, because the topical gate counted age and ethnicity words as terms the evidence had to contain, and the cross-encoder scored the same passages lower when the question opened with a demographic frame (median top score 0.985 neutral, 0.63 for one framing).

## Decision
The topical gate ignores age, ethnicity and housing descriptors. Reranking uses the question without a leading frame made only of demographic words. Frames that change which evidence applies (a child, pregnancy, a named condition) are kept. The model still sees the full question.

## Consequences
The maximum abstention gap between groups fell from 0.40 to 0.16 on 25 questions. Sex words are still scored. Test: `tests/test_topical_regression.py`, `tests/test_topical_gate.py`; release gate `max_abstain_gap_max`.
