# Epic: Judge the answer text clinicians read
Covers: CAP-02
Initiative: I-1

## Story S-judge-1: LLM judge scores answer text against reference answers
Status: built
Verify: run scripts/judge_answer_text.py on an eval artefact and see agree, contradict and partial counts per answer.

## Story S-judge-2: Measure the judge against clinicians
Status: draft
Verify: on 50 sampled answers, two clinicians' labels and the judge's labels are compared and the agreement (kappa) is recorded.
Depends on: S-judge-1
