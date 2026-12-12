# Epic: Show the basis of each answer
Covers: CAP-06
Initiative: I-2

## Story S-basis-1: Show what was asked, failures and ungated answers correctly
Status: built
Verify: in the web UI, submit a slow question and see the inputs locked and the result restating it; a model-down response shows "system error" with the trace ID; Naive RAG shows "ungated".

## Story S-basis-2: Show withheld sentences, abstention reasons and degraded checks
Status: built
Verify: an answer with two removed sentences shows "2 sentences were withheld" with their reasons; an abstention shows its reason; an unverified answer lists the limitation.

## Story S-basis-3: Link each statement to its passage
Status: draft
Verify: each answer statement highlights the passage it cites, and a cited passage is marked apart from retrieved-but-unused ones.
