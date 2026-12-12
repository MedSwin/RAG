# Epic: Bounded clinician requests
Covers: CAP-13
Initiative: I-3

## Story S-budget-1: End a request at its time budget
Status: built
Verify: with a generator stub that sleeps past the budget, the response is a typed degraded abstention within the budget plus a few seconds.

## Story S-budget-2: Stop model work when the caller disconnects
Status: draft
Verify: disconnect mid-request; the server log shows the orchestration cancelled and the 7B queue does not grow.
Depends on: S-budget-1
