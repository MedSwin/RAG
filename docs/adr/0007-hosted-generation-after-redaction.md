# 0007. Hosted generation through FreeRouter, after redaction

Status: Accepted (28 December 2026, decided by the product owner). Supersedes ADR 0001 for generation once implemented. ADR 0001 still describes the code until the checks below pass.

## Context
ADR 0001 kept every generated answer on the local 7B and allowed hosted generation only in evaluation runs. The local 7B is slow and its judgement is weak (`docs/EVALUATION.md`), and it cannot give clinicians a streamed, conversational answer of good quality.

FreeRouter forwards prompts to outside model providers. In the 13 December 2026 probe, the production redactor left names, addresses, next of kin, GP, hospital and admission dates in all 362 synthetic chart payloads.

## Decision
- FreeRouter may generate answers to general and patient-specific questions. Patient text is redacted first.
- The gateway is the address already set in `FREE_ROUTER_API_URL`. It is a hosted address, not a local one.
- The options offered were general questions only, testing only, or everything after redaction. The product owner chose everything after redaction, having been told that the redactor missed names and addresses.

## Order of work
1. The redactor covers the identifier classes above, proven by tests on synthetic charts.
2. Every hosted call that carries patient text goes through it, proven by a test that inspects the outgoing payload.
3. Only then is hosted generation enabled outside evaluation runs. Until then live probes use public or synthetic data.

### Progress, 28 December 2026
- Step 1 is written: `app/safety/deidentify.py`, `tests/test_phi_deidentification.py`.
- Step 2 is written: `app/safety/patient_text.py`, `tests/test_patient_text_wiring.py`. Names are read from the whole chart before the first model call. If the chart cannot be read, nothing is sent and no answer is given.
- Hosted embedding and rerank also pass the query and rerank passages through the same de-identification when a request is bound for a hosted model (`tests/test_embed_deidentify.py`).
- On 28 December 2026 the backend suite passed in the project environment (962 passed). Step 3 has not started: hosted generation stays off outside evaluation until a live probe with redaction on has been run.
- On 29 December 2026 patient-text redaction also removes a capitalised given name from a fixed list when the chart never labelled it, such as "Margaret needs a dose". Names outside that list, misspellings and initials can still remain.
- On 30 December 2026 a review found that follow-up questions sent earlier turns to hosted models unredacted. Earlier turns are now redacted like the current question, and a surname after a listed given name goes too where the sentence shows it is one (a particle, a following address, or a person asked about as the subject). Unlabelled full names whose given name is not on the list still remain, so this does not yet meet a requirement that no identifier leaves the machine.
- On 30 December 2026 the user accepted that names which are not labelled, titled or listed can still reach the hosted model. No warning is shown. "Fully redacted" is not claimed.

### Decision, 31 December 2026 (decided by the product owner)
- Answer wording may be written by the hosted `fr-fast` route, which can resolve to a Gemini model, from redacted text. The yes/no decision model stays pinned to `jev/jev-latest` (ADR 0006). This applies only once step 3 is done.
- Step 3 is not done. Hosted generation stays off outside evaluation runs (`ALLOW_HOSTED_MODELS` defaults to false in `app/core/config.py`) until a live probe with redaction on has been run.

### Step 3 done, 31 December 2026 (approved by the product owner in advance, on the probes passing)
- Live probes ran on commit `1630691` with the real router, a synthetic chart and a proxy that recorded every request body to it. 40 hosted chat and decision requests across seven streamed questions carried no trace of the synthetic patient's name, record number, date of birth (in the form the chart used) or street. A stopped question sent none.
- Hosted generation may now be enabled outside evaluation. `ALLOW_HOSTED_MODELS` still defaults to false, so a deployment has to turn it on.
- Limits: the probes covered chat and decision calls, not hosted embedding or rerank, which were local in that run. Names that are not labelled, titled or listed can still reach the hosted model, as accepted on 30 December 2026.

### Gaps found after step 3, 31 December 2026
- The probes used one synthetic person with a plain name, so they did not show that other name forms passed. Testing afterwards found that commit `1630691` sends these unredacted: surnames with a particle ("de la Cruz", "van der Berg", "al-Rashid", "bin Ahmad"), a name on the line after its title, "KAUR, Harpreet" headers with no label, "Aunty" before a name, Vietnamese and accented names with no cue, and dotted dates of birth. They are fixed in the commits after it.
- Do not send real patient text to a hosted model from `1630691` or earlier.
- Still passed to the model: names with no label, title or cue and no listed given name; a mixed-case "Family, Given" followed only by a verb or "post-op"; a preferred name in brackets; a suburb without a postcode; an intersection without a street number.

## Consequences
- With hosted generation the model does not see stop dates. A medicine that only its date kept relevant is named to the model without the date. The fixed medication rules still read the original chart and question.
- Redacted patient text leaves the machine, which raises Australian Privacy Principle 8 (cross-border disclosure). Pattern-based redaction reduces the risk of identification; it does not remove it.
- Answers depend on the gateway and on the model it routes to. The trace must record the model that answered.
- `ALLOW_HOSTED_MODELS`, `enforce_local_models` and `tests/test_local_failure_stays_local.py` encode ADR 0001 and must change with this decision, not be bypassed.
