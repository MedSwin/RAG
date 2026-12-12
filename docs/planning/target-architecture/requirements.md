# Requirements

### CAP-01: Settle a yes/no question's verdict with a measured decider
The system shall take a general yes/no question's verdict from a decision step whose accuracy on the balanced 200 is measured, withhold the verdict when that step is unsure, and have the local model write an answer that follows it.
Limit: questions that carry the patient chart stay with the local model; a failed decision leaves the verdict to the local model with a degraded flag (ADR 0006).

### CAP-02: Measure the text a clinician reads
The system shall score each evaluated answer's text, not only its benchmark verdict field, against a reference answer, with a judge whose agreement with clinicians is measured on a sample.

### CAP-03: Evaluate on adjudicated clinical questions
The system shall be evaluated on a set of clinical questions whose answers and relevant passages were adjudicated by clinicians, in addition to BioASQ.

### CAP-04: Qualify any generator before use
The system shall run a candidate local model through the same release gates as the current one, and shall refuse to serve a model whose stamp has no passing gate record.

### CAP-05: Keep a complete record per answer
The system shall store, for every answer or abstention, the inputs used, the passages shown, each check run with its outcome (gate, premise check, grounding, claim verifier, drug rules), the sentences withheld and the release stamp, in a form a reviewer can export.

### CAP-06: Show the clinician the basis of each answer
The system shall show, beside each answer, which passage supports each statement, which sentences were withheld and why, the abstention reason when it withholds, and any degraded or unverified check.
Limit: a system failure is shown as a failure, never as an evidence verdict, and an answer is never shown under a question it was not computed for.

### CAP-07: Score every hazard
The system shall have a hazard log in which each hazard has severity, likelihood, controls, residual risk and a test, reviewed by a clinical safety officer.

### CAP-08: Gate every change quickly
The system shall run a fast evaluation on a fixed question set on every change to code, prompts, gate settings, models or index, and block the change when a gate fails.

### CAP-09: Detect drift between releases
The system shall run a canary question set on a schedule against the live deployment and raise an alert when answer, abstention or evidence-strength measures move beyond a set band.

### CAP-10: Protect each organisation's data at the API
The system shall authorise every request against the caller's organisation and role, bound request size and model time, and return errors in one documented format.
Limit: with authentication off, only the local machine may call the API.

### CAP-11: Name the index an answer searched
The system shall stamp each answer with a fingerprint of the search index it used, and re-embed indexes when text preparation changes.

### CAP-12: Keep generation on this machine
The system shall refuse to start, and refuse to build a model client, with a hosted generator or cloud retrieval unless evaluation mode allows it.
Limit: the hosted yes/no decision of CAP-01 is the one approved exception (ADR 0006).

### CAP-13: Bound each request
The system shall end every clinician request within a set time budget, in an answer or a typed degraded abstention, and stop model work when the caller disconnects.
