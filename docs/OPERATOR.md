# Operator guide

Use `./scripts/start-local.sh` for the interactive console. Ask with `--mode naive|two-stage|full|all`; `all` compares all three responses through `/api/v1/pipelines/compare`. Status probes `/health`, `/api/v1/pipelines/ready`, storage, and the local MedSwin server. Benchmark execution is `./scripts/start-local.sh system-eval`; it is not an interactive review workflow.

## Qualifying a generator

A generator and decision model serve clinicians after an evaluation run of that configuration met the release gates in `docs/eval_gates.json` (story S-qualify-1).

1. Evaluate it: `.venv/bin/python scripts/eval_quality.py --backend medswin_local --pipelines two-stage ... --label <label>`. Each answer carries the release stamp, and the artefact lists the stamps it saw.
2. Record the result: `.venv/bin/python scripts/qualify_generator.py artifacts/quality-eval/<label>.json [more artefacts of the same configuration]`. Each gate is judged from the first artefact that measured it, so an accuracy run, a repeat run and a counterfactual run can qualify one configuration together. The record goes into `docs/generator_qualification.json` whatever the verdict; commit it.
3. At startup the API looks up its own generator and decision model there. A record qualifies when every gate passed or was inconclusive, each on at least 30 questions (`_qualify_min_n` in `docs/eval_gates.json`). Inconclusive means the measured value meets the limit but the 95% interval still reaches it; a measured value that misses its limit fails, however small the sample. An unknown `GENERATOR_QUALIFICATION` value stops startup, and an unreadable record file stops it only in `enforce`. `GENERATOR_QUALIFICATION=enforce` refuses to start without one and names the model; `warn` (the default) logs it; `/metrics` shows `medswin_generator_qualified` as 1 or 0 either way.

## Patient-specific yes/no questions and the decision model

A yes/no question that carries a patient chart is decided by the hosted decision model (`DECISION_MODEL`, pinned to `jev/jev-latest` since 30 December 2026) from a fact list the API reads locally from the chart: age in a ten-year band, sex, current medicines and allergies (a drug stopped within 30 days counts as current). No chart text, name, date or identifier is sent; the question is sent too, so a clinician should not type a patient's name into it. When nothing can be read, or the question repeats a word from a name, next-of-kin or GP line of the chart, nothing is sent and the verdict stays the local model's, labelled as such. The trace shows `decision.yes_no` with `basis: patient_facts`. `DECISION_PATIENT_FACTS_ENABLED=false` turns this path off (ADR 0006, amended 13 December 2026). The decision model did not decide "no interaction found" reliably in the 13 December 2026 measurement (made on `fr-decider`): medication alerts come from the deterministic rules, not from it.

## Change gate

Before merging a change to prompts, gates, retrieval or models, run the fixed fast set (story S-gate-1): the first 40 balanced BioASQ yes/no questions and 8 unanswerable ones, through the two-stage pipeline.

1. On main, once per baseline: `scripts/change_gate.sh --record`. It runs the set three times (`CHANGE_GATE_BASELINE_RUNS`), because the hosted generator varies from run to run even at temperature 0.
2. On the change: `scripts/change_gate.sh`. It prints the absolute release gates for information, then compares each question with the baseline (`scripts/compare_runs.py`). Exit 2 fails the change: it shows clinicians wrong verdicts that no baseline run showed, more of them than the wrong verdicts it removed, or it withholds fewer unanswerable questions. Movement in abstention or verdicts alone is listed for review, because a deliberate change is expected to move them.

`CHANGE_GATE_BACKEND` and `CHANGE_GATE_MODEL` choose the generator (default FreeRouter `fr-fast`, about 15 minutes a run). It needs the GPU for retrieval, so do not run it beside another evaluation.

The pre-push hook runs it for you. Enable it once per clone with `git config core.hooksPath .githooks`. A push whose commits touch prompts, agents, `app/medswin` (except the audit, export and card modules), retrieval, indexes, scoring, safety, models, `app/core/config.py`, the model server or `docs/eval_gates.json` runs the gate and is blocked when it fails (`scripts/pre_push_gate.py`); other pushes pass at once. The commit being pushed must be checked out with no uncommitted changes. When the first run fails, the hook runs it again and blocks only if that fails too, since a real regression shows in both. A tree that passed is remembered, so pushing it again does not rerun the gate. `CHANGE_GATE=off git push` (or `--no-verify`) skips it, with a warning; use that only for a push that cannot change answers, such as reverting a gated commit. The set is only 40 questions, so one wrong verdict is noise: on the first recorded baseline (13 December 2026, three runs, one run had a wrong verdict the other two lacked) a one-run comparison failed 2 of 6 pairings of unchanged runs and a two-run baseline failed 1 of 3, which is why the hook reruns once and blocks only on a repeat. Expect an occasional block from a change that changed nothing; read the listed questions before overriding. Re-record the baseline on main after a gated change lands, or later changes are compared with older code.

## When every answer is a system error

A gated answer is a system error, not an abstention, when the evidence search itself failed or the organisation has no evidence loaded. The answer says which: "The evidence search failed" (see the API log for the retriever's error) or "No evidence has been loaded for this organisation" (ingest the corpus under that `org_id`, then refresh embeddings and build the index with `.venv/bin/python -m app.cli.operator index --org-id <org>`). The trace's `error_type` is `EvidenceSearchFailed` or `NoEvidenceLoaded`, and `/metrics` counts both under the `error` reason with the `empty_corpus` or `retrieval` degraded flag.

## Checking the audit trail

Stored traces are written once and never updated. Each is hashed as the database holds it and appended to its organisation's hash chain (`trace_chain` collection).

    .venv/bin/python scripts/verify_audit_chain.py            # every organisation
    .venv/bin/python scripts/verify_audit_chain.py --org clinic-7 --json

It lists traces that were altered, deleted or stored without a chain entry, and chain entries that were edited, removed or inserted. Exit 0 means every chain is intact, 2 that one is not, 1 that the check could not run. Keep the printed head hash outside the database (for example in the change ticket): someone with database write access could rebuild the whole chain, and a recorded head shows that. Traces stored before this check existed are outside the chain and are not checked. A trace stored in the last minute whose chain entry has not been written yet is listed as pending and does not fail the check; the API writes the entry milliseconds after the trace, so one still pending on a later run is reported as unchained.

Records stored before this release by non-Practitioner sign-ins (for example `Patient/123`) are stored under the bare id. That sign-in can no longer read them, because owner ids now keep the type (`subject_identity` in `app/api/tenant.py`).

## Backing up the database

The database holds the audit trail (traces and their hash chain), token revocations and clinician feedback. Back it up with `scripts/backup_db.py`; it needs no MongoDB tools.

    .venv/bin/python scripts/backup_db.py backup                      # to backups/<db>-<time>/
    .venv/bin/python scripts/backup_db.py check backups/<db>-<time>   # prove it restores
    .venv/bin/python scripts/backup_db.py restore backups/<db>-<time> --db <name> [--replace]

A backup is one gzipped file of canonical extended JSON per collection and a manifest with each file's count and SHA-256; a changed or damaged file is refused. It can be taken while the API runs: the audit chain is read first, and a trace stored in the minute before that whose chain entry was not yet written is left out (counted in the manifest as `traces_in_flight_left_out`) and goes in the next backup. Every other trace is kept, so one with no entry, or one dated in the future, is still reported by `check`. `restore --replace` empties each collection before filling it; if it stops part-way, run it again. `check` restores into a scratch database, compares the counts, runs the audit chain check on the restored traces and drops the scratch copy. Only a backup that has passed `check` has been shown to restore. `--exclude chunks` leaves out the evidence chunks, which can be re-ingested.

Backups hold clinical text: keep them under the same controls as the database. `backups/` is ignored by git.

Daily backups: with `BACKUP_DAILY=true` the API runs `scripts/nightly_backup.sh` whenever the last backup proven to restore is more than `BACKUP_EVERY_HOURS` (24) old, checking every 15 minutes. The script backs up, runs `check`, keeps the newest 14 (`BACKUP_KEEP`), logs to `logs/backup.log` and writes `backups/last_success.json`; `/metrics` reports its time as `medswin_backup_last_success_timestamp_seconds`, so alert when it is more than about a day old. A failed backup is retried after an hour; one that was made but did not restore is kept for inspection and not retried for a day. The API runs it because macOS blocks launchd jobs from `~/Downloads`, `~/Desktop` and `~/Documents` unless `/bin/bash` has Full Disk Access. For a project kept elsewhere, `scripts/install_nightly_backup.sh` schedules the same script with launchd at 02:30 instead. Copies stay on this Mac: copying them off it, and for how long, is the operator's decision.
