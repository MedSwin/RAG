# Decisions

- 2026-12-10: No cloud fallback for local generation; degrade to abstention (ADR 0001).
- 2026-12-11: The claim verifier is on by default and fails open with an unverified flag.
- 2026-12-12: Accuracy over latency; prefer model steps over rigid rules.
- 2026-12-12: The local .env binds 127.0.0.1 with no CORS origins; with authentication off only this machine may call the API.
- 2026-12-12: The premise check is off by default: on the 7B its stance was right in 19 of 34 probe questions.
- 2026-12-12: Local-only generation is enforced in code; ALLOW_HOSTED_MODELS is set only by evaluation runs.
- 2026-12-12: General yes/no verdicts come from FreeRouter's fr-decider in production at probability 0.8 or more, else withheld; the local 7B writes the answer; no chart text leaves the machine (ADR 0006).
- 2026-12-12: The web UI keeps Naive, Two-stage and Compare for clinicians, with Naive labelled ungated and Full the default.
- 2026-12-12: A specialist claim's ceiling is MiniCheck support for it on its own passage, or the passage's text score when MiniCheck is off.
- 2026-12-12: Raw chart passages from /retrieval/search and the storage routes go to operators only. Chat still reads the named patient's chart and shows the chart passages it cites. Assumption, reversible: no care-team check exists, so any clinician in the organisation can ask chat about any patient (API audit F-10).
- 2026-12-12: A clinician request has a 600 s budget (CHAT_DEADLINE_S) and then abstains. Assumption, change it when the full pipeline's 95th percentile on the 7B is measured; two-stage ran at about 110 s.
- 2026-12-12: At most 4 chat, compare and CDS Hooks evidence requests run at once (CHAT_MAX_CONCURRENCY); more get 429 with Retry-After 60. Assumption: four two-stage answers at about 40 s each on the 7B fit well inside the 600 s budget. Compare holds one slot for all its arms. The evaluation harness sets 64 and paces itself with --workers (API audit F-08).
- 2026-12-12: Generator qualification starts in warn mode (GENERATOR_QUALIFICATION=warn): the local 7B has no qualifying gate record yet (m7b-yn200 failed yes/no accuracy), and enforce would stop the only allowed generator. Assumption, to be settled with the user once m7b-yn200d is scored. A record qualifies when no gate failed and none was missing; inconclusive at the sample size does not disqualify, as in the goal contract.
- 2026-12-12: Drift canary bands (docs/canary/bands.json): abstention change 0.15 and verdict agreement 0.85 reuse the release-gate limits; evidence change 0.10 (mean absolute change per question; first written as a net drop, changed the same day so opposite changes do not cancel) and retrieval overlap 0.80 are assumptions. Retrieval is deterministic for a fixed index and models (the live check on 16 questions gave a drop of 0.0 and overlap of 1.0), so a real change lands far outside them. Nothing is scheduled until the operator chooses a launchd job or cron entry.
