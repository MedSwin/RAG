import { FormEvent, useRef, useState } from "react";
import {
  getTrace,
  portalUrls,
  runChat,
  savedToken,
  saveToken,
  sendFeedback,
  SignInRequired,
  tokenIdentity,
  type Identity,
  type Pipeline,
} from "./api";

type FacetRow = {
  facet: string;
  status: string;
  threshold?: number;
  lower_confidence_bound?: number;
  coverage_probability?: number;
  required?: boolean;
};

type Passage = {
  chunk_id: string;
  doc_id: string;
  source_type: string;
  text: string;
  calibrated_score?: number;
  fusion_score?: number;
  dense_score?: number;
};

type SentenceSupport = { sentence: string; chunk_id: string; support: number };

type Contradiction = {
  facet: string;
  chunk_id_a: string;
  chunk_id_b: string;
  severity: string;
  reason: string;
  resolved?: boolean;
};


// The medication rules lead the answer text with these lines; they are drawn as an alert, not body text.
const ALERT_LINE = /^(Medication rule alert:|MEDICATION CHECK INCOMPLETE:)/;

function splitAlerts(text: string): { alerts: string[]; body: string } {
  const lines = (text || "").split("\n");
  const alerts: string[] = [];
  while (lines.length && ALERT_LINE.test(lines[0].trim())) {
    alerts.push(lines.shift()!.trim());
  }
  return { alerts, body: alerts.length ? lines.join("\n").trim() : text };
}

function facetName(name: string): string {
  return name.replace(/_/g, " ");
}

function evidenceLabel(id: string): string {
  if (id === "patient-chart") return "Patient chart";
  return id;
}

// userId and orgId are who asked, so feedback on the answer is sent as the same person.
type Asked = { query: string; patientId: string; pipeline: Pipeline; userId?: string; orgId?: string };

// UI audit F10. Codes match OVERRIDE_REASONS in app/api/v1/endpoints/feedback.py.
const OVERRIDE_REASONS: [string, string][] = [
  ["not-relevant", "Not relevant to this patient"],
  ["evidence-misread", "The evidence was misread or is wrong"],
  ["outdated", "Out of date or superseded guidance"],
  ["already-addressed", "Already addressed"],
  ["patient-preference", "Patient preference or circumstances"],
  ["other", "Other"],
];

function FeedbackBar({ traceId, identity }: { traceId: string; identity: { userId: string; orgId: string } }) {
  const [mode, setMode] = useState<"idle" | "override" | "sending" | "done">("idle");
  const [reason, setReason] = useState("");
  const [comment, setComment] = useState("");
  const [error, setError] = useState<string | null>(null);
  // One timestamp per decision, so a retry is stored once.
  const stamp = useRef<Record<string, string>>({});

  async function submit(outcome: "accepted" | "overridden") {
    stamp.current[outcome] ||= new Date().toISOString();
    setMode("sending");
    setError(null);
    try {
      await sendFeedback(traceId, {
        user_id: identity.userId,
        org_id: identity.orgId,
        outcome,
        reason_code: outcome === "overridden" ? reason : undefined,
        comment: outcome === "overridden" && comment.trim() ? comment.trim() : undefined,
        outcome_timestamp: stamp.current[outcome],
      });
      setMode("done");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setMode(outcome === "overridden" ? "override" : "idle");
    }
  }

  if (mode === "done") {
    return (
      <p className="feedback meta" role="status">
        Your feedback is recorded against this answer.
      </p>
    );
  }
  return (
    <div className="feedback">
      <span className="meta">Is this answer right for your patient?</span>
      {mode !== "override" ? (
        <div className="feedback-actions">
          <button type="button" className="secondary" disabled={mode === "sending"} onClick={() => void submit("accepted")}>
            Agree
          </button>
          <button type="button" className="secondary" disabled={mode === "sending"} onClick={() => setMode("override")}>
            Disagree
          </button>
        </div>
      ) : (
        <form
          className="feedback-form"
          onSubmit={(e) => {
            e.preventDefault();
            void submit("overridden");
          }}
        >
          <label htmlFor={`reason-${traceId}`}>Reason</label>
          <select id={`reason-${traceId}`} value={reason} required onChange={(e) => setReason(e.target.value)}>
            <option value="">Choose a reason</option>
            {OVERRIDE_REASONS.map(([code, text]) => (
              <option key={code} value={code}>
                {text}
              </option>
            ))}
          </select>
          <label htmlFor={`comment-${traceId}`}>Comment (optional; do not include patient details)</label>
          <textarea id={`comment-${traceId}`} maxLength={500} value={comment} onChange={(e) => setComment(e.target.value)} />
          <div className="feedback-actions">
            <button type="submit" disabled={!reason}>
              Record disagreement
            </button>
            <button type="button" className="secondary" onClick={() => setMode("idle")}>
              Back
            </button>
          </div>
        </form>
      )}
      {error ? (
        <p className="error" role="alert">
          {error}
        </p>
      ) : null}
    </div>
  );
}

function PassageCard({ passage: p, citation, full = false }: { passage: Passage; citation?: any; full?: boolean }) {
  const score = p.calibrated_score;
  const text = full || p.text.length <= 320 ? p.text : `${p.text.slice(0, 320)}…`;
  return (
    <article className="card" id={`passage-${p.chunk_id}`}>
      <strong>
        {p.source_type} · {p.chunk_id}
      </strong>
      <span className="meta">
        Document {p.doc_id}
        {citation?.section ? ` · ${citation.section}` : ""}
        {citation?.guideline_version ? ` · v${citation.guideline_version}` : ""} · Relevance{" "}
        {score == null ? "not scored" : score.toFixed(2)}
      </span>
      <p style={{ margin: "8px 0 0", lineHeight: 1.45 }}>{text}</p>
    </article>
  );
}

const PIPELINE_NAMES: Record<string, string> = {
  full: "Full MedSwin",
  "two-stage": "Two-stage",
  naive: "Naive RAG",
  all: "Compare all",
};

// Plain words for the checks that remove answer sentences (app/safety/grounding.py).
// Whether an independent check read the evidence for the yes/no verdict (ADR 0006, story S-verdict-4).
function verdictCheck(check: any): { text: string; warn: boolean } | null {
  if (!check || !check.status) return null;
  if (check.status === "decided") {
    const p = typeof check.probability === "number" ? ` (probability ${check.probability.toFixed(2)})` : "";
    const facts = check.basis === "patient_facts" ? " It was given the patient's age band, sex, medicines and allergies, not the chart." : "";
    return { text: `Verdict checked: an independent model read the same evidence and decided "${check.verdict}"${p}.${facts}`, warn: false };
  }
  if (check.status === "not_settled") return { text: "No yes or no is given: an independent check of the same evidence could not settle it.", warn: false };
  if (check.status === "error") return { text: "The independent verdict check failed, so any yes or no here is the local model's alone. Read the evidence before relying on it.", warn: true };
  if (check.status === "not_checked")
    return {
      text:
        check.reason === "patient_specific"
          ? "Any yes or no here is the local model's alone: patient-specific questions are not sent for an independent check, and the local model's yes or no on its own is unreliable. Read the evidence before relying on it."
          : "Any yes or no here is the local model's alone: the independent verdict check is turned off. Read the evidence before relying on it.",
      warn: true,
    };
  return null;
}

const REMOVAL_TEXT: Record<string, string> = {
  claim_verifier: "the claim check found no support for it in the evidence",
  question_not_claim: "it repeated the question instead of answering it",
  contradicts_decision: "its verdict contradicted the independent check of the evidence",
};
const removalText = (reason?: string) =>
  REMOVAL_TEXT[String(reason || "")] || "it named a number or drug that is not in the evidence";

const INTENDED_USE =
  "Clinician decision support. It summarises retrieved evidence for a clinician to review. " +
  "It is not a diagnosis, an order or a replacement for clinical judgement.";

function AskedLine({ asked, pipeline, chartUsed }: { asked?: Asked; pipeline?: string; chartUsed?: boolean }) {
  if (!asked) return null;
  // UI audit F7: say whether the chart was actually found, so a mistyped ID is not read as patient-specific.
  const patient = !asked.patientId
    ? "none (general answer)"
    : chartUsed === undefined
      ? asked.patientId
      : chartUsed
        ? `${asked.patientId} (chart found)`
        : `${asked.patientId} (no chart found: general answer)`;
  return (
    <p className="asked">
      <strong>Answer to:</strong> {asked.query}
      <br />
      <span className="meta">
        Patient: {patient} · Pipeline:{" "}
        {PIPELINE_NAMES[pipeline || asked.pipeline] || pipeline || asked.pipeline}
      </span>
    </p>
  );
}

function ResultPanel({
  title,
  response,
  identity,
  trace,
  asked,
  onRetry,
}: {
  title?: string;
  response: any;
  trace?: any;
  asked?: Asked;
  onRetry?: () => void;
  identity?: { userId: string; orgId: string };
}) {
  const decision = response?.policy_decision || response?.sufficiency_decision;
  // A pipeline failure is not a verdict about the evidence: show it as a system error.
  const failed = Boolean(response?.degraded_mode?.error);
  // Naive RAG has no sufficiency gate, so its "accept" means only that passages were found.
  const ungated = response?.pipeline === "naive";
  const action = failed ? "failed" : ungated ? "ungated" : decision?.action || "pending";
  const chipText = failed ? "system error" : ungated ? "ungated" : String(action).replaceAll("_", " ");
  const basis = response?.basis || {};
  const withheld = basis.decision === "withheld" || action === "insufficient_evidence";
  const reason = basis.reason || (withheld ? decision?.reason : null);
  const limitations: string[] = basis.limitations || [];
  const removed: any[] = response?.answer_provenance?.unsupported_claims || [];
  const removedReasons = Array.from(new Set(removed.map((r) => removalText(r.reason))));
  const facets: FacetRow[] = response?.facet_coverage || response?.facet_matrix?.rows || [];
  const passages: Passage[] = response?.evidence_bundle?.passages || [];
  const contradictions: Contradiction[] =
    response?.contradictions || response?.contradiction_ledger?.pairs || [];
  const citations: any[] = response?.citations || [];
  const artifact = response?.answer_artifact || {};
  // Story S-basis-3: cited passages first and in full; the rest folded. On a withheld answer the
  // backend lists every retrieved passage as cited, so none is shown as used.
  const citedIds = new Set<string>(withheld ? [] : artifact.cited_chunk_ids || []);
  const citedPassages = passages.filter((p) => citedIds.has(p.chunk_id));
  const otherPassages = passages.filter((p) => !citedIds.has(p.chunk_id));
  const support: SentenceSupport[] = withheld ? [] : artifact.sentence_support || [];
  const citationFor = (id: string) => citations.find((c) => c.chunk_id === id);
  const rankingDepth = (response?.ranked_evidence || []).length;
  const shown = splitAlerts(artifact.rendered_text || response?.answer || "");
  const disputed = contradictions.filter((c) => !c.resolved && String(c.severity).toLowerCase() === "high");
  const checked = withheld ? null : verdictCheck(artifact.decision_check);

  if (failed) {
    return (
      <div className="result">
        {title ? <h2>{title}</h2> : null}
        <div className="chip failed">system error</div>
        <AskedLine asked={asked} pipeline={response?.pipeline} chartUsed={response?.basis?.inputs?.patient_chart_used} />
        <p className="answer" style={{ marginTop: 12 }}>
          No answer was produced because part of the system failed. This is not a finding about the
          evidence. Trace {response?.trace_id || "not available"}.
        </p>
        {decision?.reason ? <p className="meta">{decision.reason}</p> : null}
        {onRetry ? (
          <button type="button" className="secondary" onClick={onRetry}>
            Try again
          </button>
        ) : null}
        <p className="meta intended">{basis.intended_use || INTENDED_USE}</p>
        <div className="drawer">
          <h2>Audit trace</h2>
          <details>
            <summary>Full JSON</summary>
            <pre>{JSON.stringify(trace || response, null, 2)}</pre>
          </details>
        </div>
      </div>
    );
  }

  return (
    <div className="result">
      {title ? <h2>{title}</h2> : null}
      <div className={`chip ${action}`}>{chipText}</div>
      <AskedLine asked={asked} pipeline={response?.pipeline} chartUsed={response?.basis?.inputs?.patient_chart_used} />
      {ungated ? (
        <p className="meta">
          Naive RAG does not check whether the evidence is sufficient. Use it for comparison, not for care decisions.
        </p>
      ) : null}
      {reason ? (
        <p className="notice">
          <strong>Why the answer was withheld:</strong> {reason}
        </p>
      ) : null}
      {limitations.length ? (
        <ul className="notice">
          {limitations.map((text) => (
            <li key={text}>{text}</li>
          ))}
        </ul>
      ) : null}
      {checked ? <p className={checked.warn ? "notice" : "meta"}>{checked.text}</p> : null}
      {removed.length ? (
        <p className="notice">
          {removed.length} sentence{removed.length === 1 ? " was" : "s were"} withheld from this answer: {removedReasons.join("; ")}.
          The withheld text is in the audit trace.
        </p>
      ) : null}
      {disputed.length ? (
        <div className="notice">
          <strong>Sources disagree:</strong>
          <ul>
            {disputed.map((c, idx) => (
              <li key={`${c.chunk_id_a}-${c.chunk_id_b}-${idx}`}>
                {facetName(c.facet)}: {c.reason}
              </li>
            ))}
          </ul>
        </div>
      ) : null}
      <p className="meta" style={{ marginTop: 10 }}>
        Uncertainty {response.uncertainty_level || "not stated"} · Trace {response.trace_id}
      </p>
      {shown.alerts.length ? (
        <div className="alert" role="alert">
          <strong>Medication alerts</strong>
          <ul>
            {shown.alerts.map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
        </div>
      ) : null}
      <p className="answer" style={{ marginTop: 16 }}>
        {shown.body}
      </p>
      {support.length > 0 ? (
        <div className="support">
          <h3>Which passage backs each statement</h3>
          <ul>
            {support.map((s, i) => (
              <li key={`${s.chunk_id}-${i}`}>
                “{s.sentence}” <a href={`#passage-${s.chunk_id}`}>{s.chunk_id}</a>
                <span className="meta"> · claim check {s.support.toFixed(2)}</span>
              </li>
            ))}
          </ul>
        </div>
      ) : null}

      <p className="meta intended">{basis.intended_use || INTENDED_USE}</p>
      {identity && response?.trace_id && !withheld ? (
        <FeedbackBar key={response.trace_id} traceId={response.trace_id} identity={identity} />
      ) : null}

      <div style={{ marginTop: 22 }}>
        <h2>Facet coverage</h2>
        <div className="matrix">
          {facets.length === 0 ? (
            <div className="meta">{ungated ? "Naive RAG does not score facets." : "No facet rows."}</div>
          ) : (
            facets.map((row) => (
              <div className="row" key={row.facet}>
                <strong>
                  {facetName(row.facet)} · {row.status}
                  {row.required ? " (required)" : ""}
                </strong>
                <span className="meta">
                  Coverage {(row.lower_confidence_bound ?? 0).toFixed(2)}
                  {row.threshold != null ? `, needs ${row.threshold.toFixed(2)}` : ""}
                </span>
              </div>
            ))
          )}
        </div>
      </div>

      <div style={{ marginTop: 22 }}>
        <h2>{withheld ? "Evidence considered" : "Cited in the answer"}</h2>
        <p className="meta">
          {withheld
            ? `${passages.length} retrieved; none used, because the answer was withheld.`
            : `${citedPassages.length} cited of ${passages.length} retrieved.`}
        </p>
        <div className="evidence">
          {citedPassages.map((p) => (
            <PassageCard key={p.chunk_id} passage={p} citation={citationFor(p.chunk_id)} full />
          ))}
        </div>
        {otherPassages.length > 0 ? (
          <details className="uncited" open={withheld}>
            <summary>
              {withheld ? "Retrieved, not used" : "Retrieved, not cited"} ({otherPassages.length})
            </summary>
            <div className="evidence">
              {otherPassages.map((p) => (
                <PassageCard key={p.chunk_id} passage={p} citation={citationFor(p.chunk_id)} />
              ))}
            </div>
          </details>
        ) : null}
        {passages.length === 0 ? <div className="meta">No passages retrieved.</div> : null}
      </div>

      <div style={{ marginTop: 22 }}>
        <h2>Contradiction ledger</h2>
        <div className="conflicts">
          {contradictions.length === 0 ? (
            <div className="meta">No contradictions recorded.</div>
          ) : (
            contradictions.map((c, idx) => (
              <div className="row" key={`${c.chunk_id_a}-${c.chunk_id_b}-${idx}`}>
                <strong>
                  {c.facet} · {c.severity}
                  {c.resolved ? " · resolved" : " · unresolved"}
                </strong>
                <span className="meta">
                  {evidenceLabel(c.chunk_id_a)} ↔ {evidenceLabel(c.chunk_id_b)}
                </span>
                <p style={{ margin: "6px 0 0" }}>{c.reason}</p>
              </div>
            ))
          )}
        </div>
      </div>

      <div className="drawer">
        <h2>Audit trace</h2>
        <p className="meta">
          Pipeline {response.pipeline || "-"} · generator {response.generator_profile || "-"} · retrieval{" "}
          {response.retrieval_backend || "n/a"} · {citedPassages.length} cited of {passages.length} retrieved · ranked {rankingDepth} · abstained{" "}
          {String(Boolean(artifact.abstained))}
        </p>
        <details>
          <summary>Retrieval / rerank / tools / full JSON</summary>
          <pre>{JSON.stringify(trace || response, null, 2)}</pre>
        </details>
      </div>
    </div>
  );
}

function currentSignIn(): Identity | null {
  const token = savedToken();
  const identity = token ? tokenIdentity(token) : null;
  if (token && (!identity || (identity.expires && identity.expires * 1000 <= Date.now()))) {
    saveToken(null);
    return null;
  }
  return identity;
}

/** UI audit F9: sign in with the access token the organisation issued; the token names the user. */
function SignIn({ identity, onChange, prompt }: { identity: Identity | null; onChange: (i: Identity | null) => void; prompt: boolean }) {
  const [token, setToken] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  if (identity) {
    return (
      <p className="meta signed-in">
        Signed in as <strong>{identity.userId}</strong> ({identity.orgId}).{" "}
        <button
          type="button"
          className="link"
          onClick={() => {
            saveToken(null);
            onChange(null);
          }}
        >
          Sign out
        </button>
      </p>
    );
  }
  return (
    <details className="sign-in" open={prompt}>
      <summary>Sign in with an access token</summary>
      <label htmlFor="token">Access token</label>
      <input id="token" type="password" autoComplete="off" value={token} onChange={(e) => setToken(e.target.value)} />
      <button
        type="button"
        className="secondary"
        disabled={!token.trim()}
        onClick={() => {
          const identity = tokenIdentity(token.trim());
          if (!identity) return setProblem("That is not an access token with a user and an organisation.");
          if (identity.expires && identity.expires * 1000 <= Date.now()) return setProblem("That token has expired.");
          saveToken(token.trim());
          setToken("");
          setProblem(null);
          onChange(identity);
        }}
      >
        Sign in
      </button>
      <p className="meta">Kept for this browser tab only.</p>
      {problem ? (
        <p className="error" role="alert">
          {problem}
        </p>
      ) : null}
    </details>
  );
}

export function App() {
  const [query, setQuery] = useState("");
  const [patientId, setPatientId] = useState("");
  const [signedIn, setSignedIn] = useState<Identity | null>(currentSignIn);
  const [needsSignIn, setNeedsSignIn] = useState(false);
  const [typedOrg, setOrgId] = useState("demo-org");
  const [typedUser, setUserId] = useState("clinician-1");
  // Signed in, the token decides who is asking; the free-text fields are for a local, auth-off install.
  const orgId = signedIn?.orgId ?? typedOrg;
  const userId = signedIn?.userId ?? typedUser;
  const [pipeline, setPipeline] = useState<Pipeline>("full");
  const [topK, setTopK] = useState(5);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [response, setResponse] = useState<any>(null);
  const [compare, setCompare] = useState<any>(null);
  const [trace, setTrace] = useState<any>(null);
  const [asked, setAsked] = useState<Asked | undefined>(undefined);
  // Each submit gets a ticket; a response for an older ticket is dropped, never shown under a newer question.
  const ticket = useRef(0);
  const inFlight = useRef<AbortController | null>(null);
  const portals = portalUrls();

  const buttonLabel =
    pipeline === "naive" ? "Ask naive-RAG" : pipeline === "two-stage" ? "Ask two-stage" : pipeline === "all" ? "Compare all" : "Ask full MedSwin";

  async function run(request: Asked) {
    const mine = ++ticket.current;
    inFlight.current?.abort();
    const controller = new AbortController();
    inFlight.current = controller;
    setLoading(true);
    setError(null);
    setTrace(null);
    setCompare(null);
    setResponse(null);
    // The identity at the moment of asking (a retry after signing in asks as the new identity).
    const who = { userId, orgId };
    setAsked({ ...request, ...who });
    try {
      const payload = {
        query: request.query,
        user_id: who.userId,
        org_id: who.orgId,
        patient_id: request.patientId || undefined,
        top_k: request.pipeline === "naive" ? topK : undefined,
      };
      const data = await runChat(request.pipeline, payload, controller.signal);
      if (mine !== ticket.current) return;
      if (request.pipeline === "all") {
        setCompare(data);
      } else {
        setResponse(data);
        if (data.trace_id) {
          try {
            const fetched = await getTrace(data.trace_id, who.orgId);
            if (mine === ticket.current) setTrace(fetched);
          } catch {
            /* chat succeeded; trace optional */
          }
        }
      }
    } catch (err) {
      if (mine !== ticket.current) return;
      if (controller.signal.aborted) setError("Cancelled. Nothing was answered; the server stopped the request.");
      else if (err instanceof SignInRequired) {
        saveToken(null);
        setSignedIn(null);
        setNeedsSignIn(true);
        setError(`${err.message} Sign in, then ask again; your question is kept.`);
      } else setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (mine === ticket.current) setLoading(false);
    }
  }

  function onSubmit(event: FormEvent) {
    event.preventDefault();
    void run({ query: query.trim(), patientId: patientId.trim(), pipeline });
  }

  const retry = asked ? () => void run(asked) : undefined;
  const cancel = () => inFlight.current?.abort();

  return (
    <div className="shell">
      <header className="brand">
        <h1>MedSwin</h1>
        <p>
          Evidence-gated decision support for clinicians. Each answer shows the evidence it used, the
          checks it passed and its audit trace, or says why it was withheld.
        </p>
      </header>

      <div className="workspace">
        <form className="panel" onSubmit={onSubmit}>
          <h2>Clinical query</h2>
          <fieldset disabled={loading} className="fields">
          <fieldset className="pipeline-group">
          <legend>Pipeline</legend>
          <div className="pipeline">
            {(
              [
                ["full", "Full MedSwin"],
                ["two-stage", "Two-stage"],
                ["naive", "Naive RAG"],
                ["all", "Compare all"],
              ] as const
            ).map(([value, label]) => (
              <label key={value} className={pipeline === value ? "on" : ""}>
                <input
                  type="radio"
                  name="pipeline"
                  value={value}
                  checked={pipeline === value}
                  onChange={() => setPipeline(value)}
                />
                {label}
              </label>
            ))}
          </div>
          </fieldset>
          <label htmlFor="query">Question</label>
          <textarea
            id="query"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
                e.preventDefault();
                e.currentTarget.form?.requestSubmit();
              }
            }}
            maxLength={6000}
            aria-describedby="query-hint"
            placeholder="Can this patient continue metformin after the latest renal-function result?"
            required
          />
          <p id="query-hint" className="meta">Ctrl or Cmd + Enter to run.</p>
          <label htmlFor="patient">Patient ID</label>
          <input
            id="patient"
            value={patientId}
            onChange={(e) => setPatientId(e.target.value)}
            placeholder="optional EMR scope"
          />
          <SignIn
            identity={signedIn}
            prompt={needsSignIn}
            onChange={(identity) => {
              if (!identity) {
                // Signed out: the next person at this screen must not see the last answer or its chart passages.
                ticket.current++;
                inFlight.current?.abort();
                setLoading(false);
                setResponse(null);
                setCompare(null);
                setTrace(null);
                setAsked(undefined);
                setError(null);
                setQuery("");
                setPatientId("");
              }
              setSignedIn(identity);
              setNeedsSignIn(false);
            }}
          />
          <label htmlFor="org">Organization</label>
          <input id="org" value={orgId} readOnly={Boolean(signedIn)} onChange={(e) => setOrgId(e.target.value)} />
          <label htmlFor="user">User</label>
          <input id="user" value={userId} readOnly={Boolean(signedIn)} onChange={(e) => setUserId(e.target.value)} />
          {pipeline === "naive" ? (
            <>
              <label htmlFor="topk">Naive top-K</label>
              <input
                id="topk"
                type="number"
                min={1}
                max={20}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value) || 5)}
              />
            </>
          ) : null}
          </fieldset>
          <button type="submit" disabled={loading || !query.trim()}>
            {loading ? "Running…" : buttonLabel}
          </button>
          {loading ? (
            <button type="button" className="secondary" onClick={cancel}>
              Cancel
            </button>
          ) : null}
          {error ? (
            <div className="error" role="alert">
              {error}
              {retry ? (
                <button type="button" className="secondary" onClick={retry}>
                  Try again
                </button>
              ) : null}
            </div>
          ) : null}
        </form>

        <section className="panel" aria-live="polite" aria-busy={loading}>
          <h2>Decision support</h2>
          {loading ? (
            <p className="meta">
              Working on: {asked?.query}. The local model can take a few minutes.
            </p>
          ) : compare ? (
            <>
              <div className="compare-grid">
                <ResultPanel title="Full MedSwin" response={(compare.results || {}).full || {}} asked={asked} />
                <ResultPanel title="Two-stage" response={(compare.results || {})["two-stage"] || {}} asked={asked} />
                <ResultPanel title="Naive RAG (ungated)" response={(compare.results || {}).naive || {}} asked={asked} />
              </div>
              <div className="drawer">
                <h2>Diff</h2>
                <pre>{JSON.stringify(compare.adjacent_diffs || {}, null, 2)}</pre>
              </div>
            </>
          ) : response ? (
            <ResultPanel
              response={response}
              trace={trace}
              asked={asked}
              onRetry={retry}
              identity={{ userId: asked?.userId ?? userId, orgId: asked?.orgId ?? orgId }}
            />
          ) : (
            <p className="meta">
              Submit a clinical question to see the answer, the evidence it rests
              on and whether the evidence was sufficient. Compare all runs every
              pipeline on the same question.
            </p>
          )}
        </section>
      </div>
      <footer className="meta operator-links">
        For operators: <a href={portals.dashboard}>Ops dashboard</a> · <a href={portals.docs}>API reference</a>
      </footer>
    </div>
  );
}
