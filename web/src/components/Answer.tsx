import { useState } from "react";
import { copyText, describeAnswer, facetName, GAPS_NOTE, keyed, sourceName, verdictIcon, type AnswerView } from "../answer.ts";
import type { Turn } from "../conversation.ts";
import type { ChatResponse } from "../types.ts";
import { EvidenceAndChecks, openSource, sourceId, Sources } from "./Evidence.tsx";
import { FeedbackBar } from "./FeedbackBar.tsx";
import { Icon } from "./Icon.tsx";

export function MedicationAlerts({ alerts, id }: { alerts: string[]; id?: string }) {
  if (!alerts.length) return null;
  return (
    <div className="alert" role="alert" id={id} tabIndex={-1}>
      <strong>
        <Icon name="alert" />
        Medication alerts
      </strong>
      <ul>
        {keyed(alerts).map(({ key, text }) => (
          <li key={key}>{text}</li>
        ))}
      </ul>
    </div>
  );
}

function AnswerBody({ view, scope }: { view: AnswerView; scope: string }) {
  return (
    <p className="answer">
      {view.pieces.map((piece, i) => {
        if ("text" in piece) return <span key={i}>{piece.text}</span>;
        const id = sourceId(scope, piece.cite);
        return (
          <a
            key={i}
            className="cite"
            href={`#${id}`}
            aria-label={`Source ${piece.cite}, ${sourceName(view.cited[piece.cite - 1])}`}
            onClick={(e) => {
              e.preventDefault();
              openSource(id);
            }}
          >
            {piece.cite}
          </a>
        );
      })}
    </p>
  );
}

/** What limits the answer. Never folded away: a reader must not have to look for it. */
function Limits({ view }: { view: AnswerView }) {
  const warnings = [...view.limitations, ...(view.verdict?.warn ? [view.verdict.text] : []), ...(view.removed ? [view.removed] : [])];
  if (!warnings.length && !view.gaps.length && !view.disputed.length) return null;
  return (
    <section className="limits">
      <h3>
        <Icon name="warning" />
        Before you rely on this
      </h3>
      <ul>
        {view.disputed.map((c, i) => (
          <li key={`d${i}`}>
            <Icon name="split" size={16} /> <strong>Sources disagree</strong> on {facetName(c.facet)}: {c.reason}
          </li>
        ))}
        {view.gaps.length ? (
          <li>
            <Icon name="gap" size={16} /> <strong>Gaps in the evidence</strong>
            <ul>
              {keyed(view.gaps).map(({ key, text }) => (
                <li key={key}>{text}</li>
              ))}
            </ul>
            {GAPS_NOTE}
          </li>
        ) : null}
        {keyed(warnings).map(({ key, text }) => (
          <li key={key}>{text}</li>
        ))}
        {view.withheldText.length ? (
          <li>
            <Icon name="warning" size={16} /> <strong>Withheld sentences: not verified, not part of the answer</strong>
            <ul>
              {view.withheldText.map((w) => (
                <li key={w.text}>
                  “{w.text}” <em>Removed because {w.why}.</em>
                </li>
              ))}
            </ul>
          </li>
        ) : null}
      </ul>
    </section>
  );
}

function CopyButton({ response }: { response: ChatResponse }) {
  const [state, setState] = useState("");
  const copied = state.startsWith("Copied");
  return (
    <>
      <button
        type="button"
        className="icon-button secondary"
        aria-label="Copy answer"
        data-tip="Copy answer"
        onClick={async () => {
          try {
            await navigator.clipboard.writeText(copyText(response));
            setState("Copied with its alerts, limits and sources.");
          } catch {
            setState("This browser did not allow copying.");
          }
        }}
      >
        <Icon name={copied ? "check" : "copy"} />
      </button>
      <span className="meta" role="status">
        {state}
      </span>
    </>
  );
}

const COVERAGE = ["limited", "moderate", "strong"];

/** Three steps for the gate's grade. Coverage of the question, not the quality of the studies. */
function CoverageMeter({ response, view }: { response: ChatResponse; view: AnswerView }) {
  const grade = (response.policy_decision || response.sufficiency_decision)?.grade;
  const level = view.kind === "answered" && view.grade && typeof grade === "string" ? COVERAGE.indexOf(grade.toLowerCase()) + 1 : 0;
  if (!level) return null;
  return (
    <span className="meter" aria-hidden="true">
      {COVERAGE.map((step, i) => (
        <i key={step} className={i < level ? "on" : ""} />
      ))}
    </span>
  );
}

type Props = { response: ChatResponse; turn: Turn; scope: string; feedback?: boolean };

/** One finished answer. Its medication alerts are drawn by the caller, above everything here. */
export function Answer({ response, turn, scope, feedback = true }: Props) {
  const view = describeAnswer(response);
  const chartMissing = Boolean(turn.patientId) && response.basis?.inputs?.patient_chart_used === false;

  if (view.kind === "failed") {
    return (
      <div role="alert">
        <p className="headline failed">
          <Icon name="alert" size={24} />
          {view.headline}
        </p>
        <p className="answer">
          Part of the system failed. This is not a finding about the evidence. Trace {response.trace_id || "not available"}.
        </p>
        {view.reason ? <p className="meta">{view.reason}</p> : null}
        <Limits view={view} />
        <EvidenceAndChecks view={view} response={response} orgId={turn.orgId} />
      </div>
    );
  }

  return (
    <div className="answer-grid">
      <div className="answer-main">
      <p
        className={`headline ${view.kind}${view.grade && view.headline.startsWith("Limited") ? " limited" : ""}${view.checksMissing.length ? " checks" : ""}`}
        role="heading"
        aria-level={3}
      >
        <Icon name={verdictIcon(view)} size={24} />
        {view.headline}
        <CoverageMeter response={response} view={view} />
        {response.uncertainty_level && !view.grade && view.kind === "answered" ? (
          <span className="meta">Uncertainty: {response.uncertainty_level}</span>
        ) : null}
      </p>
      {view.checksMissing.length ? (
        <p className="notice checks-missing">{view.checksMissing.join(" ")}</p>
      ) : null}
      {view.kind === "ungated" ? (
        <p className="notice">Naive RAG does not check whether the evidence is sufficient. Use it for comparison, not for care decisions.</p>
      ) : null}
      {chartMissing ? (
        <p className="notice">
          No chart was found for patient {turn.patientId}, so this is a general answer. Check the patient ID.
        </p>
      ) : null}
      {turn.contextLost ? (
        <p className="notice">The server started a new session, so this answer did not take your earlier questions into account.</p>
      ) : null}
      {turn.revised ? (
        <p className="notice">The final check changed or removed text shown while this answer was being written. Use the text below.</p>
      ) : null}
      <AnswerBody view={view} scope={scope} />
      {view.reason ? (
        <p className="notice">
          <strong>Why the answer was withheld:</strong> {view.reason}
        </p>
      ) : null}
      {view.verdict && !view.verdict.warn ? <p className="meta">{view.verdict.text}</p> : null}
      <Limits view={view} />
      <div className="toolbar">
        {feedback && response.trace_id && view.kind !== "withheld" ? (
          <FeedbackBar traceId={response.trace_id} userId={turn.userId} orgId={turn.orgId} />
        ) : null}
        <CopyButton response={response} />
      </div>
      <p className="meta">{view.intendedUse}</p>
      </div>
      <div className="answer-side">
        <Sources view={view} response={response} scope={scope} />
        <EvidenceAndChecks view={view} response={response} orgId={turn.orgId} />
      </div>
    </div>
  );
}
