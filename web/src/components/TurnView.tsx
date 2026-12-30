import { useEffect, useState } from "react";
import { describeAnswer, partialView, PIPELINE_NAMES, MEDICATION_CHECK_NOTE } from "../answer.ts";
import { alertsOf, CHART_NOT_KEPT, type Turn } from "../conversation.ts";
import { Answer, MedicationAlerts } from "./Answer.tsx";
import { Icon, type IconName } from "./Icon.tsx";

const STAGES: [string, IconName, string][] = [
  ["understanding", "question", "Reading the question"],
  ["searching", "search", "Searching the evidence"],
  ["checking_evidence", "scale", "Checking the evidence"],
  ["writing", "pencil", "Writing the answer"],
  ["checking_answer", "shieldCheck", "Checking the answer"],
];

/** The time now, updated every second while `on`. */
function useClock(on: boolean): number {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    if (!on) return;
    setNow(Date.now());
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [on]);
  return now;
}

function Progress({ turn }: { turn: Turn }) {
  const seconds = Math.max(0, Math.round((useClock(true) - turn.startedAt) / 1000));
  const at = STAGES.findIndex(([id]) => id === turn.stage);
  const stage = turn.stageMessage || STAGES[at]?.[2] || (turn.pipeline === "all" ? "Running three pipelines" : "Working on your question");
  return (
    <div className="progress">
      {turn.pipeline === "all" ? null : (
        <ol className="stages" aria-hidden="true">
          {STAGES.map(([id, icon, name], i) => (
            <li key={id} className={i < at ? "done" : i === at ? "now" : ""} title={name}>
              <Icon name={icon} />
            </li>
          ))}
        </ol>
      )}
      <p>
        {stage} <span className="meta">{seconds} s</span>
      </p>
    </div>
  );
}

function PartialAnswer({ turn }: { turn: Turn }) {
  const { body } = partialView(turn.partial);
  if (turn.status === "streaming") {
    return (
      <>
        <p className="headline partial">Checked answer</p>
        <p className="meta">This text passed the evidence, claim and medication checks. The final record is still being saved.</p>
        <p className="answer" aria-busy="true">
          {body}
        </p>
      </>
    );
  }
  const stopped = turn.status === "stopped";
  // Only a Stop the clinician pressed is called a Stop. A reload stops the work without anyone asking for it.
  const headline = turn.interrupted ? "Interrupted by reload: incomplete answer" : stopped ? "Stop requested: incomplete answer" : "Incomplete answer";
  const lead = turn.partial.length ? "The rest of this answer was not written. " : "Stopped before any of the answer was written. ";
  return (
    <>
      <p className="headline partial">{headline}</p>
      <p className="notice">
        {lead}
        The medication check may not have run, so interaction and allergy alerts could be missing.
      </p>
      {turn.stopUnconfirmed ? (
        <p className="notice" role="alert">
          The server did not confirm the stop, so it may still be working on this question.
        </p>
      ) : null}
      {body ? <p className="answer">{body}</p> : null}
    </>
  );
}

function RetryButton({ label, retryAt, onClick }: { label: string; retryAt?: number; onClick: () => void }) {
  const [waiting, setWaiting] = useState(Boolean(retryAt && retryAt > Date.now()));
  const now = useClock(waiting);
  const left = retryAt ? Math.ceil((retryAt - now) / 1000) : 0;
  useEffect(() => {
    if (waiting && left <= 0) setWaiting(false);
  }, [waiting, left]);
  return (
    <button type="button" className="icon-button secondary" aria-label={label} data-tip={label} disabled={waiting} onClick={onClick}>
      <Icon name="retry" />
      {waiting ? <span>You can try again in {left} s</span> : null}
    </button>
  );
}

const ARMS: [string, string, IconName][] = [
  ["full", "Full MedSwin", "layers"],
  ["two-stage", "Two-stage", "filter"],
  ["naive", "Naive RAG", "bolt"],
];

function Comparison({ turn, scope }: { turn: Turn; scope: string }) {
  const results = turn.compare?.results || {};
  return (
    <>
      <p className="meta">Each pipeline answered on its own. This comparison is not part of the conversation's context.</p>
      <div className="compare">
        {ARMS.map(([key, name, icon]) => (
          <section key={key} aria-label={name}>
            <h3>
              <Icon name={icon} />
              {name}
            </h3>
            {results[key] ? (
              <>
                <MedicationAlerts alerts={describeAnswer(results[key]).alerts} />
                <Answer response={results[key]} turn={turn} scope={`${scope}-${key}`} feedback={false} />
              </>
            ) : (
              <p className="meta">No result came back for this pipeline.</p>
            )}
          </section>
        ))}
      </div>
      <details className="fold">
        <summary>Differences between pipelines</summary>
        <pre tabIndex={0} aria-label="Differences between pipelines">
          {JSON.stringify(turn.compare?.adjacent_diffs || {}, null, 2)}
        </pre>
      </details>
    </>
  );
}

type Props = {
  turn: Turn;
  number: number;
  /** Trying again and editing are offered on the last turn only, so the thread stays in order. */
  onAgain?: () => void;
  onEdit?: () => void;
};

export function TurnView({ turn, number, onAgain, onEdit }: Props) {
  const scope = `turn-${turn.id}`;
  const systemFailed = Boolean(turn.response?.degraded_mode?.error);
  const over = turn.status === "stopped" || turn.status === "failed" || systemFailed || Boolean(turn.chartNotKept);
  const canRetry = turn.status !== "failed" || turn.error?.retryable;
  return (
    <article className={`turn${turn.compare ? " wide" : ""}`} id={scope} aria-labelledby={`${scope}-label`}>
      <div className="question">
        <h2 id={`${scope}-label`}>Question {number}</h2>
        <p>{turn.question}</p>
        <p className="meta">
          {turn.patientId ? `Patient ${turn.patientId}` : "General question, no patient"}
          {turn.pipeline === "full" ? "" : ` · ${PIPELINE_NAMES[turn.pipeline]}`}
        </p>
      </div>

      {/* Alerts come before everything else and keep their place while the answer is written and finished. */}
      {turn.chartNotKept && turn.status !== "waiting" && turn.status !== "streaming" ? <p className="notice">{CHART_NOT_KEPT}</p> : null}
      {turn.compare ? null : <MedicationAlerts alerts={alertsOf(turn)} id={`${scope}-alerts`} />}
      {turn.response || turn.compare || turn.partial.length ? <p className="meta check-note">{MEDICATION_CHECK_NOTE}</p> : null}
      {turn.status === "waiting" || turn.status === "streaming" ? <Progress turn={turn} /> : null}
      {turn.status === "streaming" || turn.status === "stopped" || (turn.status === "failed" && turn.partial.length) ? <PartialAnswer turn={turn} /> : null}
      {turn.status === "failed" ? (
        <p className="error" role="alert">
          {turn.error?.message}
        </p>
      ) : null}
      {turn.response ? <Answer response={turn.response} turn={turn} scope={scope} /> : null}
      {turn.compare ? <Comparison turn={turn} scope={scope} /> : null}

      {over && (onAgain || onEdit) ? (
        <div className="actions">
          {onAgain && canRetry ? (
            <RetryButton
              key={turn.error?.retryAt}
              label={turn.status === "stopped" || turn.chartNotKept ? "Ask again" : "Try again"}
              retryAt={turn.error?.retryAt}
              onClick={onAgain}
            />
          ) : null}
          {onEdit ? (
            <button type="button" className="icon-button secondary" aria-label="Edit question" data-tip="Edit question" onClick={onEdit}>
              <Icon name="pencil" />
            </button>
          ) : null}
        </div>
      ) : null}
    </article>
  );
}
