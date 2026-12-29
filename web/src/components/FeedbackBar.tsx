import { useRef, useState } from "react";
import { sendFeedback } from "../api.ts";
import { Icon } from "./Icon.tsx";

// UI audit F10. Codes match OVERRIDE_REASONS in app/api/v1/endpoints/feedback.py.
const OVERRIDE_REASONS: [string, string][] = [
  ["not-relevant", "Not relevant to this patient"],
  ["evidence-misread", "The evidence was misread or is wrong"],
  ["outdated", "Out of date or superseded guidance"],
  ["already-addressed", "Already addressed"],
  ["patient-preference", "Patient preference or circumstances"],
  ["other", "Other"],
];

export function FeedbackBar({ traceId, userId, orgId }: { traceId: string; userId: string; orgId: string }) {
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
        user_id: userId,
        org_id: orgId,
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
        <Icon name="check" />
        Your feedback is recorded against this answer.
      </p>
    );
  }
  return (
    <div className="feedback">
      <span className="meta">Is this answer right for your patient?</span>
      {mode !== "override" ? (
        <>
          <button
            type="button"
            className="icon-button secondary"
            aria-label="Agree"
            data-tip="Agree"
            disabled={mode === "sending"}
            onClick={() => void submit("accepted")}
          >
            <Icon name="thumbUp" />
          </button>
          <button
            type="button"
            className="icon-button secondary"
            aria-label="Disagree"
            data-tip="Disagree"
            disabled={mode === "sending"}
            onClick={() => setMode("override")}
          >
            <Icon name="thumbDown" />
          </button>
        </>
      ) : (
        <form
          className="feedback-form"
          onSubmit={(e) => {
            e.preventDefault();
            void submit("overridden");
          }}
        >
          <label htmlFor={`reason-${traceId}`}>Reason</label>
          <select id={`reason-${traceId}`} value={reason} required autoFocus onChange={(e) => setReason(e.target.value)}>
            <option value="">Choose a reason</option>
            {OVERRIDE_REASONS.map(([code, text]) => (
              <option key={code} value={code}>
                {text}
              </option>
            ))}
          </select>
          <label htmlFor={`comment-${traceId}`}>Comment (optional; do not include patient details)</label>
          <textarea id={`comment-${traceId}`} maxLength={500} value={comment} onChange={(e) => setComment(e.target.value)} />
          <div className="actions">
            <button type="submit" disabled={!reason}>
              <Icon name="thumbDown" />
              Record disagreement
            </button>
            <button type="button" className="icon-button secondary" aria-label="Back" data-tip="Back" onClick={() => setMode("idle")}>
              <Icon name="close" />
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
