import { useEffect, useRef, useState } from "react";
import { Icon } from "./Icon.tsx";

/**
 * Before the first question the ID is a plain field. After it, the ID is fixed text: changing it is a
 * separate step that starts a new conversation, so the name shown always matches the answers below it.
 */
export function PatientBar({ patientId, started, onChange }: { patientId: string; started: boolean; onChange: (id: string) => void }) {
  const [draft, setDraft] = useState<string | null>(null);
  // The conversation keeps the ID trimmed; the field keeps what was typed, so a space inside an ID survives.
  const [typed, setTyped] = useState(patientId);
  // Closing the form gives the focus back to the button that opened it.
  const wasOpen = useRef(false);
  // A new conversation starts with the form shut, so its first question does not lose the focus to it.
  useEffect(() => {
    if (started) return;
    wasOpen.current = false;
    setDraft(null);
  }, [started]);

  if (!started) {
    return (
      <div className="patient">
        <label htmlFor="patient">
          <Icon name="chart" />
          Patient ID
        </label>
        <input
          id="patient"
          value={typed.trim() === patientId ? typed : patientId}
          autoComplete="off"
          aria-describedby="patient-hint"
          onChange={(e) => {
            setTyped(e.target.value);
            onChange(e.target.value);
          }}
        />
        <p id="patient-hint" className="meta">
          Leave empty for a general question.
        </p>
      </div>
    );
  }

  const current = (
    <>
      <Icon name={patientId ? "chart" : "book"} />
      {patientId ? (
        <span>
          Patient <strong>{patientId}</strong>
        </span>
      ) : (
        <strong>General questions, no patient</strong>
      )}
    </>
  );

  if (draft === null) {
    return (
      <div className="patient fixed">
        <p>{current}</p>
        <button
          type="button"
          className="icon-button quiet"
          aria-label="Change patient"
          data-tip="Change patient"
          autoFocus={wasOpen.current}
          onClick={() => {
            wasOpen.current = true;
            setDraft("");
          }}
        >
          <Icon name="swap" />
        </button>
      </div>
    );
  }
  return (
    <form
      className="patient"
      onSubmit={(e) => {
        e.preventDefault();
        setDraft(null);
        onChange(draft);
      }}
    >
      <p className="current">{current}</p>
      <label htmlFor="patient">New patient ID</label>
      <input id="patient" value={draft} autoFocus autoComplete="off" aria-describedby="patient-hint" onChange={(e) => setDraft(e.target.value)} />
      <p id="patient-hint" className="meta">
        This clears the answers on screen and starts a new conversation. Leave empty for general questions.
      </p>
      {/* This one clears the screen, so both choices keep their words. */}
      <div className="actions">
        <button type="submit">
          <Icon name="newChat" />
          Start new conversation
        </button>
        <button type="button" className="secondary" onClick={() => setDraft(null)}>
          <Icon name="close" />
          Keep this patient
        </button>
      </div>
    </form>
  );
}
