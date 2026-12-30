import { useLayoutEffect, useRef, type RefObject } from "react";
import { composerHint } from "../composer.ts";
import { Icon } from "./Icon.tsx";

type Props = {
  draft: string;
  onDraft: (text: string) => void;
  onSend: () => void;
  onStop: () => void;
  running: boolean;
  followUp: boolean;
  compare: boolean;
  input: RefObject<HTMLTextAreaElement | null>;
};

export function Composer({ draft, onDraft, onSend, onStop, running, followUp, compare, input }: Props) {
  // Stop disappears when the answer ends. If it had the focus, or nothing has it, give the focus back to the question box.
  const stopHadFocus = useRef(false);
  const wasRunning = useRef(false);
  useLayoutEffect(() => {
    const ended = wasRunning.current && !running;
    wasRunning.current = running;
    if (!ended) return;
    const focusLost = !document.activeElement || document.activeElement === document.body;
    if (focusLost || stopHadFocus.current) input.current?.focus();
    stopHadFocus.current = false;
  }, [running, input]);

  const sendName = compare ? "Compare" : "Ask";

  return (
    <form
      className="composer"
      onSubmit={(e) => {
        e.preventDefault();
        // The Ask button turns into Stop below. Keep the focus in the question box, not on a button that is removed.
        input.current?.focus();
        onSend();
      }}
    >
      <label htmlFor="query">{compare ? "Question to compare" : followUp ? "Ask a follow-up" : "Ask a clinical question"}</label>
      <div className="composer-row">
        <textarea
          id="query"
          ref={input}
          rows={1}
          value={draft}
          maxLength={6000}
          aria-describedby="query-hint"
          placeholder={followUp ? "" : "Can this patient continue metformin after the latest renal-function result?"}
          onChange={(e) => onDraft(e.target.value)}
          onKeyDown={(e) => {
            // While an input method is composing, Enter confirms the characters, not the question.
            // Safari reports that Enter with key code 229 instead of isComposing.
            if (e.key !== "Enter" || e.nativeEvent.isComposing || e.keyCode === 229) return;
            const send = e.metaKey || e.ctrlKey || (!e.shiftKey && !window.matchMedia("(pointer: coarse)").matches);
            if (!send) return;
            e.preventDefault();
            onSend();
          }}
        />
        {running ? (
          <button
            type="button"
            className="icon-button stop"
            aria-label="Stop"
            data-tip="Stop (Esc)"
            onClick={onStop}
            onFocus={() => (stopHadFocus.current = true)}
            onBlur={() => (stopHadFocus.current = false)}
          >
            <Icon name="stop" />
          </button>
        ) : (
          <button type="submit" className="icon-button" aria-label={sendName} data-tip={sendName} disabled={!draft.trim()}>
            <Icon name={compare ? "compare" : "send"} />
          </button>
        )}
      </div>
      <p id="query-hint" className="meta">
        {composerHint(running)}
      </p>
    </form>
  );
}
