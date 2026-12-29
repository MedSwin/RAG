import { useEffect, useRef, useState } from "react";
import { describeAnswer } from "./answer.ts";
import { currentSignIn, portalUrls, type Identity } from "./api.ts";
import { Composer } from "./components/Composer.tsx";
import { Icon } from "./components/Icon.tsx";
import { PatientBar } from "./components/PatientBar.tsx";
import { Settings, type SettingsValue } from "./components/Settings.tsx";
import { SignIn } from "./components/SignIn.tsx";
import { TurnView } from "./components/TurnView.tsx";
import { alertsOf, settingsFromConversation, type Turn } from "./conversation.ts";
import { loadConversation, useConversation } from "./useConversation.ts";

/** Spoken once per change of state. Failures are announced by their own alert, so they are silent here. */
function announcement(turn?: Turn): string {
  if (turn?.status === "waiting") return "MedSwin is working on your question.";
  if (turn?.status === "streaming") return "The answer is being written.";
  if (turn?.status === "stopped") return "Stop requested. The answer is incomplete.";
  if (turn?.status !== "done") return "";
  const kind = turn.response && describeAnswer(turn.response).kind;
  if (kind === "failed") return "";
  if (kind === "withheld") return "MedSwin did not give an answer. The reason is shown.";
  return "The answer is ready.";
}

/** Whether the element with this id is on screen. */
function useOnScreen(id: string | undefined): boolean {
  const [visible, setVisible] = useState(true);
  useEffect(() => {
    setVisible(true);
    const element = id ? document.getElementById(id) : null;
    if (!element) return;
    const observer = new IntersectionObserver(([entry]) => setVisible(entry.isIntersecting));
    observer.observe(element);
    return () => observer.disconnect();
  }, [id]);
  return visible;
}

export function App() {
  const [signedIn, setSignedIn] = useState<Identity | null>(currentSignIn);
  const [needsSignIn, setNeedsSignIn] = useState(false);
  const [settings, setSettings] = useState<SettingsValue>(() => settingsFromConversation(loadConversation()));
  const [draft, setDraft] = useState("");
  const input = useRef<HTMLTextAreaElement>(null);

  // Signed in, the token decides who is asking; the free-text fields are for a local, auth-off install.
  const who = { userId: signedIn?.userId ?? settings.userId, orgId: signedIn?.orgId ?? settings.orgId };
  const { conversation, active, ask, stop, setPatient, reset, clear } = useConversation(who, () => {
    setSignedIn(null);
    setNeedsSignIn(true);
  });
  const { turns } = conversation;
  const last = turns.at(-1);
  const lastId = last && `turn-${last.id}`;
  const lastVisible = useOnScreen(lastId);
  const alerts = last ? alertsOf(last) : [];
  const portals = portalUrls();

  // A new question goes to the top of the view, where its medication alerts will appear. After that
  // the page never scrolls by itself: the answer grows downwards and the reader keeps their place.
  useEffect(() => {
    if (lastId) document.getElementById(lastId)?.scrollIntoView({ block: "start" });
  }, [lastId]);

  function send() {
    const question = draft.trim();
    if (!question || active) return;
    setDraft("");
    void ask(question, settings);
  }

  function changeIdentity(identity: Identity | null) {
    if (!identity) {
      // Signed out: the next person at this screen must not see the last answer or its chart passages.
      clear();
      setDraft("");
    } else if (turns.some((t) => t.error?.kind !== "sign_in" && (t.userId !== identity.userId || t.orgId !== identity.orgId))) {
      // Someone else's conversation: it is neither theirs to read nor theirs to continue.
      clear();
    }
    setSignedIn(identity);
    setNeedsSignIn(false);
  }

  return (
    <div
      className="shell"
      onKeyDown={(e) => {
        // Esc inside an open panel closes the panel; it must not also stop the answer.
        const inPanel = (e.target as HTMLElement).closest?.("[popover]");
        if (e.key === "Escape" && active && !inPanel && !e.nativeEvent.isComposing) stop();
      }}
    >
      <header className="top">
        <h1>
          <Icon name="logo" size={30} />
          MedSwin
        </h1>
        <Settings
          value={{ ...settings, ...who }}
          onChange={(change) => setSettings((now) => ({ ...now, ...change }))}
          busy={Boolean(active)}
          signedIn={Boolean(signedIn)}
          started={turns.length > 0}
        />
        <button
          type="button"
          className="icon-button quiet"
          aria-label="New conversation"
          data-tip="New conversation"
          disabled={!turns.length}
          onClick={() => {
            reset();
            setDraft("");
            input.current?.focus();
          }}
        >
          <Icon name="newChat" />
        </button>
        <SignIn identity={signedIn} prompt={needsSignIn} onChange={changeIdentity} />
        <nav aria-label="For operators">
          <a className="icon-button quiet" href={portals.dashboard} aria-label="Ops dashboard" data-tip="Ops dashboard">
            <Icon name="gauge" />
          </a>
          <a className="icon-button quiet" href={portals.docs} aria-label="API reference" data-tip="API reference">
            <Icon name="code" />
          </a>
        </nav>
      </header>

      <PatientBar
        patientId={conversation.patientId}
        started={turns.length > 0}
        onChange={(id) => {
          // A half-written question may name the last patient's details.
          if (turns.length && id.trim() !== conversation.patientId) {
            setDraft("");
            input.current?.focus();
          }
          setPatient(id);
        }}
      />
      <main aria-label="Conversation">
        {turns.length ? (
          turns.map((turn, i) => {
            const latest = turn === last && !active;
            return (
              <TurnView
                key={turn.id}
                turn={turn}
                number={i + 1}
                onAgain={latest ? () => void ask(turn.question, { pipeline: turn.pipeline, topK: turn.topK, replaces: turn.id }) : undefined}
                onEdit={
                  latest
                    ? () => {
                        setDraft(turn.question);
                        input.current?.focus();
                      }
                    : undefined
                }
              />
            );
          })
        ) : (
          <div className="empty">
            <p>
              Ask a clinical question. MedSwin answers from retrieved evidence, shows the passages it used, and says
              when the evidence is not enough.
            </p>
            <ul className="promises">
              <li>
                <Icon name="quote" />
                Each cited statement links to its passage
              </li>
              <li>
                <Icon name="pill" />
                Fixed medication and allergy rules run on patient questions
              </li>
              <li>
                <Icon name="shieldOff" />
                No answer when the evidence does not support one
              </li>
            </ul>
            <p className="meta">
              It supports a clinician's judgement and does not replace it. Answers can take a few minutes on a local model.
            </p>
          </div>
        )}
      </main>

      <p className="sr-only" role="status">
        {announcement(last)}
      </p>

      <div className="dock">
        {last && alerts.length ? (
          <button
            type="button"
            className="alert-strip"
            onClick={() => {
              const target = document.getElementById(`${lastId}-alerts`) || document.getElementById(lastId!);
              target?.scrollIntoView({ block: "center" });
              target?.focus({ preventScroll: true });
            }}
          >
            <Icon name="alert" />
            {alerts.length} medication alert{alerts.length === 1 ? "" : "s"}
            <span className="sr-only"> on the latest answer: view</span>
            <Icon name="chevron" size={16} />
          </button>
        ) : null}
        {last && !lastVisible ? (
          <button
            type="button"
            className="icon-button secondary jump"
            aria-label="Go to the latest answer"
            data-tip="Latest answer"
            onClick={() => document.getElementById(lastId!)?.scrollIntoView({ block: "start" })}
          >
            <Icon name="arrowDown" />
          </button>
        ) : null}
        <Composer
          draft={draft}
          onDraft={setDraft}
          onSend={send}
          onStop={stop}
          running={Boolean(active)}
          followUp={turns.length > 0}
          compare={settings.pipeline === "all"}
          input={input}
        />
      </div>

    </div>
  );
}
