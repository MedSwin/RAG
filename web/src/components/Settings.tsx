import { PIPELINE_NAMES } from "../answer.ts";
import type { Pipeline } from "../types.ts";
import { Icon, type IconName } from "./Icon.tsx";

export type SettingsValue = { pipeline: Pipeline; topK: number; orgId: string; userId: string };

const CHOICES: [Pipeline, IconName, string][] = [
  ["full", "layers", "Every check, including specialist review. The default."],
  ["two-stage", "filter", "Evidence checks without specialist review."],
  ["naive", "bolt", "No evidence check. For comparison, not for care decisions."],
  ["all", "compare", "Runs all three on one question. Does not join the conversation."],
];

type Props = {
  value: SettingsValue;
  onChange: (change: Partial<SettingsValue>) => void;
  busy: boolean;
  /** Signed in: the token decides who is asking. */
  signedIn: boolean;
  /** The conversation belongs to whoever started it. */
  started: boolean;
};

/** The pipeline in use stays named in the header; the choices open beside it. */
export function Settings({ value, onChange, busy, signedIn, started }: Props) {
  const locked = signedIn || started;
  const icon = CHOICES.find(([id]) => id === value.pipeline)?.[1] || "layers";
  return (
    <>
      <button type="button" className="secondary mode" popoverTarget="settings-panel" aria-label={`Settings: ${PIPELINE_NAMES[value.pipeline]}`}>
        <Icon name={icon} />
        <span>{PIPELINE_NAMES[value.pipeline]}</span>
      </button>
      <div id="settings-panel" className="panel" popover="auto" role="dialog" aria-label="Settings">
        <fieldset disabled={busy}>
          <legend>Pipeline</legend>
          {CHOICES.map(([id, choiceIcon, about]) => (
            <label key={id} className="choice">
              <input type="radio" name="pipeline" value={id} checked={value.pipeline === id} onChange={() => onChange({ pipeline: id })} />
              <Icon name={choiceIcon} />
              <span>
                {PIPELINE_NAMES[id]}
                <span className="meta">{about}</span>
              </span>
            </label>
          ))}
        </fieldset>
        {value.pipeline === "naive" ? (
          <>
            <label htmlFor="topk">Passages to retrieve (top-K)</label>
            <input
              id="topk"
              type="number"
              min={1}
              max={20}
              disabled={busy}
              value={value.topK}
              onChange={(e) => onChange({ topK: Math.min(20, Math.max(1, Math.round(Number(e.target.value)) || 5)) })}
            />
          </>
        ) : null}
        <label htmlFor="org">Organisation</label>
        <input id="org" value={value.orgId} readOnly={locked} aria-describedby="identity-hint" onChange={(e) => onChange({ orgId: e.target.value })} />
        <label htmlFor="user">User</label>
        <input id="user" value={value.userId} readOnly={locked} aria-describedby="identity-hint" onChange={(e) => onChange({ userId: e.target.value })} />
        <p id="identity-hint" className="meta">
          {signedIn ? "Set by your access token." : started ? "Start a new conversation to change these." : "Used when sign-in is turned off on this server."}
        </p>
      </div>
    </>
  );
}
