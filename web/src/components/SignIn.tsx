import { useEffect, useRef, useState } from "react";
import { saveToken, tokenIdentity, type Identity } from "../api.ts";
import { Icon } from "./Icon.tsx";

/** UI audit F9: sign in with the access token the organisation issued; the token names the user. */
export function SignIn({ identity, onChange, prompt }: { identity: Identity | null; onChange: (i: Identity | null) => void; prompt: boolean }) {
  const [token, setToken] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const panel = useRef<HTMLDivElement>(null);
  const field = useRef<HTMLInputElement>(null);

  // The server asked for a sign-in: open the form without waiting to be asked again.
  useEffect(() => {
    if (prompt && !identity) panel.current?.showPopover?.();
  }, [prompt, identity]);

  if (identity) {
    return (
      <p className="signed-in">
        <Icon name="user" />
        <span className="meta">
          <span className="sr-only">Signed in as </span>
          <strong>{identity.userId}</strong> ({identity.orgId})
        </span>
        <button
          type="button"
          className="icon-button quiet"
          aria-label="Sign out"
          data-tip="Sign out"
          onClick={() => {
            saveToken(null);
            onChange(null);
          }}
        >
          <Icon name="signOut" />
        </button>
      </p>
    );
  }

  function signIn() {
    const found = tokenIdentity(token.trim());
    if (!found) return setProblem("That is not an access token with a user and an organisation.");
    if (found.expires && found.expires * 1000 <= Date.now()) return setProblem("That token has expired.");
    saveToken(token.trim());
    setToken("");
    setProblem(null);
    onChange(found);
  }

  return (
    <>
      <button type="button" className="icon-button quiet" popoverTarget="sign-in-panel" aria-label="Sign in with an access token" data-tip="Sign in">
        <Icon name="key" />
      </button>
      <div
        id="sign-in-panel"
        ref={panel}
        className="panel"
        popover="auto"
        role="dialog"
        aria-label="Sign in with an access token"
        // A panel that opens takes the focus to its first field, so a keyboard user does not have to Tab to it.
        onToggle={(e) => {
          if ((e as unknown as { newState?: string }).newState === "open") field.current?.focus();
        }}
      >
        <form
          onSubmit={(e) => {
            e.preventDefault();
            signIn();
          }}
        >
          <label htmlFor="token">Access token</label>
          <input ref={field} id="token" type="password" autoComplete="off" value={token} onChange={(e) => setToken(e.target.value)} />
          <div className="actions">
            <button type="submit" className="secondary" disabled={!token.trim()}>
              <Icon name="key" />
              Sign in
            </button>
          </div>
          <p className="meta">Kept for this browser tab only.</p>
          {problem ? (
            <p className="error" role="alert">
              {problem}
            </p>
          ) : null}
        </form>
      </div>
    </>
  );
}
