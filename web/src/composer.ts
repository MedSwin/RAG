// The rules behind the question box: when Escape stops an answer, and what the hint under the box says.

/**
 * Escape stops a running answer only when it is pressed in the question box or on the Stop button,
 * and no panel is open. Escape elsewhere (Settings, Sign in, the page) must not stop the answer.
 */
export function escapeStopsAnswer({ fromComposer, panelOpen }: { fromComposer: boolean; panelOpen: boolean }): boolean {
  return fromComposer && !panelOpen;
}

/** The hint must be true for the state the page is in. While an answer runs, Enter does not send. */
export function composerHint(running: boolean): string {
  return running
    ? "Wait for this answer, or press Stop. Esc stops it from this box or the Stop button."
    : "Enter sends. Shift + Enter adds a line.";
}
