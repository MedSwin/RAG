// The conversation as a state machine; the contract is docs/clinician-chat-states.json.
//
// Every network event names the turn it belongs to. An event for a turn that is gone (new
// conversation, other patient, signed out) or already over (stopped, failed) changes nothing, so a
// late answer can never appear under a newer question or another patient.

import { answerText, describeAnswer, partialView } from "./answer.ts";
import type { ChatResponse, CompareResponse, ErrorKind, Passage, Pipeline } from "./types.ts";

export type TurnError = { kind: ErrorKind; message: string; retryable: boolean; retryAt?: number };

export type Turn = {
  id: number;
  question: string;
  patientId: string;
  pipeline: Pipeline;
  topK: number;
  // Who asked, so feedback on the answer is sent as the same person.
  userId: string;
  orgId: string;
  startedAt: number;
  sentSessionId?: string;
  /** Server run that can be reattached after a reload. */
  runId?: string;
  status: "waiting" | "streaming" | "done" | "stopped" | "failed";
  stage?: string;
  stageMessage?: string;
  /** Stop was asked for and the server did not say the run had ended. */
  stopUnconfirmed?: boolean;
  /** The page reloaded while this answer was running, so it stopped without anyone pressing Stop. */
  interrupted?: boolean;
  /** Chart-derived text was left out of the browser store, so this answer must be asked again to be seen. */
  chartNotKept?: boolean;
  /** Checked answer text received before the final record. */
  partial: string[];
  response?: ChatResponse;
  compare?: CompareResponse;
  error?: TurnError;
  /** The final answer dropped or reworded a sentence the clinician may already have read. */
  revised: boolean;
  /** The server could not continue the session, so this answer did not see the earlier questions. */
  contextLost: boolean;
};

export type Conversation = { patientId: string; sessionId?: string; turns: Turn[] };

export type Action =
  | { type: "patient"; patientId: string }
  | { type: "reset" }
  | { type: "clear" }
  | ({ type: "ask"; replaces?: number } & Pick<Turn, "id" | "question" | "pipeline" | "topK" | "userId" | "orgId" | "startedAt"> & { runId?: string })
  | { type: "status"; id: number; stage: string; message: string }
  | { type: "delta"; id: number; text: string; restart?: boolean }
  | { type: "final"; id: number; response: ChatResponse }
  | { type: "compared"; id: number; compare: CompareResponse }
  | { type: "stop"; id: number }
  | { type: "stopUnconfirmed"; id: number }
  | { type: "fail"; id: number; error: TurnError }
  | { type: "expire"; id: number; message: string };

export const emptyConversation = (patientId = ""): Conversation => ({ patientId, sessionId: undefined, turns: [] });

export const DEFAULT_SETTINGS = { pipeline: "full" as Pipeline, topK: 5, orgId: "demo-org", userId: "clinician-1" };

const PIPELINES = new Set<Pipeline>(["full", "two-stage", "naive", "all"]);

/** Settings the next question must keep after a reload of this conversation. */
export function settingsFromConversation(state: Conversation) {
  const last = state.turns.at(-1);
  if (!last) return { ...DEFAULT_SETTINGS };
  return {
    pipeline: PIPELINES.has(last.pipeline) ? last.pipeline : DEFAULT_SETTINGS.pipeline,
    topK: Number.isFinite(last.topK) && last.topK > 0 ? last.topK : DEFAULT_SETTINGS.topK,
    orgId: typeof last.orgId === "string" && last.orgId.trim() ? last.orgId : DEFAULT_SETTINGS.orgId,
    userId: typeof last.userId === "string" && last.userId.trim() ? last.userId : DEFAULT_SETTINGS.userId,
  };
}

const KEPT_STATUSES = new Set(["done", "stopped", "failed"]);

function keptTurn(turn: Turn): Turn | null {
  if (!turn) return null;
  if (KEPT_STATUSES.has(turn.status)) return turn;
  // Reload already cancelled the server work. Keep the question as a stopped incomplete answer.
  if (turn.status === "waiting" || turn.status === "streaming") {
    // A numbered run is still on the server, so reload can reattach. Without one, reload cancelled the work.
    if (turn.runId) return turn;
    return { ...turn, status: "stopped", stage: undefined, stageMessage: undefined, interrupted: true };
  }
  return null;
}

/** Chart text stays in memory only; the browser store gets everything else needed after a reload. */
export const CHART_NOT_KEPT = "Chart text was removed from this saved answer. Ask again to see it in full.";
/** Put where a chart-derived sentence was, so the saved answer shows that something was removed. */
export const CHART_TEXT_REMOVED = "[Chart text removed: not kept in this browser]";
const CHART_TEXT_KEYS = ["text", "snippet", "content"];
const withoutChartText = (_key: string, value: unknown) => {
  const item = value as Record<string, unknown> | null;
  if (!item || typeof item !== "object" || String(item.source_type).toUpperCase() !== "EMR") return value;
  return Object.fromEntries(Object.entries(item).map(([key, held]) => [key, CHART_TEXT_KEYS.includes(key) && typeof held === "string" ? CHART_NOT_KEPT : held]));
};

const passagesOf = (response?: ChatResponse): Passage[] => response?.evidence_bundle?.passages || [];
const isChart = (p: Passage) => String(p.source_type).toUpperCase() === "EMR";

/** Whether this answer carries chart text: chart passages, or sentences the claim check tied to them. */
function usedChart(response?: ChatResponse): boolean {
  if (!response) return false;
  const chart = new Set(passagesOf(response).filter(isChart).map((p) => p.chunk_id));
  const support = response.answer_artifact?.sentence_support || [];
  return chart.size > 0 || support.some((s) => chart.has(s.chunk_id)) || (response.medication_safety?.chart_passages ?? 0) > 0;
}

const CHART_QUOTE_KEYS = [...CHART_TEXT_KEYS, "sentence", "claim", "quote"];

/**
 * Copies of chart text held outside the passages: entries that point at a chart passage, the chart's
 * medication and allergy lists, and the wording of removed sentences (their reason stays).
 */
function withoutChartCopies(value: unknown, chart: Set<string>): unknown {
  if (Array.isArray(value)) return value.map((item) => withoutChartCopies(item, chart));
  if (!value || typeof value !== "object") return value;
  const item = value as Record<string, unknown>;
  const fromChart = chart.has(String(item.chunk_id));
  return Object.fromEntries(
    Object.entries(item).map(([key, held]) => {
      if (fromChart && CHART_QUOTE_KEYS.includes(key) && typeof held === "string") return [key, CHART_NOT_KEPT];
      if (key === "medication_safety" && held && typeof held === "object") {
        const { current: _current, proposed: _proposed, allergies: _allergies, ...kept } = held as Record<string, unknown>;
        return [key, kept];
      }
      if (key === "unsupported_claims" && Array.isArray(held)) return [key, held.map((c) => ({ field: c?.field, reason: c?.reason }))];
      return [key, withoutChartCopies(held, chart)];
    }),
  );
}

/** The answer with every sentence tied to a chart passage replaced by a marker. Guideline sentences are untouched. */
function scrubChartText(response: ChatResponse): ChatResponse {
  const chart = new Set(passagesOf(response).filter(isChart).map((p) => p.chunk_id));
  const support = response.answer_artifact?.sentence_support || [];
  const chartSentences = support.filter((s) => chart.has(s.chunk_id) && s.sentence).map((s) => s.sentence);
  const blank = (text: string) => chartSentences.reduce((rest, sentence) => rest.split(sentence).join(CHART_TEXT_REMOVED), text);
  const copy = withoutChartCopies(response, chart) as ChatResponse;
  const artifact = copy.answer_artifact;
  return {
    ...copy,
    answer: blank(response.answer || ""),
    answer_artifact: artifact
      ? {
          ...artifact,
          rendered_text: artifact.rendered_text === undefined ? undefined : blank(artifact.rendered_text),
          sentence_support: support.filter((s) => !chart.has(s.chunk_id)),
        }
      : artifact,
  };
}

/**
 * Before the browser store is written, chart-derived text is blanked. Guideline text stays, so a reload
 * still shows the answer. Streamed sentences cannot be matched to chart passages before the final record,
 * so an unfinished chart turn keeps none of them.
 */
function withoutChartAnswers(turn: Turn): Turn {
  const results = Object.values(turn.compare?.results || {});
  const responses = [turn.response, ...results].filter((r): r is ChatResponse => Boolean(r));
  if (!responses.some(usedChart)) {
    return turn.patientId && !responses.length && turn.partial.length ? { ...turn, partial: [], chartNotKept: true } : turn;
  }
  const compare = turn.compare && {
    ...turn.compare,
    results: Object.fromEntries(Object.entries(turn.compare.results || {}).map(([key, r]) => [key, scrubChartText(r)])),
  };
  return {
    ...turn,
    response: turn.response && scrubChartText(turn.response),
    compare,
    partial: [],
    revised: false,
    chartNotKept: true,
  };
}

export function saveConversation(state: Conversation): string {
  return JSON.stringify(
    {
      patientId: state.patientId,
      sessionId: state.sessionId,
      turns: state.turns.map(keptTurn).filter((turn): turn is Turn => turn !== null).map(withoutChartAnswers),
    },
    withoutChartText,
  );
}

export function restoreConversation(raw: string): Conversation {
  try {
    const parsed = JSON.parse(raw) as Conversation;
    if (!parsed || typeof parsed !== "object" || !Array.isArray(parsed.turns)) return emptyConversation();
    const turns = parsed.turns.map(keptTurn).filter((turn): turn is Turn => turn !== null);
    return {
      patientId: typeof parsed.patientId === "string" ? parsed.patientId : "",
      sessionId: typeof parsed.sessionId === "string" ? parsed.sessionId : undefined,
      turns,
    };
  } catch {
    return emptyConversation();
  }
}

/** A conversation read under a sign-in is only for that person while the sign-in lasts. */
export function restoreForSignIn(raw: string, signedInBefore: boolean, signIn: { userId: string; orgId: string } | null): Conversation {
  const restored = restoreConversation(raw);
  if (!signedInBefore) return restored;
  const theirs = signIn && restored.turns.every((turn) => turn.userId === signIn.userId && turn.orgId === signIn.orgId);
  return theirs ? restored : emptyConversation();
}

const isActive = (turn: Turn) => turn.status === "waiting" || turn.status === "streaming";

export const activeTurn = (state: Conversation) => state.turns.find(isActive);

/** Every medication alert on a turn, whether it is still being written, finished or a comparison. */
export function alertsOf(turn: Turn): string[] {
  if (turn.compare) return [...new Set(Object.values(turn.compare.results || {}).flatMap((r) => describeAnswer(r).alerts))];
  return turn.response ? describeAnswer(turn.response).alerts : partialView(turn.partial).alerts;
}

const squash = (text: string) => text.replace(/\s+/g, " ").trim();

export function reduce(state: Conversation, action: Action): Conversation {
  switch (action.type) {
    case "patient": {
      const patientId = action.patientId.trim();
      return patientId === state.patientId ? state : emptyConversation(patientId);
    }
    case "reset":
      return emptyConversation(state.patientId);
    case "clear":
      return emptyConversation();
    case "ask": {
      if (activeTurn(state)) return state;
      const { type: _type, replaces, ...asked } = action;
      const turn: Turn = {
        ...asked,
        patientId: state.patientId,
        // A comparison runs three pipelines side by side; it stands alone and does not join the session.
        sentSessionId: asked.pipeline === "all" ? undefined : state.sessionId,
        status: "waiting",
        partial: [],
        revised: false,
        contextLost: false,
      };
      const kept = state.turns.filter((t) => !(t.id === replaces && t.status === "failed" && !t.partial.length));
      return { ...state, turns: [...kept, turn] };
    }
    default:
      return onTurn(state, action);
  }
}

type TurnAction = Exclude<Action, { type: "patient" | "reset" | "clear" | "ask" }>;

function onTurn(state: Conversation, action: TurnAction): Conversation {
  const turn = state.turns.find((t) => t.id === action.id);
  // The reply to a cancel arrives after the turn has stopped, so it is handled before the check below.
  if (action.type === "stopUnconfirmed") {
    return { ...state, turns: state.turns.map((t) => (t.id === action.id && t.status === "stopped" ? { ...t, stopUnconfirmed: true } : t)) };
  }
  if (!turn || !isActive(turn)) return state;
  const update = (change: Partial<Turn>, rest: Partial<Conversation> = {}): Conversation => ({
    ...state,
    ...rest,
    turns: state.turns.map((t) => (t === turn ? { ...t, ...change } : t)),
  });
  switch (action.type) {
    case "status":
      return update({ stage: action.stage, stageMessage: action.message });
    case "delta":
      return action.text ? update({ status: "streaming", partial: action.restart ? [action.text] : [...turn.partial, action.text] }) : state;
    case "final": {
      const session = action.response.session_id || undefined;
      const final = squash(answerText(action.response));
      return update(
        {
          status: "done",
          response: action.response,
          chartNotKept: false,
          revised: turn.partial.some((sentence) => !final.includes(squash(sentence))),
          contextLost: Boolean(turn.sentSessionId && session && session !== turn.sentSessionId),
        },
        { sessionId: session || state.sessionId },
      );
    }
    case "compared":
      return update({ status: "done", compare: action.compare });
    case "stop":
      return update({ status: "stopped" });
    case "fail":
      return update({ status: "failed", error: action.error });
    case "expire":
      // Whoever signs in next must not find the last person's answers, so only the question stays.
      return {
        ...emptyConversation(state.patientId),
        turns: [{ ...turn, status: "failed", partial: [], sentSessionId: undefined, error: { kind: "sign_in", message: action.message, retryable: true } }],
      };
  }
}
