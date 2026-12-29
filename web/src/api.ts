import { readEvents } from "./stream.ts";
import type { ChatResponse, CompareResponse, ErrorKind, SinglePipeline } from "./types.ts";

// `env` is absent when the tests load this file outside Vite.
const API_BASE = import.meta.env?.VITE_API_BASE || "/api/v1";

export type ChatPayload = {
  query: string;
  user_id: string;
  org_id: string;
  session_id?: string;
  patient_id?: string;
  run_id?: string;
  constraints?: Record<string, unknown>;
  top_k?: number;
};

// UI audit F9: with authentication on, every request carries the clinician's bearer token. It is
// kept for this browser tab only (sessionStorage) and its claims name the user and organisation.
const TOKEN_KEY = "medswin-token";
// Outlives the token, so a reload after expiry knows the saved conversation was read under a sign-in.
export const SIGNED_IN_KEY = "medswin-signed-in";

export type Identity = { userId: string; orgId: string; expires?: number };

/** Thrown for a 401, so the page can ask the clinician to sign in. */
export class SignInRequired extends Error {}

/** Any other failed request, in words that can be shown, with what the clinician can do about it. */
export class ApiError extends Error {
  kind: ErrorKind;
  retryable: boolean;
  /** Seconds the server asked the client to wait. */
  retryAfter?: number;

  constructor(message: string, kind: ErrorKind, retryable: boolean, retryAfter?: number) {
    super(message);
    this.kind = kind;
    this.retryable = retryable;
    this.retryAfter = retryAfter;
  }
}

export function savedToken(): string | null {
  try {
    return sessionStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export function saveToken(token: string | null) {
  if (token) {
    sessionStorage.setItem(TOKEN_KEY, token);
    sessionStorage.setItem(SIGNED_IN_KEY, "1");
  } else sessionStorage.removeItem(TOKEN_KEY);
}

/** Read the claims to show who is signed in. The server verifies the signature; this does not. */
export function tokenIdentity(token: string): Identity | null {
  try {
    const part = token.split(".")[1].replace(/-/g, "+").replace(/_/g, "/");
    const claims = JSON.parse(atob(part + "=".repeat((4 - (part.length % 4)) % 4)));
    const org = claims.org_id ?? claims.org;
    if (!claims.sub || !org) return null;
    return { userId: String(claims.sub), orgId: String(org), expires: typeof claims.exp === "number" ? claims.exp : undefined };
  } catch {
    return null;
  }
}

/** The saved sign-in, dropped if it is unreadable or has expired. */
export function currentSignIn(): Identity | null {
  const token = savedToken();
  const identity = token ? tokenIdentity(token) : null;
  if (token && (!identity || (identity.expires && identity.expires * 1000 <= Date.now()))) {
    saveToken(null);
    return null;
  }
  return identity;
}

function headers(extra: Record<string, string> = {}): Record<string, string> {
  const token = savedToken();
  return token ? { ...extra, Authorization: `Bearer ${token}` } : extra;
}

const ANSWER_FAILED = "MedSwin could not answer (HTTP {status}). Your question is kept; try again.";

function send(path: string, payload: object, signal?: AbortSignal, extra: Record<string, string> = {}): Promise<Response> {
  return fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: headers({ "Content-Type": "application/json", ...extra }),
    body: JSON.stringify(payload),
    signal,
  }).catch((err) => {
    if (signal?.aborted) throw err;
    throw new ApiError("Could not reach MedSwin. Check your connection, then try again.", "offline", true);
  });
}

async function checked(res: Response, failed = ANSWER_FAILED): Promise<Response> {
  if (res.ok) return res;
  let detail: unknown;
  try {
    const body = await res.clone().json();
    detail = body?.detail ?? body?.error?.message ?? body?.message;
  } catch {
    /* not JSON: HTML from a proxy, or empty */
  }
  // Errors carry a request ID (x-request-id) so a reported problem can be found in the server log.
  const id = res.headers.get("x-request-id");
  const wait = Number(res.headers.get("Retry-After"));
  throw failure(res.status, detail, { failed, reference: id ? ` Reference: ${id.slice(0, 12)}.` : "", retryAfter: wait > 0 ? wait : undefined });
}

type FailureOptions = { failed?: string; reference?: string; retryable?: boolean; retryAfter?: number };

function failure(status: number, detail: unknown, { failed = ANSWER_FAILED, reference = "", retryable, retryAfter }: FailureOptions): Error {
  const message = plainError(status, detail, failed) + reference;
  if (status === 401) return new SignInRequired(message);
  return new ApiError(message, status === 429 ? "rate_limited" : "error", retryable ?? (status >= 500 || status === 429 || status === 408), retryAfter);
}

/** A plain sentence for a failed request: never raw HTML or a JSON dump. */
function plainError(status: number, raw: unknown, failed: string): string {
  const detail = typeof raw === "string" ? raw : Array.isArray(raw) ? "The request was not valid. Check the question and patient ID." : "";
  if (status === 401) return "You need to sign in: no access token was sent, or it has expired or been revoked.";
  if (status === 403) return detail || "You are not allowed to make this request.";
  if (status >= 500 || !detail) return failed.replace("{status}", String(status));
  return detail.slice(0, 300);
}

function chatBody({ top_k, ...rest }: ChatPayload) {
  return top_k ? { ...rest, constraints: { ...(rest.constraints || {}), top_k } } : rest;
}

export type StreamHandlers = {
  onStatus: (stage: string, message: string) => void;
  onDelta: (text: string) => void;
};

/**
 * Ask one pipeline. Progress goes to `handlers`; the returned response is the authoritative answer.
 * Aborting the signal closes the connection, and the server then cancels the request's model work.
 */
export async function askPipeline(pipeline: SinglePipeline, payload: ChatPayload, handlers: StreamHandlers, signal?: AbortSignal): Promise<ChatResponse> {
  const body = chatBody(payload);
  const res = await send(
    `/pipelines/${pipeline}/chat/stream`,
    body,
    signal,
    body.run_id ? { "X-Medswin-Run": body.run_id } : {},
  );
  // A server without the stream route: ask the ordinary route, which answers in one piece.
  if (res.status === 404 || res.status === 405) return (await checked(await send(`/pipelines/${pipeline}/chat`, body, signal))).json();
  await checked(res);

  const unfinished = "The connection ended before the answer was finished. Your question is kept; try again.";
  let final: ChatResponse | undefined;
  let failed: Error | undefined;
  try {
    if (res.body)
      await readEvents(res.body, ({ event, data }) => {
        let value: any;
        try {
          value = JSON.parse(data);
        } catch {
          // An unreadable progress event loses nothing: the final event repeats the whole answer.
          if (event === "final" || event === "error") failed = new ApiError(unfinished, "error", true);
          return Boolean(failed);
        }
        if (event === "status") handlers.onStatus(String(value?.stage || ""), String(value?.message || ""));
        else if (event === "delta") handlers.onDelta(String(value?.text || ""));
        else if (event === "final") final = value;
        else if (event === "error") failed = failure(Number(value?.status) || 500, value?.detail, { retryable: value?.retryable !== false });
        return Boolean(final || failed);
      });
  } catch (err) {
    if (signal?.aborted) throw err;
    throw new ApiError(unfinished, "offline", true);
  }
  if (failed) throw failed;
  if (!final) throw new ApiError(unfinished, "error", true);
  return final;
}

export async function resumeRun(
  pipeline: SinglePipeline,
  runId: string,
  who: { user_id: string; org_id: string },
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<ChatResponse> {
  const query = new URLSearchParams({ user_id: who.user_id, org_id: who.org_id });
  const res = await fetch(`${API_BASE}/pipelines/${pipeline}/chat/runs/${encodeURIComponent(runId)}?${query}`, {
    headers: headers(),
    signal,
  }).catch((err) => {
    if (signal?.aborted) throw err;
    throw new ApiError("Could not reach MedSwin. Check your connection, then try again.", "offline", true);
  });
  await checked(res);
  const unfinished = "The connection ended before the answer was finished. Your question is kept; try again.";
  let final: ChatResponse | undefined;
  let failed: Error | undefined;
  try {
    if (res.body)
      await readEvents(res.body, ({ event, data }) => {
        let value: any;
        try {
          value = JSON.parse(data);
        } catch {
          if (event === "final" || event === "error") failed = new ApiError(unfinished, "error", true);
          return Boolean(failed);
        }
        if (event === "status") handlers.onStatus(String(value?.stage || ""), String(value?.message || ""));
        else if (event === "delta") handlers.onDelta(String(value?.text || ""));
        else if (event === "final") final = value;
        else if (event === "error") failed = failure(Number(value?.status) || 500, value?.detail, { retryable: value?.retryable !== false });
        return Boolean(final || failed);
      });
  } catch (err) {
    if (signal?.aborted) throw err;
    throw new ApiError(unfinished, "offline", true);
  }
  if (failed) throw failed;
  if (!final) throw new ApiError(unfinished, "error", true);
  return final;
}

export async function cancelRun(pipeline: SinglePipeline, runId: string, who: { user_id: string; org_id: string }) {
  return (await checked(await send(`/pipelines/${pipeline}/chat/runs/${encodeURIComponent(runId)}/cancel`, who))).json();
}

export async function comparePipelines(payload: ChatPayload, signal?: AbortSignal): Promise<CompareResponse> {
  return (await checked(await send("/pipelines/compare", chatBody(payload), signal))).json();
}

export type FeedbackPayload = {
  user_id: string;
  org_id: string;
  outcome: "accepted" | "overridden";
  reason_code?: string;
  comment?: string;
  outcome_timestamp: string;
};

/** UI audit F10: record the clinician's agreement or override for one answer. */
export async function sendFeedback(traceId: string, payload: FeedbackPayload) {
  const res = await send(`/pipelines/traces/${encodeURIComponent(traceId)}/feedback`, payload);
  return (await checked(res, "Your feedback was not recorded (HTTP {status}). Try again.")).json();
}

export async function getTrace(traceId: string, orgId: string): Promise<unknown> {
  const query = new URLSearchParams({ org_id: orgId, include_details: "true" });
  const res = await fetch(`${API_BASE}/pipelines/traces/${encodeURIComponent(traceId)}?${query}`, {
    headers: headers(),
    signal: AbortSignal.timeout(15000),
  });
  if (!res.ok) throw new Error(`Trace fetch failed (${res.status})`);
  return res.json();
}

export function portalUrls() {
  const origin = window.location.origin;
  return { dashboard: `${origin}/api/v1/dashboard/`, docs: `${origin}/docs` };
}
