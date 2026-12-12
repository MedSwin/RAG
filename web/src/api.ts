const API_BASE = import.meta.env.VITE_API_BASE || "/api/v1";

export type Pipeline = "full" | "naive" | "two-stage" | "all";

export type ChatPayload = {
  query: string;
  user_id: string;
  org_id: string;
  session_id?: string;
  patient_id?: string;
  constraints?: Record<string, unknown>;
  top_k?: number;
};

// UI audit F9: with authentication on, every request carries the clinician's bearer token. It is
// kept for this browser tab only (sessionStorage) and its claims name the user and organisation.
const TOKEN_KEY = "medswin-token";

export type Identity = { userId: string; orgId: string; expires?: number };

/** Thrown for a 401, so the page can ask the clinician to sign in. */
export class SignInRequired extends Error {}

export function savedToken(): string | null {
  try {
    return sessionStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export function saveToken(token: string | null) {
  if (token) sessionStorage.setItem(TOKEN_KEY, token);
  else sessionStorage.removeItem(TOKEN_KEY);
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

function headers(extra: Record<string, string> = {}): Record<string, string> {
  const token = savedToken();
  return token ? { ...extra, Authorization: `Bearer ${token}` } : extra;
}

const ANSWER_FAILED = "MedSwin could not answer (HTTP {status}). Your question is kept; try again.";

async function post(path: string, payload: ChatPayload | FeedbackPayload, signal?: AbortSignal, failed = ANSWER_FAILED) {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: headers({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
    signal,
  });
  if (res.status === 401) throw new SignInRequired(await errorMessage(res, failed));
  if (!res.ok) throw new Error(await errorMessage(res, failed));
  return res.json();
}

/** A plain sentence for a failed request: never raw HTML or a JSON dump. */
async function errorMessage(res: Response, failed = ANSWER_FAILED): Promise<string> {
  const text = await plainError(res, failed);
  // Errors carry a request ID (x-request-id) so a reported problem can be found in the server log.
  const id = res.headers.get("x-request-id");
  return id ? `${text} Reference: ${id.slice(0, 12)}.` : text;
}

async function plainError(res: Response, failed: string): Promise<string> {
  let detail = "";
  try {
    const body = await res.clone().json();
    const raw = body?.detail ?? body?.error?.message ?? body?.message;
    if (typeof raw === "string") detail = raw;
    else if (Array.isArray(raw)) detail = "The request was not valid. Check the question and patient ID.";
  } catch {
    /* not JSON: HTML from a proxy, or empty */
  }
  if (res.status === 401) return "You need to sign in: no access token was sent, or it has expired or been revoked.";
  if (res.status === 403) return detail || "You are not allowed to make this request.";
  if (res.status >= 500 || !detail) return failed.replace("{status}", String(res.status));
  return detail.slice(0, 300);
}

/** Aborting the signal closes the connection; the server then cancels the request's model work. */
export async function runChat(pipeline: Pipeline, payload: ChatPayload, signal?: AbortSignal) {
  const { top_k, ...rest } = payload;
  const body = top_k ? { ...rest, constraints: { ...(payload.constraints || {}), top_k } } : rest;
  if (pipeline === "all") return post("/pipelines/compare", body, signal);
  return post(`/pipelines/${pipeline}/chat`, body, signal);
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
  return post(
    `/pipelines/traces/${encodeURIComponent(traceId)}/feedback`,
    payload,
    undefined,
    "Your feedback was not recorded (HTTP {status}). Try again.",
  );
}

export async function getTrace(traceId: string, orgId: string) {
  const url = new URL(`${API_BASE}/pipelines/traces/${traceId}`, window.location.origin);
  url.searchParams.set("org_id", orgId);
  url.searchParams.set("include_details", "true");
  const res = await fetch(url.toString().replace(window.location.origin, ""), { headers: headers() });
  if (!res.ok) {
    throw new Error(`Trace fetch failed (${res.status})`);
  }
  return res.json();
}

export function portalUrls() {
  const origin = window.location.origin;
  return {
    clinician: `${origin}/app/`,
    dashboard: `${origin}/api/v1/dashboard/`,
    docs: `${origin}/docs`,
  };
}
