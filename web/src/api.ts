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

async function post(path: string, payload: ChatPayload, signal?: AbortSignal) {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok) throw new Error(await errorMessage(res));
  return res.json();
}

/** A plain sentence for a failed request: never raw HTML or a JSON dump. */
async function errorMessage(res: Response): Promise<string> {
  const text = await plainError(res);
  // Errors carry a request ID (x-request-id) so a reported problem can be found in the server log.
  const id = res.headers.get("x-request-id");
  return id ? `${text} Reference: ${id.slice(0, 12)}.` : text;
}

async function plainError(res: Response): Promise<string> {
  let detail = "";
  try {
    const body = await res.clone().json();
    const raw = body?.detail ?? body?.error?.message ?? body?.message;
    if (typeof raw === "string") detail = raw;
    else if (Array.isArray(raw)) detail = "The request was not valid. Check the question and patient ID.";
  } catch {
    /* not JSON: HTML from a proxy, or empty */
  }
  if (res.status === 401 || res.status === 403) return detail || "You are not allowed to make this request.";
  if (res.status >= 500 || !detail) return `MedSwin could not answer (HTTP ${res.status}). Your question is kept; try again.`;
  return detail.slice(0, 300);
}

/** Aborting the signal closes the connection; the server then cancels the request's model work. */
export async function runChat(pipeline: Pipeline, payload: ChatPayload, signal?: AbortSignal) {
  const { top_k, ...rest } = payload;
  const body = top_k ? { ...rest, constraints: { ...(payload.constraints || {}), top_k } } : rest;
  if (pipeline === "all") return post("/pipelines/compare", body, signal);
  return post(`/pipelines/${pipeline}/chat`, body, signal);
}

export async function getTrace(traceId: string, orgId: string) {
  const url = new URL(`${API_BASE}/pipelines/traces/${traceId}`, window.location.origin);
  url.searchParams.set("org_id", orgId);
  url.searchParams.set("include_details", "true");
  const res = await fetch(url.toString().replace(window.location.origin, ""));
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
