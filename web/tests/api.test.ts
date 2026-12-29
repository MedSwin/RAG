import assert from "node:assert/strict";
import { afterEach, beforeEach, test } from "node:test";
import { ApiError, askPipeline, getTrace, SignInRequired } from "../src/api.ts";

type Call = { url: string; init: RequestInit };
const realFetch = globalThis.fetch;
let calls: Call[] = [];

function serve(...responses: (Response | Error)[]) {
  globalThis.fetch = (async (url: string, init: RequestInit) => {
    calls.push({ url, init });
    const next = responses.shift();
    if (next instanceof Error) throw next;
    return next!;
  }) as typeof fetch;
}
const sse = (text: string) => new Response(text, { headers: { "Content-Type": "text/event-stream" } });
const event = (name: string, data: unknown) => `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`;
const payload = { query: "q", user_id: "u", org_id: "o", session_id: "s1" };

function listen() {
  const seen: string[] = [];
  return {
    seen,
    handlers: {
      onStatus: (stage: string, message: string) => seen.push(`${stage}: ${message}`),
      onDelta: (text: string) => seen.push(text),
    },
  };
}

beforeEach(() => {
  calls = [];
  const store = new Map([["medswin-token", "test-token"]]);
  Object.defineProperty(globalThis, "sessionStorage", {
    configurable: true,
    value: { getItem: (k: string) => store.get(k) ?? null, setItem: () => {}, removeItem: () => {} },
  });
});
afterEach(() => {
  globalThis.fetch = realFetch;
});

test("the stream route gets the question, the session and the bearer token, and the final event is the answer", async () => {
  serve(sse(event("status", { stage: "searching", message: "Searching" }) + event("delta", { text: "One." }) + event("final", { answer: "Final", trace_id: "t" })));
  const { seen, handlers } = listen();
  const result = await askPipeline("full", payload, handlers);
  assert.equal(result.answer, "Final");
  assert.deepEqual(seen, ["searching: Searching", "One."]);
  assert.equal(calls[0].url, "/api/v1/pipelines/full/chat/stream");
  assert.equal((calls[0].init.headers as Record<string, string>).Authorization, "Bearer test-token");
  assert.equal(JSON.parse(String(calls[0].init.body)).session_id, "s1");
});

for (const status of [404, 405]) {
  test(`HTTP ${status} on the stream route falls back to /chat with the same body`, async () => {
    serve(new Response("", { status }), Response.json({ answer: "Plain", trace_id: "t" }));
    const result = await askPipeline("two-stage", payload, listen().handlers);
    assert.equal(result.answer, "Plain");
    assert.deepEqual(calls.map((c) => c.url), ["/api/v1/pipelines/two-stage/chat/stream", "/api/v1/pipelines/two-stage/chat"]);
    assert.equal(calls[0].init.body, calls[1].init.body);
  });
}

test("a server error is not retried on /chat", async () => {
  serve(Response.json({ detail: "full pipeline failed" }, { status: 500 }));
  await assert.rejects(askPipeline("full", payload, listen().handlers), (err: ApiError) => {
    assert.equal(err.kind, "error");
    assert.match(err.message, /HTTP 500/);
    return true;
  });
  assert.equal(calls.length, 1);
});

test("an error event keeps whether it can be retried", async () => {
  serve(sse(event("delta", { text: "One." }) + event("error", { detail: "The question is too long.", status: 422, retryable: false })));
  const { seen, handlers } = listen();
  await assert.rejects(askPipeline("full", payload, handlers), (err: ApiError) => err.retryable === false && /too long/.test(err.message));
  assert.deepEqual(seen, ["One."]);
});

test("401 asks for sign-in, before the stream or inside it", async () => {
  serve(Response.json({ detail: "x" }, { status: 401 }));
  await assert.rejects(askPipeline("full", payload, listen().handlers), SignInRequired);
  serve(sse(event("error", { detail: "expired", status: 401, retryable: false })));
  await assert.rejects(askPipeline("full", payload, listen().handlers), SignInRequired);
});

test("429 carries the wait the server asked for", async () => {
  serve(Response.json({ detail: "MedSwin is answering other questions." }, { status: 429, headers: { "Retry-After": "60" } }));
  await assert.rejects(askPipeline("full", payload, listen().handlers), (err: ApiError) => err.kind === "rate_limited" && err.retryAfter === 60);
});

test("a stream that ends without a final event is a failure, not an answer", async () => {
  serve(sse(event("delta", { text: "One." })));
  await assert.rejects(askPipeline("full", payload, listen().handlers), (err: ApiError) => err.retryable && /before the answer was finished/.test(err.message));
});

test("an unreadable final event is a failure", async () => {
  serve(sse("event: final\ndata: {oops\n\n"));
  await assert.rejects(askPipeline("full", payload, listen().handlers), ApiError);
});

test("an unreachable server is reported as offline", async () => {
  serve(new TypeError("fetch failed"));
  await assert.rejects(askPipeline("full", payload, listen().handlers), (err: ApiError) => err.kind === "offline");
});

test("top-K is sent as a constraint, not as a field the server refuses", async () => {
  serve(sse(event("final", { answer: "x", trace_id: "t" })));
  await askPipeline("naive", { ...payload, top_k: 7 }, listen().handlers);
  const body = JSON.parse(String(calls[0].init.body));
  assert.deepEqual(body.constraints, { top_k: 7 });
  assert.equal("top_k" in body, false);
});

test("stopping a numbered run asks the server to cancel that run", async () => {
  const { cancelRun } = await import("../src/api.ts");
  serve(Response.json({ cancelled: true }));
  await cancelRun("full", "run-1", { user_id: "u", org_id: "o" });
  assert.equal(calls[0].url, "/api/v1/pipelines/full/chat/runs/run-1/cancel");
  assert.equal(JSON.parse(String(calls[0].init.body)).user_id, "u");
});

test("opening the audit record times out rather than hanging", async () => {
  serve(Response.json({ trace_id: "t1" }));
  await getTrace("t1", "quality-eval");
  assert.equal(calls[0].url, "/api/v1/pipelines/traces/t1?org_id=quality-eval&include_details=true");
  assert.ok(calls[0].init.signal, "trace fetch needs an abort signal");
});
