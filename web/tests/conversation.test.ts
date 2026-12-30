import assert from "node:assert/strict";
import { test } from "node:test";
import { activeTurn, emptyConversation, reduce, restoreConversation, restoreForSignIn, saveConversation, settingsFromConversation, type Action, type Conversation } from "../src/conversation.ts";
import type { ChatResponse } from "../src/types.ts";

const ask = (id: number, question = `question ${id}`, replaces?: number): Action => ({
  type: "ask",
  id,
  question,
  pipeline: "full",
  topK: 5,
  userId: "clinician-1",
  orgId: "demo-org",
  startedAt: 1000,
  replaces,
});
const answer = (extra: Partial<ChatResponse> = {}): ChatResponse => ({ answer: "Final text.", trace_id: "t1", session_id: "s1", ...extra });
const run = (actions: Action[], from: Conversation = emptyConversation()) => actions.reduce(reduce, from);

test("a question streams, then the final response replaces the streamed text", () => {
  let state = run([ask(1), { type: "status", id: 1, stage: "searching", message: "Searching" }]);
  assert.equal(activeTurn(state)?.status, "waiting");
  assert.equal(activeTurn(state)?.stage, "searching");
  state = run([{ type: "delta", id: 1, text: "One." }, { type: "delta", id: 1, text: "Two." }], state);
  assert.equal(state.turns[0].status, "streaming");
  assert.deepEqual(state.turns[0].partial, ["One.", "Two."]);
  state = reduce(state, { type: "final", id: 1, response: answer() });
  assert.equal(state.turns[0].status, "done");
  assert.equal(state.turns[0].response?.answer, "Final text.");
  assert.equal(activeTurn(state), undefined);
});

test("the returned session is kept for the follow-up", () => {
  const state = run([ask(1), { type: "final", id: 1, response: answer({ session_id: "s9" }) }, ask(2)]);
  assert.equal(state.sessionId, "s9");
  assert.equal(state.turns.length, 2);
  assert.equal(state.turns[1].sentSessionId, "s9");
});

test("a server that starts a new session on a follow-up is reported on that answer", () => {
  const state = run([
    ask(1),
    { type: "final", id: 1, response: answer({ session_id: "s1" }) },
    ask(2),
    { type: "final", id: 2, response: answer({ session_id: "s2" }) },
  ]);
  assert.equal(state.turns[0].contextLost, false);
  assert.equal(state.turns[1].contextLost, true);
  assert.equal(state.sessionId, "s2");
});

test("streamed sentences missing from the final answer are flagged as changed", () => {
  const steps = (final: string) =>
    run([
      ask(1),
      { type: "delta", id: 1, text: "Dose is reduced  below eGFR 45." },
      { type: "final", id: 1, response: answer({ answer: final }) },
    ]).turns[0].revised;
  assert.equal(steps("Caveat.\n\nDose is reduced below eGFR 45."), false);
  assert.equal(steps("No answer is given."), true);
});

test("changing the patient starts a new conversation and drops the old context", () => {
  let state = run([{ type: "patient", patientId: "P-1" }, ask(1), { type: "final", id: 1, response: answer() }]);
  state = reduce(state, { type: "patient", patientId: "P-2" });
  assert.deepEqual(state, { patientId: "P-2", sessionId: undefined, turns: [] });
  // An answer for the first patient that arrives late is dropped.
  assert.equal(reduce(state, { type: "final", id: 1, response: answer() }), state);
});

test("setting the same patient again keeps the conversation", () => {
  const state = run([{ type: "patient", patientId: "P-1" }, ask(1)]);
  assert.equal(reduce(state, { type: "patient", patientId: " P-1 " }), state);
});

test("a late answer to the first patient never lands on the second patient's question", () => {
  const state = run([
    { type: "patient", patientId: "P-1" },
    ask(1),
    { type: "patient", patientId: "P-2" },
    ask(2),
    { type: "delta", id: 1, text: "About P-1." },
    { type: "final", id: 1, response: answer({ session_id: "s-p1" }) },
  ]);
  assert.equal(state.turns.length, 1);
  assert.equal(state.turns[0].patientId, "P-2");
  assert.deepEqual(state.turns[0].partial, []);
  assert.equal(state.sessionId, undefined);
});

test("New conversation keeps the patient but not the session or the answers", () => {
  const state = run([{ type: "patient", patientId: "P-1" }, ask(1), { type: "final", id: 1, response: answer() }, { type: "reset" }]);
  assert.deepEqual(state, { patientId: "P-1", sessionId: undefined, turns: [] });
});

test("signing out leaves nothing", () => {
  const state = run([{ type: "patient", patientId: "P-1" }, ask(1), { type: "final", id: 1, response: answer() }, { type: "clear" }]);
  assert.deepEqual(state, emptyConversation());
});

test("Stop keeps the partial text, and nothing that arrives later changes it", () => {
  const stopped = run([ask(1), { type: "delta", id: 1, text: "One." }, { type: "stop", id: 1 }]);
  assert.equal(stopped.turns[0].status, "stopped");
  assert.deepEqual(stopped.turns[0].partial, ["One."]);
  for (const late of [
    { type: "delta", id: 1, text: "Two." },
    { type: "final", id: 1, response: answer() },
    { type: "stop", id: 1 },
    { type: "fail", id: 1, error: { kind: "error", message: "late", retryable: true } },
  ] satisfies Action[]) {
    assert.equal(reduce(stopped, late), stopped);
  }
});

test("a failure keeps the sentences already checked", () => {
  const state = run([
    ask(1),
    { type: "delta", id: 1, text: "One." },
    { type: "fail", id: 1, error: { kind: "error", message: "The service stopped.", retryable: true } },
  ]);
  assert.equal(state.turns[0].status, "failed");
  assert.deepEqual(state.turns[0].partial, ["One."]);
  assert.equal(state.turns[0].error?.retryable, true);
});

test("a second question is refused while one is running", () => {
  const state = run([ask(1)]);
  assert.equal(reduce(state, ask(2)), state);
});

test("trying again replaces a failure with no text, but keeps a stopped partial answer", () => {
  const failed = run([ask(1), { type: "fail", id: 1, error: { kind: "error", message: "x", retryable: true } }, ask(2, "question 1", 1)]);
  assert.deepEqual(failed.turns.map((t) => t.id), [2]);
  const stopped = run([ask(1), { type: "delta", id: 1, text: "One." }, { type: "stop", id: 1 }, ask(2, "question 1", 1)]);
  assert.deepEqual(stopped.turns.map((t) => t.id), [1, 2]);
});

test("an expired sign-in clears earlier answers and the session but keeps the question", () => {
  const state = run([
    { type: "patient", patientId: "P-1" },
    ask(1),
    { type: "final", id: 1, response: answer() },
    ask(2),
    { type: "delta", id: 2, text: "Chart text." },
    { type: "expire", id: 2, message: "You need to sign in." },
  ]);
  assert.equal(state.sessionId, undefined);
  assert.deepEqual(state.turns.map((t) => [t.id, t.question, t.status, t.error?.kind]), [[2, "question 2", "failed", "sign_in"]]);
  assert.deepEqual(state.turns[0].partial, []);
});

test("a finished conversation is restored after reload", () => {
  const state = run([ask(1), { type: "final", id: 1, response: answer({ session_id: "s1" }) }]);
  const restored = restoreConversation(saveConversation(state));
  assert.equal(restored.sessionId, "s1");
  assert.equal(restored.turns[0].status, "done");
  assert.equal(restored.turns[0].response?.answer, "Final text.");
  assert.equal(restored.turns[0].question, "question 1");
});

test("reload keeps the organisation and pipeline the conversation was asked with", () => {
  const asked = { ...ask(1), pipeline: "two-stage" as const, orgId: "quality-eval", userId: "clinician-1", topK: 8 };
  const restored = restoreConversation(saveConversation(run([asked, { type: "final", id: 1, response: answer() }])));
  assert.deepEqual(settingsFromConversation(restored), {
    pipeline: "two-stage",
    topK: 8,
    orgId: "quality-eval",
    userId: "clinician-1",
  });
});

test("a reload during a run keeps the question as a stopped incomplete answer", () => {
  const state = run([ask(1), { type: "delta", id: 1, text: "Checked so far." }]);
  const restored = restoreConversation(saveConversation(state));
  assert.equal(restored.turns.length, 1);
  assert.equal(restored.turns[0].question, "question 1");
  assert.equal(restored.turns[0].status, "stopped");
  assert.deepEqual(restored.turns[0].partial, ["Checked so far."]);
});

test("a reload during a numbered run keeps the in-flight answer so it can resume", () => {
  const state = run([{ ...ask(1), runId: "run-1" }, { type: "delta", id: 1, text: "Checked so far." }]);
  const restored = restoreConversation(saveConversation(state));
  assert.equal(restored.turns[0].status, "streaming");
  assert.equal(restored.turns[0].runId, "run-1");
  assert.deepEqual(restored.turns[0].partial, ["Checked so far."]);
});

test("a comparison does not join the conversation's session", () => {
  const state = run([
    ask(1),
    { type: "final", id: 1, response: answer({ session_id: "s1" }) },
    { ...ask(2), pipeline: "all" } as Action,
    { type: "compared", id: 2, compare: { query: "q", results: { full: answer({ session_id: "other" }) } } },
  ]);
  assert.equal(state.turns[1].status, "done");
  assert.equal(state.turns[1].sentSessionId, undefined);
  assert.equal(state.sessionId, "s1");
});

test("a resumed run replaces the restored sentences instead of repeating them", () => {
  const state = run([{ ...ask(1), runId: "run-1" }, { type: "delta", id: 1, text: "One." }]);
  const resumed = run([{ type: "delta", id: 1, text: "One.", restart: true }, { type: "delta", id: 1, text: "Two." }], restoreConversation(saveConversation(state)));
  assert.deepEqual(resumed.turns[0].partial, ["One.", "Two."]);
});

test("chart passage text is not written to the browser store", () => {
  const passages = [
    { chunk_id: "e1", source_type: "EMR", text: "Synthetic chart line." },
    { chunk_id: "g1", source_type: "CPG", text: "Guideline line." },
  ];
  const basis = { evidence: [{ source_type: "EMR", snippet: "Synthetic chart snippet." }] };
  const response = answer({ evidence_bundle: { passages }, basis } as unknown as Partial<ChatResponse>);
  const stored = saveConversation(run([ask(1), { type: "final", id: 1, response }]));
  assert.ok(!stored.includes("Synthetic chart line."));
  assert.ok(!stored.includes("Synthetic chart snippet."));
  assert.ok(stored.includes("Guideline line."));
});

test("a stop the server did not confirm is marked on the stopped answer", () => {
  const state = run([ask(1), { type: "stop", id: 1 }, { type: "stopUnconfirmed", id: 1 }]);
  assert.equal(state.turns[0].status, "stopped");
  assert.equal(state.turns[0].stopUnconfirmed, true);
});

test("a signed-in conversation is not restored once the sign-in has gone", () => {
  const kept = saveConversation(run([ask(1), { type: "final", id: 1, response: answer() }], emptyConversation("pt-1")));
  const chen = { userId: "clinician-1", orgId: "demo-org" };
  assert.deepEqual(restoreForSignIn(kept, true, null), emptyConversation());
  assert.deepEqual(restoreForSignIn(kept, true, { ...chen, userId: "someone-else" }), emptyConversation());
  assert.equal(restoreForSignIn(kept, true, chen).turns.length, 1);
  // With authentication off nobody ever signed in, and reload keeps the conversation.
  assert.equal(restoreForSignIn(kept, false, null).turns.length, 1);
});

test("chart lists, removed sentences and chart quotes are not written to the browser store", () => {
  const response = {
    answer: "Metformin can continue.",
    trace_id: "t1",
    session_id: "s1",
    evidence_bundle: { passages: [{ chunk_id: "e1", source_type: "EMR", text: "Chart line." }] },
    medication_safety: { current: ["chartdrugone"], proposed: ["metformin"], allergies: ["chartallergy"], alerts: [], chart_passages: 1 },
    answer_provenance: { unsupported_claims: [{ field: "answer", sentence: "Removed chart sentence.", numbers: ["38"], reason: "claim_verifier" }] },
    policy_decision: { premise_check: { chunk_id: "e1", claim: "chartclaim", quote: "chartquote" } },
    ranked_evidence: [{ chunk_id: "e1", text: "Ranked chart text." }],
  } as unknown as ChatResponse;
  const stored = saveConversation(run([ask(1), { type: "final", id: 1, response }]));
  for (const hidden of ["chartdrugone", "chartallergy", "Removed chart sentence.", "chartclaim", "chartquote", "Ranked chart text."]) {
    assert.ok(!stored.includes(hidden), hidden);
  }
  // The restored page still says how many sentences were removed and why.
  assert.ok(stored.includes("claim_verifier"));
  assert.ok(stored.includes("Metformin can continue."));
});
