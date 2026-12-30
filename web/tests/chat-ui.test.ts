import assert from "node:assert/strict";
import { test } from "node:test";
import { announcement, describeAnswer, keyed, verdictIcon } from "../src/answer.ts";
import { composerHint, escapeStopsAnswer } from "../src/composer.ts";
import { activeTurn, CHART_TEXT_REMOVED, emptyConversation, reduce, restoreConversation, saveConversation, type Action, type Conversation } from "../src/conversation.ts";
import type { ChatResponse } from "../src/types.ts";

const ask = (id: number): Action => ({
  type: "ask",
  id,
  question: `question ${id}`,
  pipeline: "full",
  topK: 5,
  userId: "clinician-1",
  orgId: "demo-org",
  startedAt: 1000,
});
const run = (actions: Action[], from: Conversation = emptyConversation()) => actions.reduce(reduce, from);
const answer = (extra: Partial<ChatResponse> = {}): ChatResponse => ({
  answer: "Reduce the dose below 45.",
  trace_id: "t1",
  session_id: "s1",
  pipeline: "full",
  policy_decision: { passed: true, action: "accept", grade: "strong" },
  ...extra,
});

// UI-05, UI-06: Escape stops a running answer only from the composer, and never while a panel is open.
test("Escape stops the answer only from the question box or the Stop button, with no panel open", () => {
  assert.equal(escapeStopsAnswer({ fromComposer: true, panelOpen: false }), true);
  // Focus on the Settings or Sign-in trigger closes the panel; it must not also stop the answer.
  assert.equal(escapeStopsAnswer({ fromComposer: false, panelOpen: false }), false);
  assert.equal(escapeStopsAnswer({ fromComposer: false, panelOpen: true }), false);
  // A panel is open while the clinician types: Escape closes the panel, the answer keeps running.
  assert.equal(escapeStopsAnswer({ fromComposer: true, panelOpen: true }), false);
});

// UI-12: the hint must be true while an answer runs.
test("the composer hint is true while an answer runs", () => {
  const running = composerHint(true);
  assert.ok(!/type your next question/i.test(running), running);
  assert.ok(/wait for this answer/i.test(running), running);
  assert.ok(/stop/i.test(running), running);
  assert.ok(/esc/i.test(running) && /box|button/i.test(running), running);
  assert.equal(composerHint(false), "Enter sends. Shift + Enter adds a line.");
});

// UI-07: any degraded flag changes the headline and icon, with the reason under it.
test("a degraded check makes the headline and icon say checks are missing, with the reason", () => {
  const view = describeAnswer(answer({ degraded_mode: { unverified: true } }));
  assert.equal(view.headline, "Answer with checks missing");
  assert.equal(verdictIcon(view), "alert");
  assert.equal(view.checksMissing.length, 1);
  assert.ok(/claim check/i.test(view.checksMissing[0]), view.checksMissing[0]);
});

test("a withheld answer with a degraded check says checks are missing in its headline", () => {
  const view = describeAnswer(
    answer({ degraded_mode: { decision: true }, policy_decision: { passed: false, action: "insufficient_evidence", reason: "Too thin." } }),
  );
  assert.equal(view.kind, "withheld");
  assert.equal(view.headline, "No answer given. Checks are missing.");
  assert.ok(view.checksMissing.some((line) => /yes\/no/i.test(line)), view.checksMissing.join(" | "));
});

test("an answer with no degraded flag keeps its grade headline and no reason", () => {
  const view = describeAnswer(answer({ degraded_mode: { unverified: false } }));
  assert.equal(view.headline, "The evidence found covers this question well");
  assert.deepEqual(view.checksMissing, []);
  assert.equal(verdictIcon(view), "shieldCheck");
});

test("an unknown degraded flag is still named, so it is never hidden", () => {
  const view = describeAnswer(answer({ degraded_mode: { something_new: true } }));
  assert.equal(view.headline, "Answer with checks missing");
  assert.equal(view.checksMissing.length, 1);
});

test("the spoken result says checks are missing as well", () => {
  assert.equal(announcement({ status: "done", response: answer({ degraded_mode: { unverified: true } }) }), "The answer is ready, but some checks are missing.");
});

// UI-15: identical lines must still have distinct React keys.
test("identical lines get distinct keys", () => {
  const items = keyed(["Check renal dose.", "Check renal dose."]);
  assert.equal(items.length, 2);
  assert.notEqual(items[0].key, items[1].key);
  assert.deepEqual(
    items.map((item) => item.text),
    ["Check renal dose.", "Check renal dose."],
  );
});

// UI-16: an alert with no drug names is not repeated when its text is already in the answer.
test("a drugless alert already printed in the answer is not repeated", () => {
  const view = describeAnswer(
    answer({
      answer: "Medication rule alert: review renal dosing for metformin.\n\nBody.",
      medication_safety: { alerts: [{ indicator: "critical", label: "review renal dosing for metformin" }] },
    }),
  );
  assert.deepEqual(view.alerts, ["Medication rule alert: review renal dosing for metformin."]);
});

test("a drugless alert the answer text does not name is still shown", () => {
  const view = describeAnswer(answer({ answer: "Body.", medication_safety: { alerts: [{ indicator: "warning", label: "other check" }] } }));
  assert.deepEqual(view.alerts, ["Medication rule alert: other check"]);
});

// UI-08: a turn interrupted by reload is not described as a Stop the clinician pressed.
test("a turn interrupted by reload is marked as interrupted, not stopped by the clinician", () => {
  const restored = restoreConversation(saveConversation(run([ask(1), { type: "delta", id: 1, text: "Checked so far." }])));
  assert.equal(restored.turns[0].status, "stopped");
  assert.equal(restored.turns[0].interrupted, true);
  assert.equal(announcement({ status: "stopped", interrupted: true }), "The answer was interrupted by a reload. It is incomplete.");
});

test("a Stop the clinician pressed is not marked as interrupted", () => {
  const state = run([ask(1), { type: "delta", id: 1, text: "Checked so far." }, { type: "stop", id: 1 }]);
  assert.notEqual(state.turns[0].interrupted, true);
  assert.equal(announcement({ status: "stopped" }), "Stop requested. The answer is incomplete.");
});

// UI-10: chart-derived text is blanked before the browser store is written; guideline text survives.
test("chart-derived sentences are not persisted, and guideline sentences survive a reload", () => {
  const passages = [
    { chunk_id: "e1", doc_id: "d1", source_type: "EMR", text: "Synthetic chart line." },
    { chunk_id: "g1", doc_id: "d2", source_type: "CPG", text: "Reduce the dose below 45." },
  ];
  const response = answer({
    answer: "Reduce the dose below 45. Synthetic chart sentence about eGFR.",
    answer_artifact: {
      rendered_text: "Reduce the dose below 45. Synthetic chart sentence about eGFR.",
      cited_chunk_ids: ["g1", "e1"],
      sentence_support: [
        { sentence: "Reduce the dose below 45.", chunk_id: "g1", support: 0.9 },
        { sentence: "Synthetic chart sentence about eGFR.", chunk_id: "e1", support: 0.8 },
      ],
    },
    evidence_bundle: { passages },
  });
  const stored = saveConversation(run([ask(1), { type: "final", id: 1, response }]));
  assert.ok(!stored.includes("Synthetic chart sentence"), stored);
  assert.ok(!stored.includes("Synthetic chart line."), stored);
  assert.ok(stored.includes("Reduce the dose below 45."), stored);

  const restored = restoreConversation(stored).turns[0];
  assert.equal(restored.chartNotKept, true, "the restored turn must say chart text was removed");
  assert.ok(restored.response?.answer_artifact?.rendered_text?.includes("Reduce the dose below 45."));
  assert.ok(restored.response?.answer_artifact?.rendered_text?.includes(CHART_TEXT_REMOVED));
  assert.deepEqual(
    restored.response?.answer_artifact?.sentence_support?.map((s) => s.chunk_id),
    ["g1"],
  );
});

test("a patient answer keeps its guideline text after reload and marks the chart text removed", () => {
  const passages = [
    { chunk_id: "e1", doc_id: "d1", source_type: "EMR", text: "Patient chart text." },
    { chunk_id: "g1", doc_id: "d2", source_type: "CPG", text: "Guideline line." },
  ];
  const state = run([ask(1), { type: "final", id: 1, response: answer({ answer: "Guideline answer.", evidence_bundle: { passages } }) }]);
  const withPatient: Conversation = { ...state, patientId: "p-1", turns: state.turns.map((t) => ({ ...t, patientId: "p-1" })) };
  const stored = saveConversation(withPatient);
  assert.ok(!stored.includes("Patient chart text."), stored);
  const restored = restoreConversation(stored).turns[0];
  assert.equal(restored.response?.answer, "Guideline answer.");
  assert.equal(restored.chartNotKept, true);
});

test("a guideline-only answer is still kept after reload", () => {
  const passages = [{ chunk_id: "g1", doc_id: "d2", source_type: "CPG", text: "Guideline line." }];
  const restored = restoreConversation(saveConversation(run([ask(1), { type: "final", id: 1, response: answer({ evidence_bundle: { passages } }) }])));
  assert.equal(restored.turns[0].response?.trace_id, "t1");
  assert.notEqual(restored.turns[0].chartNotKept, true);
  assert.equal(activeTurn(restored), undefined);
});
