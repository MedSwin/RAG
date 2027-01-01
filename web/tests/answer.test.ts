import assert from "node:assert/strict";
import { test } from "node:test";
import { announcement, dropRepeatedSourceList, copyText, describeAnswer, gradeText, linkCitations, partialView, splitAlerts } from "../src/answer.ts";
import type { ChatResponse } from "../src/types.ts";

const ALERT = "Medication rule alert: do not co-prescribe sumatriptan with phenelzine (ddi-7).";
const INCOMPLETE = "MEDICATION CHECK INCOMPLETE: the patient chart could not be read.";

test("medication alerts are lifted out wherever the server put them", () => {
  assert.deepEqual(splitAlerts(`${INCOMPLETE}\n${ALERT}\n\nBody.`), { alerts: [INCOMPLETE, ALERT], body: "Body." });
  // The server can place a literature or population caveat above the alerts.
  assert.deepEqual(splitAlerts(`Literature evidence only.\n\n${ALERT}\n\nBody.`), {
    alerts: [ALERT],
    body: "Literature evidence only.\n\nBody.",
  });
  assert.deepEqual(splitAlerts("Body only."), { alerts: [], body: "Body only." });
});

test("streamed sentences are joined readably and an alert among them still goes to the top", () => {
  assert.deepEqual(partialView(["One.", "Two."]), { alerts: [], body: "One. Two." });
  assert.deepEqual(partialView(["One. ", "Two.\n\n", "Three."]).body, "One. Two.\n\nThree.");
  assert.deepEqual(partialView(["One.", ALERT, "Two."]), { alerts: [ALERT], body: "One. Two." });
});

const passages = [
  { chunk_id: "c1", doc_id: "d1", source_type: "CPG", text: "Reduce the dose below 45." },
  { chunk_id: "c2", doc_id: "d2", source_type: "LIT", text: "Lactic acidosis is rare." },
  { chunk_id: "c3", doc_id: "d3", source_type: "LIT", text: "Unrelated." },
];
const response = (extra: Partial<ChatResponse> = {}): ChatResponse => ({
  answer: `${ALERT}\n\nReduce the dose. Acidosis is rare.`,
  trace_id: "t1",
  pipeline: "full",
  policy_decision: { passed: true, action: "accept", reason: "ok" },
  evidence_bundle: { passages },
  answer_artifact: {
    cited_chunk_ids: ["c1", "c2"],
    sentence_support: [
      { sentence: "Reduce the dose.", chunk_id: "c1", support: 0.9 },
      { sentence: "Acidosis is rare.", chunk_id: "c2", support: 0.8 },
    ],
  },
  ...extra,
});

test("each supported sentence is followed by a link to its passage", () => {
  const view = describeAnswer(response());
  assert.deepEqual(view.alerts, [ALERT]);
  assert.deepEqual(view.pieces, [
    { text: "Reduce the dose." },
    { cite: 1, chunkId: "c1" },
    { text: " Acidosis is rare." },
    { cite: 2, chunkId: "c2" },
  ]);
});

test("a citation the search did not return is never linked", () => {
  const pieces = linkCitations("Reduce the dose.", [{ sentence: "Reduce the dose.", chunk_id: "made-up", support: 1 }], new Map([["c1", 1]]));
  assert.deepEqual(pieces, [{ text: "Reduce the dose." }]);
});

test("a rewritten supported sentence still carries its citation", () => {
  const pieces = linkCitations(
    "The dose should be reduced.",
    [{ sentence: "Reduce the dose.", chunk_id: "c1", support: 1 }],
    new Map([["c1", 1]]),
  );
  assert.deepEqual(pieces, [
    { text: "The dose should be reduced." },
    { cite: 1, chunkId: "c1" },
  ]);
});

test("a withheld answer cites nothing and gives its reason", () => {
  const view = describeAnswer(
    response({ answer: "No answer is given.", policy_decision: { passed: false, action: "insufficient_evidence", reason: "No relevant passage." } }),
  );
  assert.equal(view.kind, "withheld");
  assert.equal(view.reason, "No relevant passage.");
  assert.deepEqual(view.cited, []);
  assert.equal(view.other.length, 3);
});

test("a system failure is not reported as a finding about the evidence", () => {
  assert.equal(describeAnswer(response({ degraded_mode: { error: true } })).kind, "failed");
});

test("naive RAG is never given an evidence grade", () => {
  const view = describeAnswer(response({ pipeline: "naive", policy_decision: { passed: true, action: "accept", reason: "", grade: "strong" } }));
  assert.equal(view.kind, "ungated");
  assert.equal(view.grade, null);
});

test("answer grade and gaps are optional and shown in plain words", () => {
  assert.equal(describeAnswer(response()).grade, null);
  assert.deepEqual(describeAnswer(response()).gaps, []);
  const graded = describeAnswer(
    response({
      policy_decision: {
        passed: true,
        action: "accept",
        reason: "",
        grade: "limited",
        gaps: ["renal_dosing", { facet: "pregnancy", reason: "No passage covers pregnancy." }, { unexpected: 1 }, null],
      },
    }),
  );
  assert.equal(graded.headline, "Limited answer: the evidence found covers only part of this question");
  assert.deepEqual(graded.gaps, ["renal dosing", "No passage covers pregnancy."]);
  assert.equal(gradeText("some_new_grade"), "Evidence coverage: some new grade");
  assert.equal(gradeText({ odd: true }), null);
  assert.equal(gradeText("withheld"), null);
  // The grade is about coverage of the question. "Strong evidence" would be read as study quality.
  assert.doesNotMatch(gradeText("strong")!, /strong evidence/i);
});

test("copied gaps say that not assessed does not mean absent", () => {
  const gap = "No guideline or drug-safety source was found for this question.";
  const text = copyText(response({ policy_decision: { passed: true, action: "accept", reason: "", grade: "limited", gaps: [gap] } }));
  assert.ok(text.includes(`Gap in the evidence: ${gap}`));
  assert.match(text, /not assessed; this does not mean it is absent/);
});

test("missing facets stand in for gaps on an older server", () => {
  const view = describeAnswer(response({ policy_decision: { passed: true, action: "accept", reason: "", missing_facets: ["drug_interactions"] } }));
  assert.deepEqual(view.gaps, ["drug interactions"]);
});

test("critical alerts in the structured check are shown even when the text lacks them", () => {
  const view = describeAnswer(
    response({
      answer: "Reduce the dose.",
      medication_safety: {
        alerts: [
          { indicator: "critical", label: "Serotonin syndrome risk", drugs: ["sumatriptan", "phenelzine"] },
          { indicator: "info", label: "Minor", drugs: ["a", "b"] },
        ],
      },
    }),
  );
  assert.deepEqual(view.alerts, ["Medication rule alert: sumatriptan with phenelzine. Serotonin syndrome risk"]);
});

test("safety notes that must not be folded away are listed", () => {
  const view = describeAnswer(
    response({
      basis: { limitations: ["Retrieval scores are uncalibrated."] },
      answer_provenance: { unsupported_claims: [{ reason: "claim_verifier" }, { reason: "claim_verifier" }] },
      contradictions: [
        { facet: "dose_limit", chunk_id_a: "c1", chunk_id_b: "c2", severity: "high", reason: "Different cut-offs." },
        { facet: "x", chunk_id_a: "c1", chunk_id_b: "c2", severity: "low", reason: "Minor." },
      ],
    }),
  );
  assert.deepEqual(view.limitations, ["Retrieval scores are uncalibrated."]);
  assert.match(view.removed!, /^2 sentences were withheld from this answer: the claim check found no support/);
  assert.deepEqual(view.disputed.map((c) => c.reason), ["Different cut-offs."]);
});

test("copied text carries the alerts, the limits, the sources and the intended use", () => {
  const text = copyText(response({ basis: { limitations: ["Retrieval scores are uncalibrated."] } }));
  assert.ok(text.startsWith(`MEDICATION ALERTS\n- ${ALERT}`));
  for (const part of ["Reduce the dose. [1] Acidosis is rare. [2]", "Retrieval scores are uncalibrated.", "[1] ", "not a diagnosis", "t1"]) {
    assert.ok(text.includes(part), part);
  }
});

test("an empty or partial response does not throw", () => {
  assert.equal(describeAnswer({} as ChatResponse).kind, "answered");
  assert.equal(typeof copyText({} as ChatResponse), "string");
});

test("the server's id list is hidden only when the numbered sources already say all of it", () => {
  const ids = new Set(["cpg-1", "lit-2"]);
  const generic = "Text.\n\nEvidence used:\n- cpg-1: supporting evidence\n- lit-2: supporting evidence\n\nUncertainty: low";
  assert.equal(dropRepeatedSourceList(generic, ids), "Text.\n\nUncertainty: low");
  const explained = "Text.\n\nEvidence used:\n- cpg-1: matched by the claim check";
  assert.equal(dropRepeatedSourceList(explained, ids), explained);
  const unlisted = "Text.\n\nEvidence used:\n- cpg-9: supporting evidence";
  assert.equal(dropRepeatedSourceList(unlisted, ids), unlisted);
});

test("copied sources carry their guideline version and effective date", () => {
  const citations = [{ chunk_id: "c1", guideline_version: "4", effective_date: "2025-03-01" }];
  const text = copyText(response({ citations }));
  assert.match(text, /\[1\] .*passage c1, version 4, effective 2025-03-01$/m);
  assert.match(text, /\[2\] .*passage c2$/m);
});

test("each new stage of a waiting question is spoken", () => {
  const waiting = { status: "waiting" } as const;
  assert.equal(announcement(waiting), "MedSwin is working on your question.");
  assert.equal(announcement({ ...waiting, stageMessage: "Searching the evidence" }), "MedSwin is working on your question. Searching the evidence.");
});

test("a copied answer says the medication check can miss items, even with no alert", () => {
  assert.match(copyText({ answer: "Give amoxicillin." }), /Medication and allergy checks read free text and can miss items/);
});

test("removed sentences are shown as unverified and stay out of the copied answer", () => {
  const withRemoved = response({
    answer_provenance: {
      unsupported_claims: [
        { sentence: "Her CHA2DS2-VASc score is 7.", reason: "claim_verifier" },
        { sentence: "Her CHA2DS2-VASc score is 7.", reason: "claim_verifier" },
        { reason: "claim_verifier" },
      ],
    },
  });
  const view = describeAnswer(withRemoved);
  assert.deepEqual(view.withheldText.map((w) => w.text), ["Her CHA2DS2-VASc score is 7."]);
  assert.match(view.withheldText[0]!.why, /claim check/);
  assert.match(view.removed!, /^3 sentences were withheld/);
  assert.doesNotMatch(copyText(withRemoved), /score is 7/);
});

test("a restored answer that kept no removed text lists none", () => {
  assert.deepEqual(describeAnswer(response({ answer_provenance: { unsupported_claims: [{ reason: "claim_verifier" }] } })).withheldText, []);
});
