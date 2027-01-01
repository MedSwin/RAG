// Turns a server response into what the clinician reads. Pure functions, so the safety wording can be tested.

import type { ChatResponse, Contradiction, Decision, DecisionCheck, Passage, SentenceSupport } from "./types.ts";
import type { Turn } from "./conversation.ts";

export const INTENDED_USE =
  "Clinician decision support. It summarises retrieved evidence for a clinician to review. " +
  "It is not a diagnosis, an order or a replacement for clinical judgement.";

/** Shown with every answer: an answer with no alert must not read as a cleared medication check. */
export const MEDICATION_CHECK_NOTE =
  "Medication and allergy checks read free text and can miss items. No alert does not mean a drug is safe: check the chart and medication record.";

export const PIPELINE_NAMES: Record<string, string> = {
  full: "Full MedSwin",
  "two-stage": "Two-stage",
  naive: "Naive RAG",
  all: "Compare all",
};

const ALERT_LINE = /^(Medication rule alert:|MEDICATION CHECK INCOMPLETE:|Chart conflict:)/;

/**
 * Separate the medication alerts from the answer. The server writes them as lines near the top, but
 * can put a literature or population caveat above them, so every line is looked at.
 */
export function splitAlerts(text: string): { alerts: string[]; body: string } {
  const alerts: string[] = [];
  const rest: string[] = [];
  for (const line of (text || "").split("\n")) {
    if (ALERT_LINE.test(line.trim())) alerts.push(line.trim());
    else rest.push(line);
  }
  if (!alerts.length) return { alerts, body: text || "" };
  return { alerts, body: rest.join("\n").replace(/\n{3,}/g, "\n\n").trim() };
}

/** The checked sentences received so far, joined for reading. */
export function partialView(sentences: string[]): { alerts: string[]; body: string } {
  const alerts: string[] = [];
  let body = "";
  for (const sentence of sentences) {
    const part = splitAlerts(sentence);
    alerts.push(...part.alerts);
    if (!part.body.trim()) continue;
    body += (body && !/\s$/.test(body) && !/^\s/.test(part.body) ? " " : "") + part.body;
  }
  return { alerts, body };
}

export const answerText = (response: ChatResponse) => response.answer_artifact?.rendered_text || response.answer || "";

export const facetName = (name: string) => String(name || "").replace(/_/g, " ");

export const evidenceLabel = (id: string) => (id === "patient-chart" ? "Patient chart" : id);

// The grades of EvidenceGate (app/medswin/gate.py, ADR 0008). They say how well the evidence found covers
// the question, not how good the studies are, so the wording must not read as "strong evidence".
const GRADES: Record<string, string> = {
  strong: "The evidence found covers this question well",
  moderate: "The evidence found covers most of this question",
  limited: "Limited answer: the evidence found covers only part of this question",
};

/** A withheld answer has its own headline. A grade this page does not know is shown as the server wrote it. */
export function gradeText(grade: unknown): string | null {
  if (typeof grade !== "string" || !grade.trim() || grade === "withheld") return null;
  return GRADES[grade.trim().toLowerCase()] || `Evidence coverage: ${facetName(grade.trim())}`;
}

/** Shown with every list of gaps: silence about a risk must not be read as reassurance (ADR 0008). */
export const GAPS_NOTE = "Anything not covered here was not assessed; this does not mean it is absent.";

function gapTexts(decision: Decision): string[] {
  const raw: unknown[] = Array.isArray(decision.gaps) ? decision.gaps : decision.missing_facets || [];
  const texts = raw.map((gap) => {
    const fields = (gap && typeof gap === "object" ? gap : {}) as Record<string, unknown>;
    const text = typeof gap === "string" ? gap : [fields.reason, fields.message, fields.text, fields.facet].find((v) => typeof v === "string" && v);
    if (typeof text !== "string") return "";
    return /\s/.test(text.trim()) ? text.trim() : facetName(text.trim());
  });
  return [...new Set(texts.filter(Boolean))];
}

/** Whether an independent check read the evidence for the yes/no verdict (ADR 0006, story S-verdict-4). */
export function verdictCheck(check: DecisionCheck | null | undefined): { text: string; warn: boolean } | null {
  if (!check || !check.status) return null;
  if (check.status === "decided") {
    const p = typeof check.probability === "number" ? ` (probability ${check.probability.toFixed(2)})` : "";
    const facts = check.basis === "patient_facts" ? " It was given the patient's age band, sex, medicines and allergies, not the chart." : "";
    return { text: `Verdict checked: an independent model read the same evidence and decided "${check.verdict}"${p}.${facts}`, warn: false };
  }
  if (check.status === "not_settled") return { text: "No yes or no is given: an independent check of the same evidence could not settle it.", warn: false };
  if (check.status === "error") return { text: "The independent verdict check failed, so any yes or no here is the local model's alone. Read the evidence before relying on it.", warn: true };
  if (check.status === "not_checked")
    return {
      text:
        check.reason === "patient_specific"
          ? "Any yes or no here is the local model's alone: patient-specific questions are not sent for an independent check, and the local model's yes or no on its own is unreliable. Read the evidence before relying on it."
          : "Any yes or no here is the local model's alone: the independent verdict check is turned off. Read the evidence before relying on it.",
      warn: true,
    };
  return null;
}

// Plain words for the checks that remove answer sentences (app/safety/grounding.py).
const REMOVAL_TEXT: Record<string, string> = {
  claim_verifier: "the claim check found no support for it in the evidence",
  question_not_claim: "it repeated the question instead of answering it",
  patient_risk_number: "it gave a risk figure that no source supplies",
  contradicts_decision: "its verdict contradicted the independent check of the evidence",
};
const removalText = (reason?: string) => REMOVAL_TEXT[String(reason || "")] || "it named a number or drug that is not in the evidence";

/** Alerts the rule check raised that the answer text does not already name. */
function unlistedAlerts(response: ChatResponse, listed: string[]): string[] {
  return (response.medication_safety?.alerts || [])
    .filter((alert) => alert.indicator === "critical" || alert.indicator === "warning")
    .filter(({ drugs = [], label }) => {
      if (!drugs.length) return !(label && listed.some((line) => line.toLowerCase().includes(label.toLowerCase())));
      return !listed.some((line) => drugs.every((drug) => line.toLowerCase().includes(drug.toLowerCase())));
    })
    .map((alert) => {
      const [first, second] = alert.drugs || [];
      if (!first || !second) return `Medication rule alert: ${alert.label || "see the audit trace"}`;
      const pair = alert.kind === "allergy" ? `${second}, with a recorded ${first} allergy` : `${first} with ${second}`;
      return `Medication rule alert: ${pair}. ${alert.label || ""}`.trim();
    });
}

/** Plain words for each degraded flag, so a reader knows which check did not run. `error` is shown as a failure instead. */
const CHECK_MISSING_TEXT: Record<string, string> = {
  unverified: "The claim check could not run, so sentences were not checked against the evidence.",
  decision: "The yes/no check could not run, so the local model decided alone.",
  grounding: "Some sentences were removed because the shown evidence did not support them.",
  patient_context: "The patient chart could not be read, so the answer is general, not specific to this patient.",
  medication_rules: "The patient chart could not be read, so the drug rules ran without it.",
  calibration: "Search scores are not calibrated, so they are not a measure of confidence.",
  retrieval: "Part of the evidence search failed, so some evidence may not have been read.",
  rerank: "The reranker did not run, so the evidence was not scored for relevance.",
  synthesis: "The model's structured answer could not be used.",
  premise: "The check of the question's claim failed, so the answer was written without it.",
  generation: "The model's reply was cut off or did not follow the answer format.",
  deadline: "The request ran out of time before the evidence check finished.",
  local_model_low_reliability: "The local model is less reliable on this task.",
};

/** Each degraded flag the server set, in plain words. An unknown flag is still named, so it is never hidden. */
export function checksMissingText(degraded: Record<string, unknown> | null | undefined): string[] {
  const lines = Object.entries(degraded || {})
    .filter(([name, on]) => on === true && name !== "error")
    .map(([name]) => CHECK_MISSING_TEXT[name] || `Part of the checks did not run (${facetName(name)}).`);
  return [...new Set(lines)];
}

/** A list with a key for each item that stays unique, even when two lines read the same. */
export function keyed(lines: string[]): { key: string; text: string }[] {
  return lines.map((text, i) => ({ key: `${i}:${text}`, text }));
}

export type VerdictMark = "alert" | "shieldOff" | "shieldQuestion" | "question" | "shieldCheck";

/** How the answer stands, as a mark beside the words that say it. Missing checks always show as a warning. */
export function verdictIcon(view: Pick<AnswerView, "kind" | "headline" | "checksMissing">): VerdictMark {
  if (view.kind === "failed") return "alert";
  if (view.checksMissing.length && (view.kind === "answered" || view.kind === "withheld")) return "alert";
  if (view.kind === "withheld") return "shieldOff";
  if (view.kind === "ungated") return "shieldQuestion";
  return view.headline === "More detail is needed" ? "question" : "shieldCheck";
}

export type Piece = { text: string } | { cite: number; chunkId: string };

/** Put a numbered link after each sentence the claim check matched to a passage. */
export function linkCitations(body: string, support: SentenceSupport[], numbers: Map<string, number>): Piece[] {
  const marks: { at: number; cite: number; chunkId: string }[] = [];
  for (const { sentence, chunk_id } of support) {
    const cite = numbers.get(chunk_id);
    if (cite === undefined) continue;
    const start = sentence ? body.indexOf(sentence) : -1;
    // A rewrite can keep the claim and lose the original sentence. The citation still belongs on the answer.
    const at = start >= 0 ? start + sentence.length : body.length;
    if (start < 0 && !sentence) continue;
    if (!marks.some((m) => m.at === at && m.chunkId === chunk_id)) marks.push({ at, cite, chunkId: chunk_id });
  }
  marks.sort((a, b) => a.at - b.at || a.cite - b.cite);
  const pieces: Piece[] = [];
  let from = 0;
  for (const { at, cite, chunkId } of marks) {
    if (at > from) pieces.push({ text: body.slice(from, at) });
    pieces.push({ cite, chunkId });
    from = at;
  }
  if (from < body.length) pieces.push({ text: body.slice(from) });
  return pieces;
}

/** The "Evidence used" id list repeats the numbered sources, unless it says how a source was found or names one not shown. */
export function dropRepeatedSourceList(body: string, listed: Set<string>): string {
  return body.replace(/\n\nEvidence used:\n((?:- .*(?:\n|$))+)/, (block, rows: string) => {
    const repeated = rows
      .trim()
      .split("\n")
      .every((row) => {
        const match = /^- (.+): supporting evidence$/.exec(row.trim());
        return Boolean(match && listed.has(match[1]));
      });
    if (!repeated) return block;
    return "\n";
  }).replace(/\n{3,}/g, "\n\n").trimEnd();
}

export type AnswerView = {
  /** failed: part of the system broke. withheld: the evidence did not support an answer. ungated: Naive RAG, no evidence check. */
  kind: "failed" | "withheld" | "ungated" | "answered";
  headline: string;
  grade: string | null;
  alerts: string[];
  pieces: Piece[];
  reason: string | null;
  gaps: string[];
  limitations: string[];
  /** Sentences the checks removed. Shown apart, marked unverified, and never copied out with the answer. */
  withheldText: { text: string; why: string }[];
  removed: string | null;
  verdict: { text: string; warn: boolean } | null;
  /** Plain words for each degraded check that did not run. Empty when every check ran. */
  checksMissing: string[];
  contradictions: Contradiction[];
  disputed: Contradiction[];
  /** Passages the answer cites, in citation-number order, then the rest of what was retrieved. */
  cited: Passage[];
  other: Passage[];
  support: SentenceSupport[];
  intendedUse: string;
};

export function describeAnswer(response: ChatResponse): AnswerView {
  const decision: Decision = response.policy_decision || response.sufficiency_decision || {};
  const basis = response.basis || {};
  const artifact = response.answer_artifact || {};
  const naive = response.pipeline === "naive";
  const withheld = basis.decision === "withheld" || decision.action === "insufficient_evidence" || Boolean(artifact.abstained);
  const kind = response.degraded_mode?.error ? "failed" : withheld ? "withheld" : naive ? "ungated" : "answered";

  const shown = splitAlerts(answerText(response));
  const passages = response.evidence_bundle?.passages || [];
  // On a withheld answer the server lists every retrieved passage as cited, so none is shown as used.
  const support = withheld ? [] : artifact.sentence_support || [];
  const citedIds = withheld ? [] : [...new Set([...(artifact.cited_chunk_ids || []), ...support.map((s) => s.chunk_id)])];
  const cited = citedIds.flatMap((id) => passages.find((p) => p.chunk_id === id) || []);
  const numbers = new Map(cited.map((p, i) => [p.chunk_id, i + 1]));

  const claims = response.answer_provenance?.unsupported_claims || [];
  const reasons = [...new Set(claims.map((c) => removalText(c.reason)))];
  const withheldText = [
    ...new Map(claims.flatMap((c) => (c.sentence ? [[c.sentence, { text: c.sentence, why: removalText(c.reason) }] as const] : []))).values(),
  ];
  const contradictions = response.contradictions || response.contradiction_ledger?.pairs || [];
  const grade = kind === "answered" || kind === "withheld" ? (naive ? null : gradeText(decision.grade)) : null;
  const checksMissing = kind === "failed" ? [] : checksMissingText(response.degraded_mode);

  const headline =
    kind === "failed"
      ? "System error: no answer was produced"
      : kind === "withheld"
        ? checksMissing.length
          ? "No answer given. Checks are missing."
          : "No answer given"
        : kind === "ungated"
          ? "Evidence not checked"
          : checksMissing.length
            ? "Answer with checks missing"
            : decision.action === "require_clarification"
              ? "More detail is needed"
              : grade || "Answer from the evidence found";

  return {
    kind,
    headline,
    grade,
    alerts: [...shown.alerts, ...unlistedAlerts(response, shown.alerts)],
    pieces: linkCitations(dropRepeatedSourceList(shown.body, new Set(numbers.keys())), support, numbers),
    reason: basis.reason || (withheld ? decision.reason || null : null),
    gaps: naive ? [] : gapTexts(decision),
    limitations: basis.limitations || [],
    withheldText,
    removed: claims.length
      ? `${claims.length} sentence${claims.length === 1 ? " was" : "s were"} withheld from this answer: ${reasons.join("; ")}. The withheld text is in the audit trace.`
      : null,
    verdict: withheld ? null : verdictCheck(artifact.decision_check),
    checksMissing,
    contradictions,
    disputed: contradictions.filter((c) => !c.resolved && String(c.severity).toLowerCase() === "high"),
    cited,
    other: passages.filter((p) => !numbers.has(p.chunk_id)),
    support,
    intendedUse: basis.intended_use || INTENDED_USE,
  };
}

const SOURCE_NAMES: Record<string, string> = {
  CPG: "Guideline",
  EMR: "Patient chart",
  LIT: "Literature",
  SAFETY: "Drug safety",
};

export function sourceName(passage: Passage): string {
  return SOURCE_NAMES[passage.source_type] || passage.source_type || "Source";
}

/** An answer copied into another system keeps its alerts, limits and sources. */
export function copyText(response: ChatResponse): string {
  const view = describeAnswer(response);
  const list = (title: string, items: string[]) => (items.length ? `${title}\n${items.map((i) => `- ${i}`).join("\n")}` : "");
  const limits = [
    ...view.gaps.map((gap) => `Gap in the evidence: ${gap}`),
    ...(view.gaps.length ? [GAPS_NOTE] : []),
    ...view.limitations,
    ...(view.verdict ? [view.verdict.text] : []),
    ...(view.removed ? [view.removed] : []),
    ...view.disputed.map((c) => `Sources disagree on ${facetName(c.facet)}: ${c.reason}`),
  ];
  const dating = (chunkId: string) => {
    const citation = (response.citations || []).find((c) => c.chunk_id === chunkId);
    return [
      citation?.guideline_version ? `, version ${citation.guideline_version}` : "",
      citation?.effective_date ? `, effective ${citation.effective_date}` : "",
    ].join("");
  };
  return [
    list("MEDICATION ALERTS", view.alerts),
    view.headline + (view.reason ? `: ${view.reason}` : ""),
    view.pieces.map((piece) => ("text" in piece ? piece.text : ` [${piece.cite}]`)).join(""),
    list("Limits of this answer", limits),
    view.cited.length ? `Sources\n${view.cited.map((p, i) => `[${i + 1}] ${sourceName(p)}, document ${p.doc_id}, passage ${p.chunk_id}${dating(p.chunk_id)}`).join("\n")}` : "",
    `${MEDICATION_CHECK_NOTE}\n${view.intendedUse}\nMedSwin trace ${response.trace_id || "not available"}`,
  ]
    .filter(Boolean)
    .join("\n\n");
}

/** Spoken once per change of state. Failures are announced by their own alert, so they are silent here. */
export function announcement(turn?: Pick<Turn, "status" | "stageMessage" | "response" | "interrupted">): string {
  if (turn?.status === "waiting") {
    const stage = turn.stageMessage?.replace(/[.\s]+$/, "");
    return stage ? `MedSwin is working on your question. ${stage}.` : "MedSwin is working on your question.";
  }
  if (turn?.status === "streaming") return "The answer is being written.";
  if (turn?.status === "stopped") return turn.interrupted ? "The answer was interrupted by a reload. It is incomplete." : "Stop requested. The answer is incomplete.";
  if (turn?.status !== "done") return "";
  const view = turn.response && describeAnswer(turn.response);
  if (view?.kind === "failed") return "";
  if (view?.kind === "withheld") return view.checksMissing.length ? "MedSwin did not give an answer, and some checks are missing. The reason is shown." : "MedSwin did not give an answer. The reason is shown.";
  if (view?.checksMissing.length) return "The answer is ready, but some checks are missing.";
  return "The answer is ready.";
}
