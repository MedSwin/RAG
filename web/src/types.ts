// The parts of the server's response this page reads. Every field that an older or newer server may
// leave out is optional, so a missing one is a blank on the page and never a crash.

export type Pipeline = "full" | "naive" | "two-stage" | "all";
export type SinglePipeline = Exclude<Pipeline, "all">;

export type FacetRow = {
  facet: string;
  status: string;
  threshold?: number;
  lower_confidence_bound?: number;
  required?: boolean;
};

export type Passage = {
  chunk_id: string;
  doc_id: string;
  source_type: string;
  text: string;
  calibrated_score?: number | null;
};

export type Citation = { chunk_id: string; section?: string | null; guideline_version?: string | null; effective_date?: string | null };

export type SentenceSupport = { sentence: string; chunk_id: string; support: number };

export type Contradiction = {
  facet: string;
  chunk_id_a: string;
  chunk_id_b: string;
  severity: string;
  reason: string;
  resolved?: boolean;
};

export type DecisionCheck = {
  status?: string;
  verdict?: string;
  probability?: number;
  basis?: string;
  reason?: string;
};

export type Decision = {
  passed?: boolean;
  action?: string;
  reason?: string;
  missing_facets?: string[];
  // ADR 0008. Absent on older traces, so read defensively: see gradeText and gapTexts in answer.ts.
  grade?: unknown;
  gaps?: unknown;
};

export type MedicationAlert = { kind?: string; indicator?: string; label?: string; drugs?: string[] };

export type ChatResponse = {
  answer: string;
  trace_id: string;
  session_id?: string | null;
  pipeline?: string;
  answer_artifact?: {
    rendered_text?: string;
    cited_chunk_ids?: string[];
    abstained?: boolean;
    decision_check?: DecisionCheck | null;
    sentence_support?: SentenceSupport[] | null;
  } | null;
  evidence_bundle?: { passages?: Passage[] } | null;
  degraded_mode?: Record<string, boolean>;
  uncertainty_level?: string | null;
  citations?: Citation[];
  policy_decision?: Decision | null;
  sufficiency_decision?: Decision | null;
  facet_coverage?: FacetRow[];
  facet_matrix?: { rows?: FacetRow[] } | null;
  contradictions?: Contradiction[];
  contradiction_ledger?: { pairs?: Contradiction[] } | null;
  answer_provenance?: { unsupported_claims?: { reason?: string; sentence?: string }[] } | null;
  medication_safety?: { alerts?: MedicationAlert[]; chart_passages?: number } | null;
  generator_profile?: string | null;
  retrieval_backend?: string | null;
  ranked_evidence?: unknown[];
  basis?: {
    intended_use?: string;
    decision?: string;
    reason?: string | null;
    limitations?: string[];
    inputs?: { patient_chart_used?: boolean };
  } | null;
};

export type CompareResponse = {
  query: string;
  results: Record<string, ChatResponse>;
  adjacent_diffs?: Record<string, unknown>;
};

export type ErrorKind = "error" | "rate_limited" | "offline" | "sign_in";
