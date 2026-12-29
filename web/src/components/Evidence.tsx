import { useState } from "react";
import { evidenceLabel, facetName, sourceName, type AnswerView } from "../answer.ts";
import { getTrace } from "../api.ts";
import type { ChatResponse, Citation, Passage } from "../types.ts";
import { Icon, type IconName } from "./Icon.tsx";

const SOURCE_ICONS: Record<string, IconName> = { CPG: "book", EMR: "chart", LIT: "flask", SAFETY: "pill" };

const SourceMark = ({ passage }: { passage: Passage }) => <Icon name={SOURCE_ICONS[passage.source_type] || "file"} />;

export const sourceId = (scope: string, n: number) => `${scope}-source-${n}`;

/** Open the cited passage and move to it; the browser's own #link would leave it folded. */
export function openSource(id: string) {
  const source = document.getElementById(id);
  if (!(source instanceof HTMLDetailsElement)) return;
  source.open = true;
  source.scrollIntoView({ block: "center" });
  source.querySelector("summary")?.focus({ preventScroll: true });
}

function passageFacts(passage: Passage, citation?: Citation): string {
  return [
    `Document ${passage.doc_id}`,
    citation?.section,
    citation?.guideline_version ? `v${citation.guideline_version}` : "",
    citation?.effective_date ? `effective ${citation.effective_date}` : "",
  ]
    .filter(Boolean)
    .join(" · ");
}

const citationFor = (response: ChatResponse, id: string) => (response.citations || []).find((c) => c.chunk_id === id);

/** The passages the answer cites, numbered to match the links in the text. */
export function Sources({ view, response, scope }: { view: AnswerView; response: ChatResponse; scope: string }) {
  if (!view.cited.length) return null;
  return (
    <section className="sources" aria-label="Sources">
      <h3>
        <Icon name="book" />
        Sources
      </h3>
      {view.cited.map((passage, i) => (
        <details key={passage.chunk_id} className="source" id={sourceId(scope, i + 1)}>
          <summary>
            <span className="number">{i + 1}</span>
            <SourceMark passage={passage} />
            <span>
              <strong>{sourceName(passage)}</strong> <span className="meta">{passageFacts(passage, citationFor(response, passage.chunk_id))}</span>
            </span>
          </summary>
          <blockquote>{passage.text}</blockquote>
        </details>
      ))}
    </section>
  );
}

/** The stored trace is fetched only when someone opens it. */
function AuditTrace({ response, orgId }: { response: ChatResponse; orgId: string }) {
  const [trace, setTrace] = useState<unknown>(null);
  const [state, setState] = useState<"closed" | "loading" | "loaded" | "failed">("closed");

  async function load() {
    setState("loading");
    try {
      setTrace(await getTrace(response.trace_id, orgId));
      setState("loaded");
    } catch {
      setState("failed");
    }
  }

  return (
    <details
      onToggle={(e) => {
        if (e.currentTarget.open && (state === "closed" || state === "failed") && response.trace_id) void load();
      }}
    >
      <summary>
        <Icon name="history" />
        Full audit record
      </summary>
      {state === "loading" ? <p className="meta">Loading the stored trace…</p> : null}
      {state === "failed" ? <p className="meta">The stored trace could not be loaded. This is the response the page received.</p> : null}
      {state !== "loading" ? (
        <pre tabIndex={0} aria-label="Audit record">
          {JSON.stringify(trace ?? response, null, 2)}
        </pre>
      ) : null}
    </details>
  );
}

export function EvidenceAndChecks({ view, response, orgId }: { view: AnswerView; response: ChatResponse; orgId: string }) {
  const facets = response.facet_coverage?.length ? response.facet_coverage : response.facet_matrix?.rows || [];
  const naive = response.pipeline === "naive";
  const total = view.cited.length + view.other.length;
  return (
    <details className="fold evidence">
      <summary>
        <Icon name="search" />
        Evidence and checks
      </summary>

      {view.support.length ? (
        <section>
          <h4>
            <Icon name="quote" />
            Which passage backs each statement
          </h4>
          <ul>
            {view.support.map((s, i) => (
              <li key={`${s.chunk_id}-${i}`}>
                “{s.sentence}” <span className="meta">{s.chunk_id} · claim check {Number(s.support).toFixed(2)}</span>
              </li>
            ))}
          </ul>
        </section>
      ) : null}

      <section>
        <h4>
            <Icon name="table" />
            Facet coverage
          </h4>
        {facets.length ? (
          <div className="table-wrap" tabIndex={0} role="region" aria-label="Facet coverage table">
            <table>
              <thead>
                <tr>
                  <th scope="col">Facet</th>
                  <th scope="col">Status</th>
                  <th scope="col">Coverage</th>
                  <th scope="col">Needs</th>
                </tr>
              </thead>
              <tbody>
                {facets.map((row) => (
                  <tr key={row.facet}>
                    <th scope="row">
                      {facetName(row.facet)}
                      {row.required ? " (required)" : ""}
                    </th>
                    <td>{facetName(row.status)}</td>
                    <td>
                      {(row.lower_confidence_bound ?? 0).toFixed(2)}
                      <span className="bar" aria-hidden="true">
                        <i style={{ width: `${Math.min(1, Math.max(0, row.lower_confidence_bound ?? 0)) * 100}%` }} />
                        {row.threshold != null ? <b style={{ left: `${Math.min(1, row.threshold) * 100}%` }} /> : null}
                      </span>
                    </td>
                    <td>{row.threshold != null ? row.threshold.toFixed(2) : "not set"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="meta">{naive ? "Naive RAG does not score facets." : "No facet rows."}</p>
        )}
      </section>

      <section>
        <h4>
            <Icon name="split" />
            Contradiction ledger
          </h4>
        {view.contradictions.length ? (
          <ul>
            {view.contradictions.map((c, i) => (
              <li key={i}>
                <strong>
                  {facetName(c.facet)}: {c.severity}, {c.resolved ? "resolved" : "unresolved"}
                </strong>
                . {c.reason}{" "}
                <span className="meta">
                  {evidenceLabel(c.chunk_id_a)} and {evidenceLabel(c.chunk_id_b)}
                </span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="meta">No contradictions recorded.</p>
        )}
      </section>

      <section>
        <h4>
            <Icon name="file" />
            Passages
          </h4>
        <p className="meta">
          {total === 0
            ? "No passages retrieved."
            : view.kind === "withheld"
              ? `${total} retrieved; none used, because the answer was withheld.`
              : `${view.cited.length} cited of ${total} retrieved.`}
        </p>
        {view.cited.length ? (
          <ul>
            {view.cited.map((p, i) => (
              <li key={p.chunk_id}>
                Source {i + 1}: {p.chunk_id} <span className="meta">relevance {relevance(p)}</span>
              </li>
            ))}
          </ul>
        ) : null}
        {view.other.length ? (
          <details>
            <summary>
              {view.kind === "withheld" ? "Retrieved, not used" : "Retrieved, not cited"} ({view.other.length})
            </summary>
            {view.other.map((p) => (
              <div className="passage" key={p.chunk_id}>
                <strong>{sourceName(p)}</strong>{" "}
                <span className="meta">
                  {passageFacts(p, citationFor(response, p.chunk_id))} · {p.chunk_id} · relevance {relevance(p)}
                </span>
                <blockquote>{p.text}</blockquote>
              </div>
            ))}
          </details>
        ) : null}
      </section>

      <section>
        <h4>
            <Icon name="history" />
            Audit trace
          </h4>
        <p className="meta">
          Trace {response.trace_id || "not available"} · pipeline {response.pipeline || "not stated"} · generator{" "}
          {response.generator_profile || "not stated"} · retrieval {response.retrieval_backend || "not stated"} · ranked{" "}
          {(response.ranked_evidence || []).length} · abstained {response.answer_artifact?.abstained ? "yes" : "no"}
        </p>
        <AuditTrace response={response} orgId={orgId} />
      </section>
    </details>
  );
}

const relevance = (p: Passage) => (p.calibrated_score == null ? "not scored" : p.calibrated_score.toFixed(2));
