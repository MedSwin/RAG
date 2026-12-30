"""Lexical retrieval with a disk-backed full-corpus BM25 path.

Small development corpora keep the legacy in-memory rank_bm25 behavior. Full
TREC-CDS evaluations use an SQLite FTS5 index created by the publication corpus
preparer. SQLite FTS5's bm25() ranking keeps the lexical stage disk-backed and
avoids loading millions of PMC chunks into Python memory on every query.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import os
import re
import sqlite3
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from rank_bm25 import BM25Okapi
except ModuleNotFoundError:
    class BM25Okapi:
        def __init__(self, corpus):
            self.corpus = corpus
            self.doc_freqs = [{token: doc.count(token) for token in set(doc)} for doc in corpus]

        def get_scores(self, query_tokens):
            query = set(query_tokens)
            return np.array(
                [float(len(query & set(doc))) / max(len(query), 1) for doc in self.corpus],
                dtype=np.float32,
            )

from app.core.config import settings
from app.core.database import get_database
from app.retrieval.filters import retrieval_filter
from app.schemas.enums import SourceType
from app.schemas.evidence import CandidatePassage


def chart_scope_sql(patient_id: Optional[str]) -> tuple[str, list[Any]]:
    """Keep shared text. A chart row is visible only for its own patient."""
    if patient_id:
        return (
            "((patient_id IS NULL OR patient_id = '') AND source_type != 'EMR') OR patient_id = ?",
            [patient_id],
        )
    return "(patient_id IS NULL OR patient_id = '') AND source_type != 'EMR'", []

logger = logging.getLogger(__name__)

CACHE_DIR = Path(settings.DATA_DIR) / "bm25"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+/-]*")
_QUERY_STOP = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "do",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "its",
    "not",
    "of",
    "on",
    "or",
    "that",
    "the",
    "these",
    "this",
    "those",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "whom",
    "why",
    "with",
}
_DOSE_WORDS = {"dose", "dosing", "mg", "tablet", "tab", "capsule", "daily"}
_GLUED_DOSE_RE = re.compile(r"\d+(?:\.\d+)?(?:mg|mcg|g|ml|units?)")
_ASA_CONTEXT_STOP = {"meeting", "conference", "society"}


def _mentions_dose(tokens: set[str]) -> bool:
    """True when the question states a dose, including a glued unit such as 100mg."""
    if tokens & _DOSE_WORDS:
        return True
    return any(_GLUED_DOSE_RE.fullmatch(token) for token in tokens)
_SAFE_ORG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_MEMORY_CACHE_MAX = 32


def _safe_org_segment(org_id: str) -> Optional[str]:
    cleaned = str(org_id or "").strip()
    if not cleaned or cleaned in {".", ".."} or ".." in cleaned:
        return None
    if not _SAFE_ORG_RE.match(cleaned):
        return None
    return cleaned


def _matching_indexes(bm25, query_tokens: List[str], limit: int) -> List[int]:
    """Keep a passage that shares a query term.

    BM25 can score that passage at zero when the term is rare in a small corpus.
    """
    query = {token for token in query_tokens if token}
    if not query or limit <= 0:
        return []
    scores = bm25.get_scores(query_tokens)
    order = np.argsort(scores)[::-1]
    kept: List[int] = []
    for idx in order:
        if len(kept) >= limit:
            break
        index = int(idx)
        freqs = bm25.doc_freqs[index] if index < len(bm25.doc_freqs) else {}
        if query.isdisjoint(freqs):
            continue
        kept.append(index)
    return kept


class LexicalRetriever:
    def __init__(self):
        self._memory: Dict[str, Dict[str, Any]] = {}
        self._error: contextvars.ContextVar = contextvars.ContextVar(f"lexical_error_{id(self)}", default=None)

    # The retriever is shared by every request, so its error must not be: a ContextVar keeps one value
    # per asyncio task, and callers await retrieve() directly, so they read their own call's error.
    @property
    def last_error(self) -> Optional[str]:
        return self._error.get()

    @last_error.setter
    def last_error(self, value: Optional[str]) -> None:
        self._error.set(value)

    def _cache_key(
        self,
        org_id: str,
        source_type_filter: Optional[SourceType],
        patient_id: Optional[str],
        constraints: Optional[Dict[str, Any]],
    ) -> str:
        payload = {
            "org_id": org_id,
            "source": source_type_filter.value if source_type_filter else None,
            "patient_id": patient_id,
            "constraints": constraints or {},
            "space": settings.active_embedding_space() if settings.CLOUD_MODE else "local",
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()

    @staticmethod
    def _fts_path(org_id: str) -> Optional[Path]:
        explicit = (os.getenv("LEXICAL_FTS_PATH") or "").strip()
        if explicit:
            if "{org_id}" in explicit:
                safe = _safe_org_segment(org_id)
                if not safe:
                    return None
                return Path(explicit.format(org_id=safe))
            return Path(explicit)
        safe = _safe_org_segment(org_id)
        if not safe:
            return None
        candidate = (CACHE_DIR / f"{safe}_fts.sqlite").resolve()
        cache_root = CACHE_DIR.resolve()
        if candidate.parent != cache_root:
            return None
        return candidate

    @staticmethod
    def _bm25_tokens(text: str) -> List[str]:
        """Tokenise a query or a passage. A sentence period stays off the word."""
        tokens = []
        folded = "".join(
            ch for ch in unicodedata.normalize("NFKD", text or "") if not unicodedata.combining(ch)
        )
        for match in _FTS_TOKEN_RE.finditer(folded.lower()):
            term = match.group(0)
            if not re.fullmatch(r"\d+(?:\.\d+)?", term):
                term = term.strip("._/+-")
            if term:
                tokens.append(term)
        return tokens

    @staticmethod
    def _fts_terms(text: str) -> List[str]:
        terms = []
        seen = set()
        for term in LexicalRetriever._bm25_tokens(text):
            if term not in seen:
                seen.add(term)
                terms.append(term)
        return terms

    @staticmethod
    def _caution_span(sentence: str) -> str:
        """Keep the caution and its drug. Trailing history words stay out."""
        from app.medswin.ledger import intervention_tokens
        from app.scoring.coverage import _QUALIFY, _ungoverned_caution

        words = (sentence or "").split()
        if len(words) <= 6:
            return " ".join(words)
        caution_at = []
        drug_at = []
        for index, word in enumerate(words):
            earlier = " ".join(words[max(0, index - 2):index])
            phrase = f"{earlier} {word}".strip()
            now = _ungoverned_caution(phrase) or bool(_QUALIFY.search(phrase))
            before = bool(earlier) and (_ungoverned_caution(earlier) or bool(_QUALIFY.search(earlier)))
            if now and not before:
                caution_at.append(index)
            if intervention_tokens(word):
                drug_at.append(index)
        if not caution_at:
            return " ".join(words[:6])
        spans = []
        for anchor in caution_at:
            nearby = [index for index in drug_at if anchor - 4 <= index <= anchor + 4]
            begin = anchor
            if (
                anchor > 0
                and words[anchor].lower().strip(".,;") == "not"
                and words[anchor - 1].lower().strip(".,;") in {"do", "should"}
            ):
                begin = anchor - 1
            end = min(len(words), anchor + 3)
            if nearby:
                if nearby[0] < anchor:
                    begin = nearby[0]
                end = nearby[-1] + 1
            spans.append((begin, end))
            covered = set(range(begin, end))
            for index in drug_at:
                if index not in covered:
                    spans.append((index, index + 1))
        merged = []
        for begin, end in sorted(spans):
            if merged and begin <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((begin, end))
        clipped = " ".join(" ".join(words[begin:end]) for begin, end in merged)
        # A clip that starts mid-sentence, or ends on a comma or a dangling word, is not readable.
        if clipped and (
            clipped[:1].islower()
            or clipped.rstrip().endswith(",")
            or re.search(r"\b(?:for|to|a|an|the|of|and|or)$", clipped.rstrip("."), re.I)
        ):
            return " ".join(words)
        return clipped

    @staticmethod
    def _caution_sentences(context: str) -> List[str]:
        """Keep caution sentences. A history sentence stays out."""
        from app.scoring.coverage import _QUALIFY, _ungoverned_caution

        sentences = re.split(r"(?<=[.!?])\s+|\n+", context or "")
        kept = []
        for sentence in sentences:
            if not sentence.strip():
                continue
            if _ungoverned_caution(sentence) or _QUALIFY.search(sentence):
                kept.append(LexicalRetriever._caution_span(sentence))
                continue
            from app.medswin.ledger import dose_span

            span = dose_span(sentence)
            if span:
                kept.append(span)
        return kept

    @staticmethod
    def _caution_terms(context: str) -> List[str]:
        """Keep terms from caution sentences. A history sentence stays out."""
        return LexicalRetriever._fts_terms(" ".join(LexicalRetriever._caution_sentences(context)))

    @staticmethod
    def _with_generics(text: str) -> str:
        """Keep the brand and add the generic name the corpus uses."""
        from app.medswin.ledger import _DRUG_ALIASES, caution_alias_tokens

        extras = []
        lowered = (text or "").lower()
        for term in LexicalRetriever._bm25_tokens(text):
            generic = _DRUG_ALIASES.get(term)
            if generic and generic not in lowered and generic not in extras:
                extras.append(generic)
        for generic in sorted(caution_alias_tokens(text)):
            if generic not in lowered and generic not in extras:
                extras.append(generic)
        tokens = set(LexicalRetriever._bm25_tokens(text))
        if _mentions_dose(tokens) and not tokens & _ASA_CONTEXT_STOP:
            from app.medswin.ledger import _SHORT_ALIASES

            for term in tokens:
                generic = _SHORT_ALIASES.get(term)
                if generic and generic not in lowered and generic not in extras:
                    extras.append(generic)
        if not extras:
            return text
        return f"{(text or '').rstrip()} {' '.join(extras)}".strip()

    @staticmethod
    def focus_query(query: str) -> str:
        """Question plus caution sentences. History filler stays out of the embedding."""
        from app.safety.risk_numbers import without_state_instructions

        raw = without_state_instructions(query or "") or (query or "")
        marker = "patient retrieval context:"
        index = raw.lower().find(marker)
        if index < 0:
            return LexicalRetriever._fit_embed_query(LexicalRetriever._with_generics(raw.strip()))
        question = raw[:index].strip()
        kept = LexicalRetriever._caution_sentences(raw[index + len(marker):])
        if not kept:
            return LexicalRetriever._fit_embed_query(LexicalRetriever._with_generics(question))
        return LexicalRetriever._fit_embed_query(
            LexicalRetriever._with_generics(
                f"{question}\n\nPatient retrieval context:\n{' '.join(kept)}"
            )
        )

    @staticmethod
    def _compact_caution_text(caution: str, limit: int) -> str:
        """Keep one warning for each drug when the caution block is too long."""
        from app.medswin.ledger import intervention_tokens
        from app.scoring.utility import _TOKENIZER

        spans = [span.strip() for span in LexicalRetriever._caution_sentences(caution) if span.strip()]
        if not spans:
            return caution
        kept: List[str] = []
        seen: set = set()

        def fits(parts: List[str]) -> bool:
            return len(_TOKENIZER.encode(" ".join(parts))) <= limit

        for span in spans:
            drugs = set(intervention_tokens(span))
            if drugs and drugs <= seen:
                continue
            if fits(kept + [span]):
                kept.append(span)
                seen |= drugs
                continue
            missing = [drug for drug in sorted(drugs - seen) if drug]
            if missing and fits(kept + missing):
                kept.extend(missing)
                seen.update(missing)
        return " ".join(kept) if kept else caution

    @staticmethod
    def _fit_embed_query(text: str) -> str:
        """Keep the chart caution inside the embedding window."""
        from app.core.config import settings
        from app.scoring.utility import _TOKENIZER

        limit = settings.MAX_SEQUENCE_LENGTH
        tokens = _TOKENIZER.encode(text or "")
        if len(tokens) <= limit:
            return text
        marker = "Patient retrieval context:"
        index = (text or "").find(marker)
        if index < 0:
            kept = [span.strip() for span in LexicalRetriever._caution_sentences(text) if span.strip()]
            caution = " ".join(kept)
            head = _TOKENIZER.decode(tokens[:limit])
            if not caution or caution.lower() in head.lower():
                return head
            caution_tokens = _TOKENIZER.encode(caution)
            if len(caution_tokens) >= limit:
                caution = LexicalRetriever._compact_caution_text(caution, limit)
                caution_tokens = _TOKENIZER.encode(caution)
                if len(caution_tokens) >= limit:
                    return _TOKENIZER.decode(caution_tokens[:limit])
            room = max(0, limit - len(caution_tokens))
            question_tokens = list(tokens)
            trimmed = _TOKENIZER.decode(question_tokens[:room]).rstrip()
            fitted = f"{trimmed}\n\n{caution}".strip() if trimmed else caution
            fitted_tokens = _TOKENIZER.encode(fitted)
            while len(fitted_tokens) > limit and question_tokens:
                question_tokens = question_tokens[:-8]
                trimmed = _TOKENIZER.decode(question_tokens).rstrip() if question_tokens else ""
                fitted = f"{trimmed}\n\n{caution}".strip() if trimmed else caution
                fitted_tokens = _TOKENIZER.encode(fitted)
                if not question_tokens:
                    break
            return fitted
        caution = text[index:]
        caution_tokens = _TOKENIZER.encode(caution)
        if len(caution_tokens) >= limit:
            caution = LexicalRetriever._compact_caution_text(caution, limit)
            caution_tokens = _TOKENIZER.encode(caution)
            if len(caution_tokens) >= limit:
                return _TOKENIZER.decode(caution_tokens[:limit])
        question_tokens = _TOKENIZER.encode(text[:index].rstrip())
        room = max(0, limit - len(caution_tokens))
        trimmed = _TOKENIZER.decode(question_tokens[:room]).rstrip()
        fitted = f"{trimmed}\n\n{caution}".strip() if trimmed else caution
        fitted_tokens = _TOKENIZER.encode(fitted)
        while len(fitted_tokens) > limit and question_tokens:
            question_tokens = question_tokens[:-8] or []
            trimmed = _TOKENIZER.decode(question_tokens).rstrip() if question_tokens else ""
            fitted = f"{trimmed}\n\n{caution}".strip() if trimmed else caution
            fitted_tokens = _TOKENIZER.encode(fitted)
            if not question_tokens:
                break
        return fitted

    @staticmethod
    def _lexical_terms(query: str) -> List[str]:
        """Caution sentences, then the question. History filler stays out."""
        raw = query or ""
        marker = "patient retrieval context:"
        index = raw.lower().find(marker)
        if index >= 0:
            question = raw[:index]
            context = raw[index + len(marker):]
        else:
            question, context = raw, ""
        from app.medswin.ledger import _DRUG_ALIASES, _SHORT_ALIASES, intervention_tokens

        caution_terms = LexicalRetriever._caution_terms(context)
        question_caution = LexicalRetriever._caution_terms(question)
        drug_terms = [term for term in caution_terms if intervention_tokens(term)]
        question_drugs = [term for term in question_caution if intervention_tokens(term)]
        other_terms = [term for term in caution_terms if term not in set(drug_terms)]
        question_other = [term for term in question_caution if term not in set(question_drugs)]
        ordered = (
            drug_terms
            + question_drugs
            + other_terms[:32]
            + question_other[:32]
            + LexicalRetriever._fts_terms(question)
        )
        caution_term_set = set(caution_terms) | set(question_caution)
        chosen = []
        seen = set()
        for term in ordered:
            if term in _QUERY_STOP:
                continue
            if term in seen:
                continue
            seen.add(term)
            chosen.append(term)
            generic = _DRUG_ALIASES.get(term)
            if generic is None and _SHORT_ALIASES.get(term):
                question_tokens = set(LexicalRetriever._bm25_tokens(question))
                if term in caution_term_set or (
                    _mentions_dose(question_tokens) and not question_tokens & _ASA_CONTEXT_STOP
                ):
                    generic = _SHORT_ALIASES.get(term)
            if generic and generic not in seen and generic not in _QUERY_STOP and len(chosen) < 64:
                seen.add(generic)
                chosen.append(generic)
            if len(chosen) >= 64:
                break
        return chosen

    @staticmethod
    def _fts_query(query: str) -> str:
        """Keep chart-caution terms when the question already fills the term cap."""
        # Legacy BM25 is an any-term scorer, so use OR rather than requiring all
        # clinical terms to occur in one passage.
        return " OR ".join(f'"{term}"' for term in LexicalRetriever._lexical_terms(query))

    async def _fts_candidates(
        self,
        query: str,
        org_id: str,
        k: int,
        source_type_filter: Optional[SourceType],
        patient_id: Optional[str],
        constraints: Optional[Dict[str, Any]],
    ) -> Optional[List[CandidatePassage]]:
        path = self._fts_path(org_id)
        if path is None or not path.exists():
            return None
        match_query = self._fts_query(query)
        if not match_query:
            return []

        where = ["chunks_fts MATCH ?", "org_id = ?"]
        params: list[Any] = [match_query, org_id]
        if source_type_filter is not None:
            where.append("source_type = ?")
            params.append(source_type_filter.value)
        scope_sql, scope_params = chart_scope_sql(patient_id)
        where.append(scope_sql)
        params.extend(scope_params)
        source_policy = str((constraints or {}).get("source_policy") or "ANY").upper()
        if source_type_filter is None and source_policy.endswith("_ONLY"):
            source = source_policy.removesuffix("_ONLY")
            if source in {"CPG", "EMR", "LIT", "SAFETY"}:
                where.append("source_type = ?")
                params.append(source)

        oversample = max(k, min(max(k * 20, 100), 2000))
        params.append(oversample)
        sql = (
            "SELECT chunk_id, -bm25(chunks_fts) AS score "
            "FROM chunks_fts WHERE " + " AND ".join(where) + " "
            "ORDER BY bm25(chunks_fts) ASC LIMIT ?"
        )
        try:
            conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
            try:
                rows = conn.execute(sql, params).fetchall()
            finally:
                conn.close()
        except Exception as exc:  # noqa: BLE001
            logger.error("FTS5 BM25 query failed for %s: %s", path, exc)
            raise
        if not rows:
            return []

        score_map = {str(chunk_id): float(score or 0.0) for chunk_id, score in rows}
        ordered_ids = [str(chunk_id) for chunk_id, _score in rows]
        db = get_database()
        filter_dict = retrieval_filter(org_id, source_type_filter, patient_id, constraints)
        filter_dict["chunk_id"] = {"$in": ordered_ids}
        chunks = await db.chunks.find(filter_dict).to_list(length=oversample)
        chunk_map = {str(chunk.get("chunk_id")): chunk for chunk in chunks if chunk.get("chunk_id")}

        candidates: List[CandidatePassage] = []
        for chunk_id in ordered_ids:
            chunk = chunk_map.get(chunk_id)
            if not chunk:
                continue
            try:
                source_type = SourceType(chunk.get("source_type", "LIT"))
            except ValueError:
                source_type = SourceType.LIT
            candidates.append(
                CandidatePassage(
                    chunk_id=chunk_id,
                    doc_id=chunk.get("doc_id", ""),
                    source_type=source_type,
                    text=chunk.get("text", chunk.get("content", "")),
                    patient_id=chunk.get("patient_id") or None,
                    section=chunk.get("section"),
                    offset_start=chunk.get("offset_start"),
                    offset_end=chunk.get("offset_end"),
                    metadata=chunk.get("metadata", {}),
                    token_count=chunk.get("token_count") or chunk.get("metadata", {}).get("token_count"),
                    evidence_grade_score=(chunk.get("evidence_grade") or {}).get("score")
                    if isinstance(chunk.get("evidence_grade"), dict)
                    else None,
                    lexical_score=score_map.get(chunk_id, 0.0),
                    retrieved_by=["lexical_bm25_fts5"],
                )
            )
            if len(candidates) >= k:
                break
        return candidates

    async def _get_bundle(
        self,
        org_id: str,
        source_type_filter: Optional[SourceType],
        patient_id: Optional[str],
        constraints: Optional[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        key = self._cache_key(org_id, source_type_filter, patient_id, constraints)
        if key in self._memory:
            return self._memory[key]

        db = get_database()
        filter_dict = retrieval_filter(org_id, source_type_filter, patient_id, constraints)
        # Fail closed on publication-sized corpora if the disk BM25 artifact was
        # not prepared; silently materializing millions of tokens is not valid.
        in_memory_cap = int(os.getenv("LEXICAL_IN_MEMORY_MAX_CHUNKS", "100000"))
        count = await db.chunks.count_documents(filter_dict, limit=in_memory_cap + 1)
        if count > in_memory_cap:
            raise RuntimeError(
                f"Disk BM25 index {self._fts_path(org_id)} is required for {count}+ chunks; "
                "run python3 -m benchmarks.trec_cds2016.prepare.runtime"
            )
        chunks = await db.chunks.find(
            filter_dict,
            {"chunk_id": 1, "text": 1, "content": 1, "tokenized_text": 1},
        ).to_list(length=in_memory_cap)
        if not chunks:
            return None
        chunk_ids: List[str] = []
        tokenized = []
        for chunk in chunks:
            cid = chunk.get("chunk_id")
            if not cid:
                continue
            chunk_ids.append(cid)
            if chunk.get("tokenized_text"):
                tokenized.append(LexicalRetriever._bm25_tokens(" ".join(str(token) for token in chunk["tokenized_text"])))
            else:
                text = chunk.get("text") or chunk.get("content", "")
                tokenized.append(LexicalRetriever._bm25_tokens(text))
        bm25 = BM25Okapi(tokenized)
        bundle = {"bm25": bm25, "chunk_ids": chunk_ids}
        if len(self._memory) >= _MEMORY_CACHE_MAX:
            self._memory.pop(next(iter(self._memory)))
        self._memory[key] = bundle
        return bundle

    async def retrieve(
        self,
        query: str,
        org_id: str,
        k: int,
        source_type_filter: Optional[SourceType] = None,
        patient_id: Optional[str] = None,
        constraints: Optional[Dict[str, Any]] = None,
    ) -> List[CandidatePassage]:
        self.last_error = None
        from app.safety.risk_numbers import without_state_instructions

        query = without_state_instructions(query) or query
        try:
            full_corpus = await self._fts_candidates(
                query, org_id, k, source_type_filter, patient_id, constraints
            )
            if full_corpus is not None:
                return full_corpus

            bundle = await self._get_bundle(org_id, source_type_filter, patient_id, constraints)
            if not bundle:
                return []
            bm25 = bundle["bm25"]
            chunk_ids = bundle["chunk_ids"]
            query_tokens = self._lexical_terms(query)
            score_values = bm25.get_scores(query_tokens)
            top_indices = _matching_indexes(bm25, query_tokens, k)
            selected_ids = [chunk_ids[idx] for idx in top_indices if idx < len(chunk_ids)]
            if not selected_ids:
                return []
            db = get_database()
            filter_dict = retrieval_filter(org_id, source_type_filter, patient_id, constraints)
            filter_dict["chunk_id"] = {"$in": selected_ids}
            chunks = await db.chunks.find(filter_dict).to_list(length=len(selected_ids))
            chunk_map = {c["chunk_id"]: c for c in chunks if c.get("chunk_id")}
            candidates = []
            for idx in top_indices:
                if idx >= len(chunk_ids):
                    continue
                chunk = chunk_map.get(chunk_ids[int(idx)])
                if not chunk:
                    continue
                try:
                    source_type = SourceType(chunk.get("source_type", "CPG"))
                except ValueError:
                    source_type = SourceType.LIT
                candidates.append(
                    CandidatePassage(
                        chunk_id=chunk["chunk_id"],
                        doc_id=chunk.get("doc_id", ""),
                        source_type=source_type,
                        text=chunk.get("text", chunk.get("content", "")),
                        section=chunk.get("section"),
                        offset_start=chunk.get("offset_start"),
                        offset_end=chunk.get("offset_end"),
                        metadata=chunk.get("metadata", {}),
                        token_count=chunk.get("token_count") or chunk.get("metadata", {}).get("token_count"),
                        evidence_grade_score=(chunk.get("evidence_grade") or {}).get("score")
                        if isinstance(chunk.get("evidence_grade"), dict)
                        else None,
                        lexical_score=float(score_values[int(idx)]),
                        retrieved_by=["lexical"],
                    )
                )
            return candidates
        except Exception as exc:  # noqa: BLE001
            logger.error("Lexical retrieval failed: %s", exc)
            self.last_error = f"Lexical retrieval failed: {type(exc).__name__}"
            return []
