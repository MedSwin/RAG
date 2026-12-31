"""LLM client adapter for Bedrock, Foundry, and the local MedSwin server."""

import asyncio
import json
import httpx
import logging
import os
from typing import AsyncIterator, List, Dict, Any, Optional

from app.core.config import settings
from app.safety.patient_text import last_check
from app.services.adapters.limiter import request_with_model_rate_limit
from app.services.prompts.structured import JSON_SCHEMA_SYSTEM, schema_instruction

logger = logging.getLogger(__name__)

MEDSWIN_MODEL_ID = "MedSwin/MedSwin-DaRE-TIES-KD-0.7"
# A hosted generation waits at most this long for a provider cooldown. A longer cooldown fails the
# answer at once, so the chat slot is freed and the orchestrator abstains (REL-01).
GENERATION_MAX_COOLDOWN_WAIT_S = 30.0


def _generation_backend() -> str:
    # Process-level override is intentional: the strict matrix swaps generator
    # profiles between API subprocesses while using the same cloud retrieval
    # configuration. Direct uvicorn/.env launches use the first-class setting.
    return settings.resolved_generation_backend()


def _default_max_tokens() -> Optional[int]:
    """Return an optional shared generation cap.

    system-eval sets this value for both generator profiles. This prevents
    Foundry GPT from receiving a larger output allowance than the local MedSwin
    model merely because one backend has a larger context window. Ordinary
    application behavior remains uncapped when the variable is absent/zero.
    Bedrock still applies BEDROCK_MAX_OUTPUT_TOKENS.
    """
    raw = (os.getenv("LLM_DEFAULT_MAX_TOKENS") or "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        raise ValueError("LLM_DEFAULT_MAX_TOKENS must be an integer")
    return value if value > 0 else None


def _estimate_tokens(text: str) -> int:
    """Conservative token estimate: characters over three, or word pieces."""
    if not text:
        return 0
    word_pieces = 0
    for word in text.split():
        word_pieces += max(1, (len(word) + 3) // 4)
    return max(len(text) // 3, word_pieces)


def _estimate_message_tokens(messages: List[Dict[str, Any]]) -> int:
    return _estimate_tokens("\n".join(str(message.get("content") or "") for message in messages))


def _clamp_local_completion_tokens(requested: int, prompt_tokens: int) -> int:
    """Keep prompt tokens plus completion inside 1,980. Floor is 96 when it fits."""
    room = 1980 - max(0, prompt_tokens)
    if room >= 96:
        capped = min(requested, room)
        if requested >= 96:
            return max(96, capped)
        return max(1, capped)
    if room > 0:
        return room
    return 1


def _redact_local_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Drop a phone, an email, an MRN, or a labelled date of birth before MedSwin."""
    from app.services.medswin.governance import redact_phi_text

    redacted: List[Dict[str, Any]] = []
    for message in messages:
        item = dict(message)
        content = item.get("content")
        if isinstance(content, str):
            item["content"] = redact_phi_text(content)
        redacted.append(item)
    return redacted


# Character caps for the local answer schema. With the keys they keep a reply near 360 tokens,
# inside the 384-token completion budget, so a constrained reply always closes its JSON.
_LOCAL_STRING_CAPS = {"answer": 300, "ideal_answer": 200, "uncertainty": 60}
_LOCAL_ITEM_CAP = 100
_LOCAL_MAX_ITEMS = 2


def local_answer_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    """The answer schema with length limits and no extra keys, for constrained local decoding."""
    props: Dict[str, Any] = {}
    for name, spec in (schema.get("properties") or {}).items():
        spec = dict(spec or {})
        kind = spec.get("type")
        if not spec:
            # exact_answer is untyped: a short phrase, or a short list for list questions.
            spec = {"anyOf": [
                {"type": "string", "minLength": 1, "maxLength": 120},
                {"type": "array", "items": {"type": "string", "minLength": 1, "maxLength": 80}, "minItems": 1, "maxItems": 5},
            ]}
        elif kind == "string":
            spec.setdefault("maxLength", _LOCAL_STRING_CAPS.get(name, _LOCAL_ITEM_CAP))
        elif kind == "array":
            spec["maxItems"] = 3 if name == "evidence_used" else _LOCAL_MAX_ITEMS
            if name == "evidence_used":
                spec["items"] = {
                    "type": "object",
                    "properties": {"chunk_id": {"type": "string", "maxLength": 48}, "use": {"type": "string", "maxLength": 24}},
                    "required": ["chunk_id"],
                    "additionalProperties": False,
                }
            elif (spec.get("items") or {}).get("type") == "string":
                spec["items"] = {"type": "string", "maxLength": _LOCAL_ITEM_CAP}
        props[name] = spec
    return {"type": "object", "properties": props, "required": list(schema.get("required") or []), "additionalProperties": False}


def fit_local_messages(messages: List[Dict[str, Any]], completion_tokens: int) -> List[Dict[str, Any]]:
    """Shrink the last user message until the prompt leaves room for the completion."""
    fitted = [dict(message) for message in messages]
    requested = max(1, int(completion_tokens))
    floor = 96 if requested >= 96 else requested
    for budget in (requested, floor, 1):
        if _shrink_user_message(fitted, 1980 - budget):
            return fitted
    return fitted


def _drug_bearing(body: str) -> str:
    """Keep the words around a named drug. A history run stays out."""
    from app.medswin.ledger import intervention_tokens

    words = (body or "").split()
    spans = []
    for index, word in enumerate(words):
        if not intervention_tokens(word):
            continue
        spans.append((max(0, index - 12), min(len(words), index + 1)))
    if not spans:
        return ""
    merged = []
    for begin, end in spans:
        if merged and begin <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((begin, end))
    return " ".join(" ".join(words[begin:end]) for begin, end in merged)


def _with_named_drugs(kept: str, body: str, room: int) -> str:
    """Keep each named drug when the head cut would drop it."""
    from app.medswin.ledger import intervention_tokens

    if room <= 0:
        return ""
    drugs = sorted(intervention_tokens(body))
    source = (kept or "").strip()
    if not drugs:
        return source if len(source) <= room else source[:room].rstrip()

    def _fitted(prefix_len: int) -> str:
        prefix = source[:prefix_len].rstrip() if prefix_len > 0 else ""
        missing = [drug for drug in drugs if drug not in prefix.lower()]
        tail = (" " + " ".join(missing)) if missing else ""
        return f"{prefix}{tail}".strip()

    names = []
    for drug in drugs:
        trial = " ".join(names + [drug])
        if len(trial) > room:
            break
        names.append(drug)
    best = " ".join(names)
    if len(" ".join(drugs)) <= room:
        low = 0
        high = min(len(source), room)
        while low <= high:
            mid = (low + high) // 2
            candidate = _fitted(mid)
            if len(candidate) <= room and all(drug in candidate.lower() for drug in drugs):
                best = candidate
                low = mid + 1
            else:
                high = mid - 1
    return best


def _head_words(text: str, room: int) -> str:
    """The first room characters of text, cut back to a whole word."""
    text = " ".join((text or "").split())
    if len(text) <= room:
        return text
    cut = text[:room]
    space = cut.rfind(" ")
    return (cut[:space] if space > room // 2 else cut).rstrip(" ,;:")


def _tail_words(text: str, room: int) -> str:
    """The last room characters of text, cut forward to a whole word."""
    text = " ".join((text or "").split())
    if len(text) <= room:
        return text
    cut = text[-room:]
    space = cut.find(" ")
    return cut[space + 1:] if 0 <= space < room // 2 else cut


def _fit_block(text: str, width: int) -> str:
    """Keep a caution span when a prefix cut would drop its drug."""
    if width <= 0 or not text:
        return ""
    if len(text) <= width:
        return text
    header = ""
    gap = ""
    body = text
    if "\n" in text:
        first, rest = text.split("\n", 1)
        if first.startswith("[") and first.endswith("]"):
            header, gap, body = first, "\n", rest
    elif text.startswith("[") and "]" in text:
        bracket, rest = text.split("]", 1)
        header, gap, body = f"{bracket}]", " ", rest.lstrip()
    from app.retrieval.lexical import LexicalRetriever

    spans = [span.strip() for span in LexicalRetriever._caution_sentences(body) if span.strip()]
    prefix = f"{header}{gap}" if header else ""
    room = width - len(prefix)
    if not spans:
        # Ordinary evidence: keep its opening words, plus the words leading up to any named drug
        # the cut would drop (a recommendation can sit after a long history). Keeping only the
        # drug names left bare word lists: any "-statin" word counts as a drug, so "angiostatin
        # endostatin" was all the 7B saw of an abstract that answered the question.
        from app.medswin.ledger import intervention_tokens

        room = max(room, 8)
        head = _head_words(body, room)
        missing = [drug for drug in intervention_tokens(body) if drug not in head.lower()]
        tail = _tail_words(_drug_bearing(body), max(8, room - 24)) if missing else ""
        if tail:
            head = _head_words(body, room - len(tail) - 3)
            return f"{prefix}{head} … {tail}".strip() if head else f"{prefix}{tail}".strip()
        return f"{prefix}{head}".strip()
    kept = " ".join(spans)
    if room < 8:
        extra = _with_named_drugs(kept, body, 80)
        if extra:
            return f"{prefix}{extra}".strip()
        return text[:width]
    return prefix + _with_named_drugs(kept, body, room)


def _chart_block(content: str, width: int) -> str:
    marker = "Patient chart:\n"
    if marker not in content:
        return ""
    tail = content.split(marker, 1)[1]
    stop = len(tail)
    for header in ("\n\nFacet coverage:", "\n\nEvidence:", "\n\nSafety notes:", "\n\nValid chunk_ids:"):
        index = tail.find(header)
        if index >= 0:
            stop = min(stop, index)
    block = tail[:stop].strip()
    if not block:
        return ""
    return f"{marker}{_fit_block(block, width)}"


def _keep_drug_blocks(blocks: List[str], limit: int = 12) -> List[str]:
    """Keep one block for each drug. A repeated warning does not fill the list."""
    from app.agents.base import _make_room_for_new_drug

    kept: List[str] = []
    for block in blocks:
        if len(kept) >= limit:
            kept = [
                item[0]
                for item in _make_room_for_new_drug(
                    [(item,) for item in kept],
                    lambda item: item[0],
                    block,
                    True,
                )
            ]
        if len(kept) >= limit:
            continue
        kept.append(block)
    return kept


def _evidence_heads(content: str, width: int) -> str:
    if "Evidence:\n" not in content:
        return ""
    evidence = content.split("Evidence:\n", 1)[1]
    for header in ("\n\nValid chunk_ids:", "\n\nSafety notes:"):
        if header in evidence:
            evidence = evidence.split(header, 1)[0]
    blocks = []
    for block in evidence.split("\n\n"):
        text = block.strip()
        if text:
            blocks.append(_fit_block(text, width))
    blocks = _keep_drug_blocks(blocks)
    if not blocks:
        return ""
    return "Evidence:\n" + "\n\n".join(blocks)


def _passage_heads(content: str, width: int) -> str:
    """Keep the head of each shared passage. A later caution stays in its own head."""
    marker = "Shared Evidence Passages:\n"
    if marker not in content:
        return ""
    body = content.split(marker, 1)[1]
    for stop in ("\n\nSpecialist Instructions:\n", "\n\nPatient chart:\n", "\n\nQuery:"):
        index = body.find(stop)
        if index >= 0:
            body = body[:index]
    blocks = []
    for block in body.split("\n\n"):
        text = block.strip()
        if text:
            blocks.append(_fit_block(text, width))
    blocks = _keep_drug_blocks(blocks)
    if not blocks:
        return ""
    return marker + "\n\n".join(blocks)


def _fit_caution_chars(spans: List[str], limit: int) -> str:
    """Keep one short warning for each drug inside the question line."""
    from app.medswin.ledger import intervention_tokens

    drugs: List[str] = []
    seen: set = set()
    for span in spans:
        for token in span.split():
            for drug in intervention_tokens(token.strip(".,;:")):
                if drug not in seen:
                    seen.add(drug)
                    drugs.append(drug)
    if not drugs:
        return " ".join(spans)[:limit]
    short = " ".join(f"Avoid {drug}" for drug in drugs)
    if len(short) <= limit:
        return short
    kept: List[str] = []
    for drug in drugs:
        trial = " ".join(kept + [drug])
        if len(trial) > limit:
            break
        kept.append(drug)
    return " ".join(kept)


def _clip_question(text: str, limit: int = 240) -> str:
    """Keep a warning when a long question is cut."""
    raw = " ".join((text or "").split())
    if len(raw) <= limit:
        return raw
    from app.retrieval.lexical import LexicalRetriever

    kept = []
    for span in LexicalRetriever._caution_sentences(raw):
        span = span.strip()
        if span and span not in kept:
            kept.append(span)
    caution = " ".join(kept)
    if len(caution) > limit:
        caution = _fit_caution_chars(kept, limit) or caution[:limit]
    head = raw[:limit]
    if not caution or caution.lower() in head.lower():
        return head
    if len(caution) >= limit:
        return caution[:limit]
    return f"{raw[: limit - len(caution) - 1].rstrip()} {caution}".strip()


def _query_line(content: str) -> str:
    if "Query:" not in content:
        return ""
    rest = content.split("Query:", 1)[1]
    stop = len(rest)
    for header in ("\n\nPatient chart:", "\n\nFacet coverage:", "\n\nEvidence:"):
        index = rest.find(header)
        if index >= 0:
            stop = min(stop, index)
    body = _clip_question(rest[:stop], 233)
    return f"Query: {body}".strip()


def _specialist_tail(content: str, kept: str) -> str:
    """Keep the specialist role and the citation list. Drop a pasted history note."""
    mark = "\n\nSpecialist Instructions:\n"
    if mark not in content:
        return ""
    tail = content.split(mark, 1)[1].strip()
    if "Valid chunk_ids:" not in tail:
        role = tail.split("Query:", 1)[0].strip()
        return f"Specialist Instructions:\n{role[:400]}" if role else ""
    before, after = tail.split("Valid chunk_ids:", 1)
    role = before.split("Query:", 1)[0].strip()
    line, rest = (after.split("\n", 1) + [""])[:2]
    ids = []
    for chunk_id in line.split(","):
        chunk_id = chunk_id.strip()
        if chunk_id and (f"[{chunk_id}|" in kept or f"[{chunk_id}]" in kept):
            ids.append(chunk_id)
    cite = rest.strip().split("\n", 1)[0].strip()
    parts = ["Specialist Instructions:"]
    if role:
        parts.append(role[:400])
    parts.append("Valid chunk_ids: " + ", ".join(ids))
    if cite:
        parts.append(cite[:240])
    return "\n".join(parts)


def _compact_user_message(content: str, width: int) -> str:
    """Keep the chart and each passage head. Drop the history tail."""
    chart = _chart_block(content, width)
    evidence = _evidence_heads(content, width)
    passages = _passage_heads(content, width)
    if not chart and not evidence and not passages:
        return content[: max(80, len(content) // 2)]
    if passages:
        question = _query_line(content)
    elif "Patient chart:\n" in content:
        question = _clip_question(content.split("Patient chart:\n", 1)[0])
    elif "Evidence:\n" in content:
        question = _clip_question(content.split("Evidence:\n", 1)[0])
    else:
        question = _clip_question(content)
    parts = [part for part in (passages, question, chart, evidence) if part]
    kept = "\n\n".join(parts)
    tail = _specialist_tail(content, kept)
    if tail:
        return f"{kept}\n\n{tail}" if kept else tail
    return kept


def _shrink_user_message(messages: List[Dict[str, Any]], prompt_budget: int) -> bool:
    width = 480
    for _ in range(16):
        if _estimate_message_tokens(messages) <= prompt_budget:
            return True
        indexes = [index for index, message in enumerate(messages) if message.get("role") == "user"]
        if not indexes:
            return False
        index = indexes[-1]
        content = str(messages[index].get("content") or "")
        if len(content) <= 80:
            return False
        if (
            "Patient chart:" in content
            or "Evidence:\n" in content
            or "Shared Evidence Passages:\n" in content
        ):
            # Shrink gently: halving overshot, leaving about half the room unused and the evidence cut
            # to a few words.
            width = max(80, (width * 3) // 4)
            messages[index]["content"] = _compact_user_message(content, width)
            continue
        messages[index]["content"] = content[: max(80, len(content) // 2)]
    return _estimate_message_tokens(messages) <= prompt_budget


def _schema_already_in_messages(messages: List[Dict[str, Any]], local_budget: bool) -> bool:
    """A second schema block wastes the 2,048-token window."""
    for message in messages:
        if message.get("role") != "system":
            continue
        content = str(message.get("content") or "")
        if JSON_SCHEMA_SYSTEM in content:
            return True
        if local_budget and "Return one JSON object" in content:
            return True
    return False


class LLMClient:
    """Client for OpenAI-compatible LLM endpoints.

    Retrieval can remain in CLOUD_MODE while generation is switched between the
    local MedSwin 7B server and the cloud model. The cloud model is GPT-6 Luna
    on Bedrock, or the Foundry deployment when CLOUD_PROVIDER=foundry.
    """

    def __init__(
        self,
        base_url: str,
        timeout: int = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        settings.enforce_local_models()
        self.backend = _generation_backend()
        if self.backend == "medswin_local":
            base_url = os.getenv("MEDSWIN_LLM_URL") or settings.MEDSWIN_LLM_URL
            model = os.getenv("MEDSWIN_LLM_MODEL") or settings.MEDSWIN_LLM_MODEL or MEDSWIN_MODEL_ID
            api_key = None
        elif self.backend == "bedrock":
            base_url = f"bedrock://{settings.AWS_BEDROCK_REGION}"
            model = os.getenv("BEDROCK_CHAT_MODEL") or settings.BEDROCK_CHAT_MODEL or model
            api_key = None
        elif self.backend == "openai_compat":
            base_url = settings.openai_compat_chat_url()
            model = settings.openai_compat_model() or model
            api_key = settings.openai_compat_api_key()
            if not base_url or not api_key:
                raise ValueError(
                    "GENERATION_BACKEND=openai_compat needs OPENAI_COMPAT_BASE_URL and "
                    "OPENAI_COMPAT_API_KEY (or FREE_ROUTER_API_URL and FREE_ROUTER_API_KEY)."
                )
        elif self.backend == "foundry":
            model = os.getenv("FOUNDRY_MODEL") or settings.active_generation_model() or model
            api_key = api_key or settings.AZURE_AI_FOUNDRY_API_KEY
            if settings.CLOUD_MODE:
                base_url = settings.cloud_chat_url()

        self.base_url = base_url
        default_timeout = settings.MEDSWIN_LLM_TIMEOUT_S if self.backend == "medswin_local" else settings.LLM_TIMEOUT_S
        self.timeout = timeout or max(default_timeout, settings.LLM_TIMEOUT_S)
        self.model = model or (settings.active_generation_model() if settings.CLOUD_MODE else "default")
        self.api_key = api_key
        self.client = httpx.AsyncClient(timeout=self.timeout)
        self.rate_limit_key = f"llm:{self.backend}:{self.base_url}:{self.model}"

    async def call_llm(
        self,
        messages: List[Dict[str, str]],
        json_schema: Optional[Dict[str, Any]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if temperature is None:
            temperature = settings.GENERATION_TEMPERATURE
        local_budget = self.backend in {"medswin_local", "local_http"} and (
            not settings.CLOUD_MODE or self.backend == "medswin_local"
        )
        if local_budget:
            messages = _redact_local_messages(messages)
        else:
            messages = last_check(messages)
        payload = {"model": self.model, "messages": messages}
        if not self.model.lower().startswith("gpt-5"):
            payload["temperature"] = temperature

        supplied_max_tokens = max_tokens if max_tokens is not None else _default_max_tokens()
        if local_budget and supplied_max_tokens is None:
            supplied_max_tokens = int(os.getenv("MEDSWIN_DEFAULT_MAX_TOKENS", "384"))
        effective_max_tokens = supplied_max_tokens
        if not effective_max_tokens and self.backend == "bedrock":
            # Luna can emit 128000 tokens. A clinical answer stays inside this cap.
            configured = int(settings.BEDROCK_MAX_OUTPUT_TOKENS or 0)
            effective_max_tokens = configured if configured > 0 else 1024
        if not effective_max_tokens and self.backend == "openai_compat":
            configured = int(settings.OPENAI_COMPAT_MAX_OUTPUT_TOKENS or 0)
            effective_max_tokens = configured if configured > 0 else 4096

        if json_schema and not _schema_already_in_messages(messages, local_budget):
            system_msg = {"role": "system", "content": schema_instruction(json_schema)}
            payload["messages"] = [system_msg] + messages
        if local_budget and effective_max_tokens:
            payload["messages"] = fit_local_messages(payload["messages"], effective_max_tokens)
            prompt_tokens = _estimate_message_tokens(payload["messages"])
            effective_max_tokens = _clamp_local_completion_tokens(effective_max_tokens, prompt_tokens)
        if effective_max_tokens:
            if self.model.lower().startswith("gpt-5"):
                payload["max_completion_tokens"] = effective_max_tokens
            else:
                payload["max_tokens"] = effective_max_tokens

        if json_schema and local_budget and {"answer", "stance"} & set(json_schema.get("properties") or {}):
            # The local server restricts each token to ones that keep this schema valid, so the
            # 7B cannot answer in prose, echo the schema, or run past its token budget mid-answer.
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "medswin_output", "schema": local_answer_schema(json_schema)},
            }
        if json_schema and self.backend == "openai_compat":
            # Gateways that honour response_format keep every required key.
            # Strict mode would demand additionalProperties false everywhere.
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "medswin_output", "schema": json_schema, "strict": False},
            }

        if self.backend == "bedrock":
            return await self._call_bedrock(
                payload["messages"],
                max_tokens=effective_max_tokens,
                temperature=temperature,
            )

        headers = {}
        if self.api_key and self.backend == "openai_compat":
            headers["Authorization"] = f"Bearer {self.api_key}"
        elif self.api_key:
            headers["api-key"] = self.api_key
        if request_id:
            headers["X-Request-ID"] = request_id

        try:
            logger.debug(
                "Calling %s LLM at %s model=%s with %s messages max_tokens=%s",
                self.backend,
                self.base_url,
                self.model,
                len(messages),
                effective_max_tokens,
            )
            response = await request_with_model_rate_limit(
                self.client,
                self.base_url,
                rate_limit_key=self.rate_limit_key,
                logger=logger,
                json=payload,
                headers=headers,
                replay_safe=False,
                max_cooldown_wait_s=GENERATION_MAX_COOLDOWN_WAIT_S,
            )
            response_format_dropped = False
            if getattr(response, "status_code", None) == 400 and "response_format" in payload:
                # Some routed models reject response_format. The schema stays
                # in the system message, so one plain retry is safe. It is logged and
                # recorded because the reply is then no longer held to the schema (audit M4).
                logger.warning("%s model %s refused response_format (400); retrying without it", self.backend, self.model)
                response_format_dropped = True
                payload.pop("response_format", None)
                response = await request_with_model_rate_limit(
                    self.client,
                    self.base_url,
                    rate_limit_key=self.rate_limit_key,
                    logger=logger,
                    json=payload,
                    headers=headers,
                    replay_safe=False,
                    max_cooldown_wait_s=GENERATION_MAX_COOLDOWN_WAIT_S,
                )
            response.raise_for_status()
            data = response.json()

            content = ""
            token_count = None
            finish_reason = None
            if "choices" in data and data["choices"]:
                choice = data["choices"][0]
                finish_reason = choice.get("finish_reason")
                if "message" in choice:
                    content = choice["message"].get("content", "")
                elif "text" in choice:
                    content = choice["text"]
            if "usage" in data:
                token_count = data["usage"].get("total_tokens")
            if not content and self.backend == "openai_compat":
                # Some FreeRouter routes return finish_reason=length and content=null on the
                # non-stream path, while the same request streamed carries the text.
                streamed = []
                async for chunk in self.stream_llm(
                    messages,
                    json_schema=json_schema,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    request_id=request_id,
                ):
                    streamed.append(chunk)
                content = "".join(streamed)
            if not content and self.backend == "openai_compat":
                # Stream can also come back empty. One more non-stream attempt is enough
                # for the intermittent empty FreeRouter replies seen during evaluation.
                response = await request_with_model_rate_limit(
                    self.client,
                    self.base_url,
                    rate_limit_key=self.rate_limit_key,
                    logger=logger,
                    json=payload,
                    headers=headers,
                    replay_safe=False,
                    max_cooldown_wait_s=GENERATION_MAX_COOLDOWN_WAIT_S,
                )
                response.raise_for_status()
                data = response.json()
                if "choices" in data and data["choices"]:
                    choice = data["choices"][0]
                    finish_reason = choice.get("finish_reason")
                    if "message" in choice:
                        content = choice["message"].get("content", "") or ""
                    elif "text" in choice:
                        content = choice["text"] or ""
                if "usage" in data:
                    token_count = data["usage"].get("total_tokens")
            if not content:
                raise RuntimeError("LLM endpoint returned no completion content")
            generation = {
                "finish_reason": finish_reason,
                # True or False from the local server; None when the backend does not say.
                "schema_constrained": data.get("schema_constrained") if "response_format" in payload else False if json_schema else None,
                "response_format_dropped": response_format_dropped,
            }
            return {"content": content, "token_count": token_count, "raw_response": data, "generation": generation}
        except httpx.HTTPError as exc:
            logger.error("LLM request failed: %s", exc)
            raise
        except Exception as exc:
            logger.error("Unexpected error in LLM call: %s", exc)
            raise

    async def _call_bedrock(
        self,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int],
        temperature: float,
    ) -> Dict[str, Any]:
        from app.services.adapters.bedrock import BedrockRuntime, converse_request, parse_converse_response

        request = converse_request(
            messages,
            max_tokens=max_tokens,
            temperature=None if "gpt-6" in (self.model or "") else temperature,
        )
        runtime = getattr(self, "bedrock_runtime", None) or BedrockRuntime(settings.AWS_BEDROCK_REGION)
        loop = asyncio.get_running_loop()
        try:
            payload = await loop.run_in_executor(None, lambda: runtime.converse(self.model, request))
        except Exception as exc:
            logger.error("Bedrock Converse failed: %s", type(exc).__name__)
            raise
        return parse_converse_response(payload)

    def _chat_headers(self, request_id: Optional[str] = None) -> Dict[str, str]:
        headers: Dict[str, str] = {}
        if self.api_key and self.backend == "openai_compat":
            headers["Authorization"] = f"Bearer {self.api_key}"
        elif self.api_key:
            headers["api-key"] = self.api_key
        if request_id:
            headers["X-Request-ID"] = request_id
        return headers

    def _chat_payload(
        self,
        messages: List[Dict[str, str]],
        json_schema: Optional[Dict[str, Any]],
        temperature: float,
        max_tokens: Optional[int],
    ) -> Dict[str, Any]:
        local_budget = self.backend in {"medswin_local", "local_http"} and (
            not settings.CLOUD_MODE or self.backend == "medswin_local"
        )
        if local_budget:
            messages = _redact_local_messages(messages)
        else:
            messages = last_check(messages)
        payload: Dict[str, Any] = {"model": self.model, "messages": messages}
        if not self.model.lower().startswith("gpt-5"):
            payload["temperature"] = temperature
        supplied_max_tokens = max_tokens if max_tokens is not None else _default_max_tokens()
        if local_budget and supplied_max_tokens is None:
            supplied_max_tokens = int(os.getenv("MEDSWIN_DEFAULT_MAX_TOKENS", "384"))
        effective_max_tokens = supplied_max_tokens
        if not effective_max_tokens and self.backend == "bedrock":
            configured = int(settings.BEDROCK_MAX_OUTPUT_TOKENS or 0)
            effective_max_tokens = configured if configured > 0 else 1024
        if not effective_max_tokens and self.backend == "openai_compat":
            configured = int(settings.OPENAI_COMPAT_MAX_OUTPUT_TOKENS or 0)
            effective_max_tokens = configured if configured > 0 else 4096
        if json_schema and not _schema_already_in_messages(messages, local_budget):
            payload["messages"] = [{"role": "system", "content": schema_instruction(json_schema)}] + messages
        if local_budget and effective_max_tokens:
            payload["messages"] = fit_local_messages(payload["messages"], effective_max_tokens)
            prompt_tokens = _estimate_message_tokens(payload["messages"])
            effective_max_tokens = _clamp_local_completion_tokens(effective_max_tokens, prompt_tokens)
        if effective_max_tokens:
            if self.model.lower().startswith("gpt-5"):
                payload["max_completion_tokens"] = effective_max_tokens
            else:
                payload["max_tokens"] = effective_max_tokens
        if json_schema and local_budget and {"answer", "stance"} & set(json_schema.get("properties") or {}):
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "medswin_output", "schema": local_answer_schema(json_schema)},
            }
        if json_schema and self.backend == "openai_compat":
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "medswin_output", "schema": json_schema, "strict": False},
            }
        return payload

    async def stream_llm(
        self,
        messages: List[Dict[str, str]],
        json_schema: Optional[Dict[str, Any]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        request_id: Optional[str] = None,
        info: Optional[Dict[str, Any]] = None,
    ) -> AsyncIterator[str]:
        """Yield completion text as the gateway writes it. Callers must not show unchecked text.
        info, when given, receives finish_reason (e.g. "length" at the output cap) and response_format_dropped."""
        if temperature is None:
            temperature = settings.GENERATION_TEMPERATURE
        payload = self._chat_payload(messages, json_schema, temperature, max_tokens)
        payload["stream"] = True
        headers = self._chat_headers(request_id)
        async with self.client.stream("POST", self.base_url, json=payload, headers=headers) as response:
            if response.status_code in {502, 503, 504}:
                await response.aread()
                await asyncio.sleep(1.5)
                async with self.client.stream("POST", self.base_url, json=payload, headers=headers) as retry:
                    retry.raise_for_status()
                    async for chunk in _iter_sse_text(retry, info):
                        yield chunk
                return
            if response.status_code == 400 and "response_format" in payload:
                await response.aread()
                payload.pop("response_format", None)
                if info is not None:
                    info["response_format_dropped"] = True
                async with self.client.stream("POST", self.base_url, json=payload, headers=headers) as retry:
                    retry.raise_for_status()
                    async for chunk in _iter_sse_text(retry, info):
                        yield chunk
                return
            response.raise_for_status()
            async for chunk in _iter_sse_text(response, info):
                yield chunk

    async def close(self):
        await self.client.aclose()


def _delta_text(delta: Any) -> str:
    if not isinstance(delta, dict):
        return ""
    content = delta.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return ""


async def _iter_sse_text(response: httpx.Response, info: Optional[Dict[str, Any]] = None):
    async for line in response.aiter_lines():
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if not body or body == "[DONE]":
            continue
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            continue
        choice = ((data.get("choices") or [{}])[0]) if isinstance(data, dict) else {}
        if info is not None and choice.get("finish_reason"):
            info["finish_reason"] = choice["finish_reason"]
        text = _delta_text(choice.get("delta") or {})
        if not text and isinstance(choice.get("message"), dict):
            message_content = choice["message"].get("content")
            text = message_content if isinstance(message_content, str) else ""
        if text:
            yield text
