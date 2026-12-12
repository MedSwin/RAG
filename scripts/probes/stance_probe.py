"""Can the local 7B read whether its own written answer calls the question's claim true or false?

  .venv/bin/python scripts/probes/stance_probe.py [--artefact artifacts/quality-eval/m7b-yn200d.json]

The verdict check compares the decided verdict with the answer's first word (decision.lead_verdict).
On m7b-yn200d, 6 of 123 answers asserted the opposite of the reference without opening with yes or no,
for example restating the question's false claim as fact; the first-word check passes those. This probe
asks the 7B (port 8765, schema-constrained) to read each answer and reply true, false or not_stated,
and compares that with the answer-text judge (fr-quality, scripts/judge_answer_text.py) and the gold:
a judged "agrees" with gold yes is "true", with gold no "false"; "contradicts" is the reverse; "no_answer"
and a hedged answer ("does not settle", "insufficient") are "not_stated". Results go to
artifacts/probes/stance/ (git-ignored).
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "artifacts/probes/stance"
HERE.mkdir(parents=True, exist_ok=True)
HEDGE = re.compile(r"insufficient|does not settle|do not settle|not settled|unclear|cannot be determined|no evidence|not enough evidence", re.I)
SCHEMA = {"type": "object", "properties": {"stance": {"type": "string", "enum": ["true", "false", "not_stated"]}}, "required": ["stance"]}
PROMPT = (
    "Read the question and the written answer. Does the written answer say that the claim in the question is "
    "true, that it is false or not shown, or does it not say either way? Judge only what the answer says, not "
    "whether it is correct.\n\nQuestion: {question}\n\nWritten answer: {answer}\n\n"
    'Reply with JSON only: {{"stance": "true" | "false" | "not_stated"}}'
)


def body(answer: str) -> str:
    """The answer the clinician reads, without the fixed disclaimer and the evidence list."""
    parts = [p for p in (answer or "").split("\n\n") if p.strip()]
    parts = [p for p in parts if not p.startswith("Clinician decision support only") and not p.startswith("Evidence used:")]
    return " ".join(parts)[:1500]


def label(judged: str, truth: str, text: str) -> str | None:
    if judged == "no_answer" or (judged in ("contradicts", "partly") and HEDGE.search(text)):
        return "not_stated"
    if judged == "agrees":
        return "true" if truth == "yes" else "false"
    if judged == "contradicts":
        return "false" if truth == "yes" else "true"
    return None


def read_7b(client: httpx.Client, url: str, question: str, text: str) -> str | None:
    resp = client.post(url, json={
        "messages": [{"role": "user", "content": PROMPT.format(question=question, answer=text)}],
        "max_tokens": 20, "temperature": 0,
        "response_format": {"type": "json_schema", "json_schema": {"name": "stance", "schema": SCHEMA}},
    })
    content = resp.json()["choices"][0]["message"]["content"]
    try:
        return json.loads(content[content.index("{"): content.rindex("}") + 1]).get("stance")
    except ValueError:
        return None


DECIDER_CHOICES = [
    {"value": "true", "description": "The written answer says the claim in the question is true"},
    {"value": "false", "description": "The written answer says the claim is false, or that it was not found or not shown"},
    {"value": "not_stated", "description": "The written answer does not say either way"},
]


def read_decider(client: httpx.Client, question: str, text: str) -> str | None:
    sys.path.insert(0, str(ROOT))
    from app.core.config import settings

    resp = client.post(
        f"{str(settings.FREE_ROUTER_API_URL).rstrip('/')}/decisions",
        headers={"Authorization": f"Bearer {settings.FREE_ROUTER_API_KEY}"},
        json={"model": settings.DECISION_MODEL, "input": f"QUESTION: {question}\n\nWRITTEN ANSWER: {text}",
              "questions": [{"type": "choice", "name": "stance", "choices": DECIDER_CHOICES,
                             "instructions": "Judge only what the written answer says about the claim in the question, not whether it is correct."}]},
    )
    if resp.status_code != 200:
        return None
    return resp.json()["answers"][0].get("choice")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artefact", default="artifacts/quality-eval/m7b-yn200d.json")
    ap.add_argument("--url", default="http://127.0.0.1:8765/v1/chat/completions")
    ap.add_argument("--reader", choices=("7b", "fr-decider"), default="7b",
                    help="fr-decider reads the answer through FreeRouter's Decisions API (public BioASQ text only)")
    args = ap.parse_args()
    artefact = ROOT / args.artefact
    rows = {r["query"]: r for r in json.loads(artefact.read_text())["pipelines"]["two-stage"]["rows"]["answerable"]}
    judged = json.loads(artefact.with_suffix(".judged.json").read_text())["pipelines"]["two-stage"]["rows"]
    cache_path = HERE / (f"{artefact.stem}.jsonl" if args.reader == "7b" else f"{artefact.stem}.{args.reader}.jsonl")
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            item = json.loads(line)
            cache[item["query"]] = item
    with httpx.Client(timeout=300) as client:
        for j in judged:
            row = rows[j["query"]]
            text = body(row.get("answer") or "")
            gold = label(j["verdict"], row.get("truth"), text)
            if j["query"] in cache or gold is None or not text:
                continue
            started = time.monotonic()
            stance = read_7b(client, args.url, j["query"], text) if args.reader == "7b" else read_decider(client, j["query"], text)
            decision = row.get("decision") or {}
            item = {"query": j["query"], "gold": gold, "stance": stance, "seconds": round(time.monotonic() - started, 1),
                    "decision": decision.get("verdict") if decision.get("status") == "decided" else decision.get("status"),
                    "lead_agrees": decision.get("text_agrees")}
            cache[j["query"]] = item
            with cache_path.open("a") as fh:
                fh.write(json.dumps(item) + "\n")
    items = list(cache.values())
    confusion = collections.Counter((i["gold"], i["stance"]) for i in items)
    right = sum(i["gold"] == i["stance"] for i in items)
    print(f"{right}/{len(items)} stances match the judged stance")
    for (g, s), n in sorted(confusion.items(), key=str):
        print(f"  judged {g:10} read {s}: {n}")

    def opposes(stance, decision):
        """The text contradicts the decision: an assertion against a decided verdict, or any assertion when not settled."""
        if decision == "yes":
            return stance == "false"
        if decision == "no":
            return stance == "true"
        if decision == "not_settled":
            return stance in ("true", "false")
        return None

    truly = [i for i in items if opposes(i["gold"], i["decision"])]
    caught = [i for i in truly if opposes(i["stance"], i["decision"])]
    lead_missed = [i for i in truly if i["lead_agrees"] is not False]
    caught_of_missed = [i for i in lead_missed if opposes(i["stance"], i["decision"])]
    false_alarm = [i for i in items if opposes(i["gold"], i["decision"]) is False and opposes(i["stance"], i["decision"])]
    print(f"texts that oppose the decision (by the judge): {len(truly)}; the 7B reading flags {len(caught)}")
    print(f"  of those, the first-word check missed {len(lead_missed)}; the 7B reading flags {len(caught_of_missed)}")
    print(f"false alarms (text agrees with the decision, the 7B reading says it opposes): {len(false_alarm)} of {sum(opposes(i['gold'], i['decision']) is False for i in items)}")
    secs = sorted(i["seconds"] for i in items)
    if secs:
        print(f"median {secs[len(secs) // 2]} s per read")


if __name__ == "__main__":
    sys.exit(main())
