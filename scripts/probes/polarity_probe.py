"""S-verdict-4 probe: can the local claim checker tell yes from no? (EVALUATION.md, 12 December 2026)

  .venv/bin/python scripts/probes/polarity_probe.py rewrite|score|report

Step 1 (--rewrite): each balanced-200 yes/no question becomes a pair of statements, one true if the
answer is yes, one true if no. Rewritten by a model (fr-fast here, the public BioASQ questions; the
local 7B would do it in production). Cached.
Step 2 (--score): MiniCheck (CPU) scores both statements against the passages the pipeline showed.
Verdict = the better-supported statement when the gap exceeds a margin, else withheld.
"""
import argparse, asyncio, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
HERE = ROOT / "artifacts/probes/polarity"
HERE.mkdir(parents=True, exist_ok=True)
ART = ROOT / "artifacts/quality-eval/frfast-yn200.json"
PROMPT = (
    "Rewrite the yes/no question as two short declarative statements: 'yes' is the statement that is true "
    "if the answer is yes, and 'no' is the statement that is true if the answer is no. Keep the question's "
    "own terms; do not add facts. Reply with JSON only: {\"yes\": \"...\", \"no\": \"...\"}.\n\nQuestion: "
)


def rows():
    data = json.loads(ART.read_text())
    out = []
    for r in data["pipelines"]["two-stage"]["rows"]["answerable"]:
        texts = [p.get("text") or "" for p in (r.get("passages") or [])][:6]
        if r.get("truth") in ("yes", "no") and any(t.strip() for t in texts):
            out.append({"query": r["query"], "truth": r["truth"], "texts": texts, "pipeline_pred": r.get("pred") if not r.get("abstained") else None})
    return out


async def rewrite(items):
    import httpx
    from app.core.config import settings

    cache_path = HERE / "statements.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    url, key = settings.openai_compat_chat_url(), settings.openai_compat_api_key()
    sem = asyncio.Semaphore(4)

    async def one(client, q):
        if q in cache:
            return
        async with sem:
            for _ in range(3):
                try:
                    resp = await client.post(url, headers={"Authorization": f"Bearer {key}"}, json={
                        "model": "fr-fast", "temperature": 0, "max_tokens": 200,
                        "messages": [{"role": "user", "content": PROMPT + q}]})
                    text = resp.json()["choices"][0]["message"]["content"]
                    text = text[text.index("{"): text.rindex("}") + 1]
                    pair = json.loads(text)
                    if pair.get("yes") and pair.get("no"):
                        cache[q] = {"yes": pair["yes"], "no": pair["no"]}
                        return
                except Exception as exc:  # noqa: BLE001
                    err = type(exc).__name__
                await asyncio.sleep(2)

    async with httpx.AsyncClient(timeout=60) as client:
        await asyncio.gather(*(one(client, it["query"]) for it in items))
    cache_path.write_text(json.dumps(cache, indent=1))
    print(f"statements for {len(cache)} of {len(items)} questions")


def score(items):
    import torch
    torch.backends.mps.is_available = lambda: False  # CPU: leave the GPU to the 7B run
    torch.set_num_threads(4)
    from app.safety.verifier import ClaimVerifier

    cache = json.loads((HERE / "statements.json").read_text())
    out_path = HERE / "scores.jsonl"
    done = {json.loads(l)["query"] for l in out_path.read_text().splitlines()} if out_path.exists() else set()
    verifier = ClaimVerifier()
    with out_path.open("a") as out:
        for i, it in enumerate(items):
            pair = cache.get(it["query"])
            if not pair or it["query"] in done:
                continue
            best = verifier.support(it["texts"], [pair["yes"], pair["no"]])
            if best is None:
                raise SystemExit("verifier unavailable")
            out.write(json.dumps({"query": it["query"], "truth": it["truth"], "s_yes": best[0], "s_no": best[1], "pipeline_pred": it["pipeline_pred"]}) + "\n")
            out.flush()
            if i % 20 == 0:
                print(i, flush=True)


def report():
    rs = [json.loads(l) for l in (HERE / "scores.jsonl").read_text().splitlines()]
    print("scored", len(rs), "yes", sum(r["truth"] == "yes" for r in rs))
    for margin in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        called = [r for r in rs if abs(r["s_yes"] - r["s_no"]) > margin]
        right = sum((r["s_yes"] > r["s_no"]) == (r["truth"] == "yes") for r in called)
        yes_calls = sum(r["s_yes"] > r["s_no"] for r in called)
        print(f"margin {margin:.1f}: called {len(called)}/{len(rs)}, right {right} ({right/max(1,len(called)):.3f}), said yes {yes_calls}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("rewrite", "score", "report"))
    a = ap.parse_args()
    items = rows()
    {"rewrite": lambda: asyncio.run(rewrite(items)), "score": lambda: score(items), "report": report}[a.step]()
