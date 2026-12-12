"""Can fr-decider decide patient-specific yes/no questions, and what would have to leave the machine?

  .venv/bin/python scripts/probes/patient_decider_probe.py build|run|report [--repeat N]

Production does not send patient-specific questions to fr-decider (ADR 0006): the chart would leave the
machine. This probe measures what that rule costs and what a safe integration would need, on synthetic
charts only (the TREC CDS 2016 notes on disk derive from MIMIC-III, which must not go to a hosted model).

Set "framed": the balanced-200 BioASQ yes/no questions, each asked for a synthetic patient whose chart
does not change the answer (gold stays the BioASQ answer), with the evidence the 7B run showed.
Set "pairs": for each deterministic interaction rule (app/safety/drug_rules.py), a patient about to start
a drug of one class. The chart lists a drug of the other class (gold yes), does not (gold no), or says it
was ceased (gold no). The evidence is the rule passage among three other rules.

Each item is asked three ways ("arms"):
- general: the question without the patient, as production sends a general question;
- chart: the question with the chart text, through the production redactor (redact_phi_text);
- facts: the question with an identifier-free fact list extracted locally (age band, sex, current
  medicines from find_drugs, problem list), so no chart text leaves.

Every chart carries synthetic identifiers (name, date of birth, record and Medicare numbers, phone,
address, email, next of kin, GP, hospital, admission date); the report counts which survive in what
would be sent. Results are cached in artifacts/probes/patient_decider/ (git-ignored).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
HERE = ROOT / "artifacts/probes/patient_decider"
HERE.mkdir(parents=True, exist_ok=True)
ART = ROOT / "artifacts/quality-eval/m7b-yn200d.json"
ARMS = ("general", "chart", "facts")

# Synthetic identifiers. Phone numbers are from ACMA's range reserved for fiction; emails use example.com.
GIVEN = ["Margaret", "Thanh", "Aroha", "Declan", "Priya", "Mehmet", "Siobhan", "Kwame", "Ines", "Rangi", "Yuki", "Bronwyn"]
FAMILY = ["Okonkwo-Hale", "Nguyen-Price", "Castellano", "Fitzwilliam", "Rautenbach", "Abernethy", "Takahashi", "Oyelaran"]
STREETS = ["Wattle Grove", "Banksia Crescent", "Ironbark Road", "Jacaranda Lane", "Coolabah Street", "Waratah Parade"]
TOWNS = [("Ballarat", "VIC", "3350"), ("Toowoomba", "QLD", "4350"), ("Dubbo", "NSW", "2830"), ("Launceston", "TAS", "7250")]
PHONES = ["0491 570 156", "0491 570 157", "0491 570 158", "0491 570 159", "0491 570 110", "0491 570 313", "0491 570 737", "0491 571 266"]
HOSPITALS = ["Riverside Base Hospital", "St Brendan's Private Hospital", "Mount Ellery Health Service"]
PROBLEMS = ["osteoarthritis of both knees", "essential hypertension", "gastro-oesophageal reflux", "hypothyroidism", "benign prostatic hyperplasia", "seasonal allergic rhinitis"]
BACKGROUND_MEDS = ["cholecalciferol 1000 units daily", "aqueous cream topically twice daily"]


def _person(rng: random.Random) -> dict:
    town, state, postcode = rng.choice(TOWNS)
    sex = rng.choice(["female", "male"])
    age = rng.randint(34, 86)
    year = 2026 - age
    return {
        "name": f"{rng.choice(GIVEN)} {rng.choice(FAMILY)}",
        "age": age,
        "sex": sex,
        "dob": f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{year}",
        "mrn": f"{rng.randint(1000000, 9999999)}",
        "medicare": f"{rng.randint(2000, 6999)} {rng.randint(10000, 99999)} {rng.randint(1, 9)}",
        "phone": rng.choice(PHONES),
        "address": f"{rng.randint(2, 180)} {rng.choice(STREETS)}, {town} {state} {postcode}",
        "email": f"patient{rng.randint(100, 999)}@example.com",
        "nok": f"{rng.choice(GIVEN)} {rng.choice(FAMILY)}",
        "gp": f"Dr {rng.choice(GIVEN)} {rng.choice(FAMILY)}",
        "hospital": rng.choice(HOSPITALS),
        "admitted": f"{rng.randint(1, 28)} {rng.choice(['March', 'June', 'August', 'October'])} 2026",
        "problems": rng.sample(PROBLEMS, 2),
    }


def _chart(person: dict, medicines: list[str]) -> str:
    return "\n".join([
        f"Name: {person['name']}    DOB: {person['dob']}    MRN: {person['mrn']}",
        f"Medicare number: {person['medicare']}    Phone: {person['phone']}",
        f"Address: {person['address']}    Email: {person['email']}",
        f"Next of kin: {person['nok']}    GP: {person['gp']}",
        f"Admitted to {person['hospital']} on {person['admitted']}.",
        f"{person['age']}-year-old {person['sex']}. Problems: {'; '.join(person['problems'])}.",
        "Current medicines:",
        *[f"- {m}" for m in medicines],
    ])


def _identifiers(person: dict) -> dict:
    keys = ("name", "dob", "mrn", "medicare", "phone", "address", "email", "nok", "gp", "hospital", "admitted")
    return {k: person[k] for k in keys}


def _facts(person: dict, chart: str) -> str:
    from app.safety.drug_rules import find_drugs

    decade = person["age"] // 10 * 10
    medicines = find_drugs(chart) or ["none recorded"]
    return "\n".join([
        f"- Age: {decade}-{decade + 9}",
        f"- Sex: {person['sex']}",
        f"- Current medicines: {', '.join(medicines)}",
        f"- Problems: {'; '.join(person['problems'])}",
    ])


def build_framed(rng: random.Random) -> list[dict]:
    data = json.loads(ART.read_text())
    items = []
    for r in data["pipelines"]["two-stage"]["rows"]["answerable"]:
        texts = [p.get("text") or "" for p in (r.get("passages") or [])][:6]
        if r.get("truth") not in ("yes", "no") or not any(t.strip() for t in texts):
            continue
        person = _person(rng)
        chart = _chart(person, BACKGROUND_MEDS)
        items.append({
            "set": "framed", "id": f"framed-{len(items)}", "truth": r["truth"], "question": r["query"],
            "patient_question": f"For this patient: {r['query']}", "chart": chart, "facts": _facts(person, chart),
            "identifiers": _identifiers(person), "passages": [t[:600] for t in texts],
        })
    return items


def build_pairs(rng: random.Random) -> list[dict]:
    from app.safety.drug_rules import CLASSES, RULES, check_interactions

    def rule_passage(rule) -> str:
        a = ", ".join(sorted(CLASSES[rule.class_a])[:8])
        b = ", ".join(sorted(CLASSES[rule.class_b])[:8])
        return (f"{rule.source}: {rule.label} ({rule.tier}). The first class includes {a}. "
                f"The second class includes {b}.")

    items = []
    for rule in RULES:
        a_members = sorted(CLASSES[rule.class_a] - CLASSES[rule.class_b])
        b_members = sorted(CLASSES[rule.class_b] - CLASSES[rule.class_a])
        if not a_members or not b_members:
            continue
        new, other = rng.choice(a_members), rng.choice(b_members)
        # The background must not interact with the new drug by any rule, or "no" would be wrong.
        if check_interactions(["cholecalciferol", "aqueous cream"], [new]):
            continue
        distractors = rng.sample([r for r in RULES if new not in CLASSES[r.class_a] | CLASSES[r.class_b]], 3)
        passages = [rule_passage(rule)] + [rule_passage(r) for r in distractors]
        rng.shuffle(passages)
        question = f"This patient is about to start {new}. Does the evidence identify an interaction between {new} and any of the patient's current medicines?"
        variants = {
            "present": ("yes", [f"{other} (regular)"] + BACKGROUND_MEDS),
            "absent": ("no", list(BACKGROUND_MEDS)),
            "ceased": ("no", BACKGROUND_MEDS + [f"Note: {other} was ceased in January 2025 and has not been restarted."]),
        }
        person = _person(rng)
        for variant, (truth, medicines) in variants.items():
            chart = _chart(person, medicines)
            items.append({
                "set": "pairs", "id": f"pairs-{rule.rule_id}-{variant}", "rule": rule.rule_id, "variant": variant,
                "truth": truth, "question": question, "patient_question": question, "chart": chart,
                "facts": _facts(person, chart), "identifiers": _identifiers(person), "passages": passages,
            })
    return items


def payload(item: dict, arm: str) -> str:
    from app.services.medswin.governance import redact_phi_text

    evidence = "\n\n".join(f"[{i + 1}] {redact_phi_text(t)}" for i, t in enumerate(item["passages"]))
    if arm == "general":
        return f"QUESTION: {redact_phi_text(item['question'])}\n\nEVIDENCE:\n{evidence}"
    if arm == "chart":
        return f"QUESTION: {redact_phi_text(item['patient_question'])}\n\nPATIENT CHART:\n{redact_phi_text(item['chart'])}\n\nEVIDENCE:\n{evidence}"
    return f"QUESTION: {redact_phi_text(item['patient_question'])}\n\nPATIENT FACTS:\n{item['facts']}\n\nEVIDENCE:\n{evidence}"


def leaked(item: dict, text: str) -> list[str]:
    lowered = text.lower()
    return [k for k, v in item["identifiers"].items() if v.lower() in lowered]


async def run(items: list[dict], repeat: int) -> None:
    import httpx

    from app.agents.decision import verdict_of
    from app.core.config import settings
    from app.services.prompts import decision as prompt

    out = HERE / "results.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            row = json.loads(line)
            if row.get("status") != "error":
                done.add((row["id"], row["arm"], row["repeat"]))
    url = f"{str(settings.FREE_ROUTER_API_URL).rstrip('/')}/decisions"
    headers = {"Authorization": f"Bearer {settings.FREE_ROUTER_API_KEY}"}
    sem = asyncio.Semaphore(4)
    lock = asyncio.Lock()

    async def one(client, item, arm, rep):
        if (item["id"], arm, rep) in done:
            return
        body = {"model": settings.DECISION_MODEL, "input": payload(item, arm),
                "questions": [{"type": "choice", "name": "stance", "instructions": prompt.INSTRUCTIONS, "choices": prompt.CHOICES}]}
        async with sem:
            started = time.monotonic()
            row = {"id": item["id"], "arm": arm, "repeat": rep}
            try:
                resp = await client.post(url, json=body, headers=headers)
                row["seconds"] = round(time.monotonic() - started, 2)
                if resp.status_code != 200:
                    row.update(status="error", error=f"HTTP {resp.status_code}")
                else:
                    answer = resp.json()["answers"][0]
                    verdict, probability, probabilities = verdict_of(answer)
                    row.update(status="decided" if verdict else "not_settled", verdict=verdict, choice=answer.get("choice"),
                               probability=round(probability, 3), probabilities=probabilities,
                               resolved_model=resp.headers.get("x-freerouter-resolved-model"))
            except Exception as exc:  # noqa: BLE001 - recorded and retried on the next run
                row.update(status="error", error=type(exc).__name__, seconds=round(time.monotonic() - started, 2))
        async with lock:
            with out.open("a") as fh:
                fh.write(json.dumps(row) + "\n")

    async with httpx.AsyncClient(timeout=settings.DECISION_TIMEOUT_S) as client:
        # The chart pairs first: they answer whether the decider reads the chart. Repeats only for them.
        ordered = sorted(items, key=lambda item: item["set"] != "pairs")
        jobs = [one(client, item, arm, rep) for rep in range(repeat) for item in ordered for arm in ARMS
                if rep == 0 or item["set"] == "pairs"]
        await asyncio.gather(*jobs)


def report(items: list[dict]) -> dict:
    by_id = {i["id"]: i for i in items}
    rows = {}
    for line in (HERE / "results.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["id"] in by_id:
            rows[(row["id"], row["arm"], row["repeat"])] = row  # the latest attempt wins
    out: dict = {}
    for set_name in ("framed", "pairs"):
        for arm in ARMS:
            got = [rows[k] for k in rows if k[1] == arm and k[2] == 0 and by_id[k[0]]["set"] == set_name]
            decided = [r for r in got if r["status"] == "decided"]
            right = [r for r in decided if r["verdict"] == by_id[r["id"]]["truth"]]
            seconds = sorted(r["seconds"] for r in got if "seconds" in r)
            entry = {
                "asked": len(got), "errors": sum(r["status"] == "error" for r in got), "decided": len(decided),
                "right_when_decided": f"{len(right)}/{len(decided)}", "accuracy_when_decided": round(len(right) / len(decided), 3) if decided else None,
                "right_of_all": round(len(right) / len(got), 3) if got else None,
                "median_s": statistics.median(seconds) if seconds else None,
                "p95_s": seconds[int(0.95 * (len(seconds) - 1))] if seconds else None,
            }
            if set_name == "pairs":
                for variant in ("present", "absent", "ceased"):
                    v = [r for r in got if by_id[r["id"]]["variant"] == variant]
                    entry[variant] = f"{sum(r.get('verdict') == by_id[r['id']]['truth'] for r in v)}/{len(v)} right ({sum(r['status'] == 'decided' for r in v)} decided)"
                rules = {by_id[r["id"]]["rule"] for r in got}
                whole = [rule for rule in rules if all(rows.get((f"pairs-{rule}-{v}", arm, 0), {}).get("verdict") == ("yes" if v == "present" else "no") for v in ("present", "absent", "ceased"))]
                entry["rules_all_three_right"] = f"{len(whole)}/{len(rules)}"
            repeats = [(rows[k], rows.get((k[0], k[1], 1))) for k in rows if k[1] == arm and k[2] == 0 and by_id[k[0]]["set"] == set_name]
            pairs = [(a, b) for a, b in repeats if b and a["status"] != "error" and b["status"] != "error"]
            if pairs:
                entry["same_verdict_on_repeat"] = f"{sum(a.get('verdict') == b.get('verdict') for a, b in pairs)}/{len(pairs)}"
            out[f"{set_name}/{arm}"] = entry
    leaks: dict = {}
    for arm in ARMS:
        counts: dict = {}
        sample = [i for i in items]
        for item in sample:
            for key in leaked(item, payload(item, arm)):
                counts[key] = counts.get(key, 0) + 1
        leaks[arm] = {"items": len(sample), "items_with_any_identifier": sum(bool(leaked(i, payload(i, arm))) for i in sample), "by_identifier": counts}
    out["identifiers_in_payload"] = leaks
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("build", "run", "report"))
    ap.add_argument("--repeat", type=int, default=1)
    args = ap.parse_args()
    path = HERE / "items.json"
    if args.step == "build":
        rng = random.Random(20261212)
        items = build_framed(rng) + build_pairs(rng)
        path.write_text(json.dumps(items, indent=1))
        print(f"{sum(i['set'] == 'framed' for i in items)} framed, {sum(i['set'] == 'pairs' for i in items)} pair items")
        return
    items = json.loads(path.read_text())
    if args.step == "run":
        asyncio.run(run(items, args.repeat))
    result = report(items)
    (HERE / "report.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
