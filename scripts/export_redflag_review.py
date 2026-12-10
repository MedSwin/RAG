#!/usr/bin/env python3
"""Write the red-flag checklist as a sign-off pack for a clinical safety officer.

Usage: .venv/bin/python scripts/export_redflag_review.py [out.md]
The pack lists each rule, what triggers it and each reminder it raises, with a decision column.
Signing off means setting REVIEWED in app/safety/redflags.py in a reviewed change, with the reviewer
named in the change record; this script never sets it.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.safety import redflags  # noqa: E402


def render() -> str:
    lines = [
        "# Red-flag checklist: clinical safety review pack",
        "",
        f"Source: {redflags.SOURCE}. Reviewed flag: {redflags.REVIEWED}.",
        "",
        "Each reminder prompts the clinician to rule a condition out. None states that the patient has it.",
        "For each row record: Accept, Amend (with wording) or Remove, then reviewer name, role and date.",
        "",
        f"Rules: {len(redflags.RULES)}. Reminders: {sum(len(r.diagnoses) for r in redflags.RULES)}.",
        "",
    ]
    for rule in redflags.RULES:
        lines += [f"## {rule.rule_id}: {rule.presentation}", "", "Fires when every group below matches (any pattern in a group):", ""]
        for group in rule.all_of:
            lines.append("- " + " | ".join(f"`{p}`" for p in group))
        lines += ["", "| Condition to rule out | Prompt shown | Decision | Amended wording |", "|---|---|---|---|"]
        for name, why in rule.diagnoses:
            lines.append(f"| {name} | {why} | | |")
        lines.append("")
    lines += ["## Sign-off", "", "Reviewer name and role: ", "", "Date: ", "", "Scope reviewed (all rules, or list): ", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "clinical-review" / "redflags-review.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render())
    print(f"wrote {out}")
