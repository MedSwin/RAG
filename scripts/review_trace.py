#!/usr/bin/env python3
"""Read a MedSwin trace export without the database (story S-record-3).

Usage: python scripts/review_trace.py medswin-trace-<id>.json
Prints the question, passages (cited ones marked), every model step and check, the decision, the
answer, the model and the release stamp, and whether the file's digest still matches. Exits 1 when
the digest does not match.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.medswin.trace_export import summarise_export, verify_export  # noqa: E402


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[2])
        return 2
    bundle = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    print(summarise_export(bundle))
    return 0 if verify_export(bundle) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
