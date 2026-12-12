#!/usr/bin/env python3
"""Read a MedSwin trace export without the database (story S-record-3).

Usage: python scripts/review_trace.py medswin-trace-<id>.json [--key-env NAME]
Prints the question, passages (cited ones marked), every model step and check, the decision, the
answer, the model, the release stamp, the audit chain entry and whether the file's digest still
matches. With --key-env, the export signing key is read from that environment variable and the
signature is checked too. Exits 1 when the digest, or a checked signature, does not match.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.medswin.trace_export import summarise_export, verify_export  # noqa: E402


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Read a MedSwin trace export.")
    ap.add_argument("export")
    ap.add_argument("--key-env", help="environment variable holding the export signing key")
    args = ap.parse_args(argv[1:])
    key = None
    if args.key_env:
        key = os.environ.get(args.key_env) or None
        if key is None:
            print(f"{args.key_env} is not set", file=sys.stderr)
            return 2
    bundle = json.loads(Path(args.export).read_text(encoding="utf-8"))
    print(summarise_export(bundle, key))
    return 0 if verify_export(bundle, key) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
