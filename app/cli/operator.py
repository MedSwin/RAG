"""MedSwin local operator: ask, compare, and open portals."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from typing import Optional
from urllib.parse import urlparse

import httpx

from app.cli.prompt import MODES, run_once
from app.cli.surfaces import (
    DEFAULT_API,
    LLM_PID_PATH,
    ROOT,
    collect_status,
    ensure_api,
    format_portals,
    format_status,
    http_json,
    join_url,
    open_portal,
    stop_pid,
    API_PID_PATH,
)

MENU = """
  1  ask full          Full MedSwin (MAC + gate)
  2  ask two-stage     Hybrid/rerank/gate without MAC
  3  ask naive         Naive-RAG control
  4  ask all           Side-by-side compare
  5  open clinician    Clinician CDS UI
  6  open dashboard    Ops / corpus dashboard
  7  index             Refresh embeddings and rebuild ANN
  8  status            Refresh health / corpus
  h  help              This menu
  q  quit              Leave servers running
"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.cli.operator",
        description="Operate the local MedSwin stack from one terminal.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """
            Commands
              console   Interactive operator (default)
              up        Start API and print / open portals
              ask       One question or the prompt REPL
              open      Open a web portal in the browser
              status    API, pipeline readiness, and corpus
              index     Refresh embeddings and rebuild the ANN index
              stop      Stop API / local-LLM processes this operator started

            Typical session
              ./scripts/start-local.sh
              → console starts the API, prints portal URLs, waits for a command
              → type a clinical question, or `open clinician`
              Benchmark results: ./scripts/start-local.sh system-eval
            """
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="console",
        choices=("console", "up", "ask", "open", "status", "index", "stop"),
    )
    parser.add_argument("--base-url", default=DEFAULT_API)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--mode", choices=MODES, default="all")
    parser.add_argument("--question", default="")
    parser.add_argument("--org-id", default="demo-org")
    parser.add_argument("--user-id", default="clinician-1")
    parser.add_argument("--patient-id", default="")
    parser.add_argument("--session-id", default="")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--open", dest="open_browser", action="store_true")
    parser.add_argument("--no-open", dest="open_browser", action="store_false")
    parser.add_argument("--portal", default="clinician", help="Portal name for `open`")
    parser.add_argument("--stop-mongo", action="store_true")
    parser.set_defaults(open_browser=None)
    return parser


def _host_port(base_url: str, fallback_port: int) -> tuple[str, int]:
    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    # A local base URL binds this machine only; serving the network needs auth on and an explicit host.
    bind_host = "127.0.0.1" if host in {"127.0.0.1", "localhost"} else host
    return bind_host, parsed.port or fallback_port


def _prompt_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        base_url=args.base_url,
        mode=args.mode,
        question=args.question,
        org_id=args.org_id,
        user_id=args.user_id,
        patient_id=args.patient_id,
        session_id=args.session_id,
        top_k=args.top_k,
        timeout=args.timeout,
        json=args.json,
    )


def cmd_status(args: argparse.Namespace) -> int:
    snapshot = collect_status(args.base_url, args.org_id)
    if args.json:
        print(json.dumps(snapshot, indent=2, default=str))
        return 0
    print(format_status(snapshot))
    print()
    print(format_portals(args.base_url))
    return 0 if (snapshot.get("api") or {}).get("ok") else 1


def cmd_up(args: argparse.Namespace) -> int:
    api_host, api_port = _host_port(args.base_url, args.port)
    api_state = ensure_api(args.base_url, host=args.host or api_host, port=args.port or api_port)
    print(f"API {api_state}: {args.base_url}")
    print()
    print(format_portals(args.base_url))
    print()
    cmd_status(args)
    should_open = True if args.open_browser is None else args.open_browser
    if args.command == "up" and args.open_browser is None:
        should_open = True
    if should_open:
        for name in ("clinician", "dashboard"):
            print(f"Opening {open_portal(name, args.base_url)}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    ensure_api(args.base_url, host=args.host, port=args.port)
    prompt_args = _prompt_args(args)
    with httpx.Client(timeout=args.timeout) as client:
        if args.question:
            return run_once(client, prompt_args, args.question)
        from app.cli.prompt import repl

        return repl(client, prompt_args)


def cmd_open(args: argparse.Namespace) -> int:
    ensure_api(args.base_url, host=args.host, port=args.port)
    print(open_portal(args.portal, args.base_url))
    return 0


def shared_index_notice(org_id: str) -> str:
    """Say which organisation is refreshed, and that the index is shared."""
    return (
        f"Refreshing embeddings for org={org_id}. "
        "The following rebuild is the shared index for every organisation."
    )


def wait_for_refresh(get_status, timeout_s: float, interval_s: float = 5.0, clock=None, sleep=None) -> dict:
    """Follow an embedding refresh job (API audit F-12) until it is done or failed, or time runs out."""
    import time

    clock = clock or time.monotonic
    sleep = sleep or time.sleep
    deadline = clock() + timeout_s
    while True:
        status, job = get_status()
        if status >= 400 or job.get("state") != "running" or clock() >= deadline:
            return job if status < 400 else {"state": "failed", "error": f"HTTP {status}"}
        sleep(interval_s)


def cmd_index(args: argparse.Namespace) -> int:
    ensure_api(args.base_url, host=args.host, port=args.port)
    print(shared_index_notice(args.org_id))
    status_path = f"/api/v1/storage/embeddings/refresh/{args.org_id}"
    try:
        status, job = http_json(
            "POST",
            join_url(args.base_url, "/api/v1/storage/embeddings/refresh"),
            timeout=args.timeout,
            payload={"org_id": args.org_id},
        )
        if status == 409:
            # A refresh for this organisation is already running: follow it rather than start another.
            print("A refresh for this organisation is already running; following it.")
        elif status >= 400:
            raise RuntimeError(f"HTTP {status}: {job.get('detail') if isinstance(job, dict) else job}")
        # The refresh runs as a job on the server; it rebuilds the shared index when it finishes.
        job = wait_for_refresh(
            lambda: http_json("GET", join_url(args.base_url, status_path), timeout=30),
            timeout_s=args.timeout,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Embedding refresh failed: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(job, indent=2, default=str))
    else:
        print(f"refresh {job.get('state')}: {job.get('updated')} of {job.get('stale')} chunks re-embedded; index rebuild {job.get('index_rebuild')}")
    if job.get("state") == "running":
        print(
            "Still running on the server. Running this command again while it runs follows the same job; "
            f"once it has finished it would start a new refresh. Its status: GET {status_path}",
            file=sys.stderr,
        )
        return 1
    return 0 if job.get("state") == "done" else 1


def cmd_stop(args: argparse.Namespace) -> int:
    stopped = []
    if stop_pid(LLM_PID_PATH):
        stopped.append("local-llm")
    if stop_pid(API_PID_PATH):
        stopped.append("api")
    if args.stop_mongo:
        try:
            subprocess.run(["docker", "compose", "stop", "mongodb"], cwd=str(ROOT), check=False)
            stopped.append("mongodb")
        except Exception as exc:  # noqa: BLE001
            print(f"Could not stop Compose Mongo: {exc}", file=sys.stderr)
    if stopped:
        print("Stopped: " + ", ".join(stopped))
    else:
        print("No operator-started processes were running.")
    return 0


def _read(prompt: str, default: str = "") -> str:
    raw = input(prompt).strip()
    return raw or default


def _looks_like_question(raw: str) -> bool:
    if raw.lower() in {"exit", "quit", "q", "h", "help", "status", "menu"}:
        return False
    if raw[:1].isdigit() and len(raw) <= 2:
        return False
    return len(raw.split()) >= 3 or raw.endswith("?")


def cmd_console(args: argparse.Namespace) -> int:
    try:
        cmd_up(argparse.Namespace(**{**vars(args), "command": "console", "open_browser": bool(args.open_browser)}))
    except Exception as exc:  # noqa: BLE001
        print(f"Startup failed: {exc}", file=sys.stderr)
        return 1
    print()
    print("MedSwin operator. Type a clinical question, a menu number, or a command.")
    print(MENU)
    while True:
        try:
            raw = _read(f"operator [{args.mode}] > ")
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not raw:
            continue
        key = raw.lower()
        if key in {"q", "quit", "exit"}:
            print("Leaving servers running. Use `./scripts/start-local.sh stop` to shut them down.")
            return 0
        if key in {"h", "help", "menu", "?"}:
            print(MENU)
            continue
        if key in {"8", "9", "status"}:
            cmd_status(args)
            continue
        if key in {"1", "ask full", "full"}:
            args.mode = "full"
            return_code = _ask_from_console(args)
            if return_code:
                print("Ask failed; console stays open.")
            continue
        if key in {"2", "ask two-stage", "two-stage"}:
            args.mode = "two-stage"
            return_code = _ask_from_console(args)
            if return_code:
                print("Ask failed; console stays open.")
            continue
        if key in {"3", "ask naive", "naive"}:
            args.mode = "naive"
            return_code = _ask_from_console(args)
            if return_code:
                print("Ask failed; console stays open.")
            continue
        if key in {"4", "ask all", "all", "compare"}:
            args.mode = "all"
            return_code = _ask_from_console(args)
            if return_code:
                print("Ask failed; console stays open.")
            continue
        if key in {"5", "open clinician", "ui"}:
            args.portal = "clinician"
            cmd_open(args)
            continue
        if key in {"6", "open dashboard", "dashboard"}:
            args.portal = "dashboard"
            cmd_open(args)
            continue
        if key in {"7", "index", "rebuild"}:
            cmd_index(args)
            continue
        if key.startswith("open "):
            args.portal = key.split(None, 1)[1]
            try:
                cmd_open(args)
            except Exception as exc:  # noqa: BLE001
                print(exc)
            continue
        if key.startswith("mode "):
            mode = key.split(None, 1)[1]
            if mode in MODES:
                args.mode = mode
                print(f"Default ask mode is now {mode}")
            else:
                print("Mode must be naive, two-stage, full, or all.")
            continue
        if _looks_like_question(raw):
            args.question = raw
            code = cmd_ask(args)
            args.question = ""
            if code:
                print("Ask failed; console stays open.")
            continue
        print("Unknown command. Type `help` or a clinical question.")
    return 0


def _ask_from_console(args: argparse.Namespace) -> int:
    question = _read("Question: ")
    if not question:
        print("A question is required.")
        return 1
    if question.lower() in {"exit", "quit"}:
        return 0
    patient = _read(f"patient_id (optional, {args.patient_id or '-'}): ", args.patient_id)
    args.question = question
    args.patient_id = patient
    code = cmd_ask(args)
    args.question = ""
    return code


def main(argv: Optional[list[str]] = None) -> int:
    args = _parser().parse_args(argv)
    if args.host == "127.0.0.1" and args.port == 8100:
        bind_host, bind_port = _host_port(args.base_url, 8100)
        args.host = bind_host
        args.port = bind_port
    dispatch = {
        "console": cmd_console,
        "up": cmd_up,
        "ask": cmd_ask,
        "open": cmd_open,
        "status": cmd_status,
        "index": cmd_index,
        "stop": cmd_stop,
    }
    try:
        return dispatch[args.command](args)
    except KeyboardInterrupt:
        print()
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"{args.command} failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
