"""Command line entry point:  python -m triage <command>"""
import argparse
import uuid

from langgraph.types import Command

from .config import settings


def cmd_download(_args) -> None:
    from .github_data import clone_code, download_issues

    download_issues()
    clone_code()


def cmd_index(_args) -> None:
    from .indexer import build_index
    from .models import get_embeddings

    build_index(get_embeddings())


def cmd_seed_pairs(_args) -> None:
    from .seed_pairs import run

    run()


def cmd_eval_labels(args) -> None:
    from .evals import eval_labels

    eval_labels(limit=args.limit)


def cmd_eval_dups(_args) -> None:
    from .evals import eval_duplicates

    eval_duplicates()


def _ask_human(payload: dict) -> dict:
    print("\n=== DRAFT REPLY ===")
    print(payload["draft"])
    print("===================")
    choice = input("[a]pprove, [e]dit, [r]eject? ").strip().lower()
    if choice.startswith("a"):
        return {"action": "approve"}
    if choice.startswith("e"):
        print("Type the new reply. Finish with a line that only says END")
        lines = []
        while (line := input()) != "END":
            lines.append(line)
        return {"action": "edit", "text": "\n".join(lines).strip()}
    return {"action": "reject"}


def cmd_triage(args) -> None:
    from .graph import build_graph
    from .indexer import CODE_COLLECTION, ISSUE_COLLECTION, load_issues, make_store
    from .models import get_embeddings, get_llm
    from .publish import make_publisher

    issues = {i["number"]: i for i in load_issues()}
    if args.number is not None:
        if args.number not in issues:
            raise SystemExit(f"Issue #{args.number} is not in {settings.issues_file}")
        issue = issues[args.number]
        title, body = issue["title"], issue["body"]
    elif args.title:
        title, body = args.title, args.body or ""
    else:
        raise SystemExit("Give --number N (replay an old issue) or --title 'text' [--body 'text']")

    embeddings = get_embeddings()
    graph, scope = build_graph(
        get_llm(),
        make_store(ISSUE_COLLECTION, embeddings),
        make_store(CODE_COLLECTION, embeddings),
        issues,
        publisher=make_publisher(settings.repo) if args.post else None,
    )
    if args.number is not None:
        # Replay: pretend the issue was just filed. Hide itself and everything newer.
        scope.before, scope.exclude = args.number, args.number

    thread = {"configurable": {"thread_id": str(uuid.uuid4())}}
    print(f"Triaging: {title}\n")
    out = graph.invoke({"issue_number": args.number, "title": title, "body": body}, thread)

    print(f"Label: {out.get('label')} (confidence: {out.get('confidence')})")
    print("Agent tool calls:")
    for call in out.get("tool_calls", []):
        print(f"  - {call['tool']}({call['args']})")
    retrieved = out.get("retrieved", [])
    if retrieved:
        print("Issues the search returned (similarity): " +
              ", ".join(f"#{r['number']} ({r['similarity']})" for r in retrieved))
    print(f"\nFindings:\n{out.get('findings')}")
    if out.get("unverified"):
        print("\nWARNING: findings cite issues without a matching search result and successful lookup: " +
              ", ".join(f"#{n}" for n in out["unverified"]))

    interrupts = out.get("__interrupt__")
    if not interrupts:
        return
    out = graph.invoke(Command(resume=_ask_human(interrupts[0].value)), thread)
    print(f"\nDecision: {out.get('decision')}" + (" (posted)" if out.get("published") else " (nothing posted)"))


def main() -> None:
    parser = argparse.ArgumentParser(prog="triage", description="GitHub issue triage agent")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("download", help="download issues and source code").set_defaults(func=cmd_download)
    sub.add_parser("index", help="build the search index").set_defaults(func=cmd_index)
    sub.add_parser("seed-pairs", help="find likely duplicate pairs to review").set_defaults(func=cmd_seed_pairs)

    p = sub.add_parser("triage", help="triage one issue")
    p.add_argument("--number", type=int, help="replay an existing issue by number")
    p.add_argument("--title", help="title of a new issue")
    p.add_argument("--body", help="body of a new issue")
    p.add_argument("--post", action="store_true", help="really post the comment and label to GitHub")
    p.set_defaults(func=cmd_triage)

    p = sub.add_parser("eval-labels", help="measure label accuracy")
    p.add_argument("--limit", type=int, help="only test the first N issues")
    p.set_defaults(func=cmd_eval_labels)

    sub.add_parser("eval-dups", help="measure duplicate search quality").set_defaults(func=cmd_eval_dups)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
