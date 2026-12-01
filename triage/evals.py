"""Measures how good the system is. These numbers are what you put on your resume."""
import json
from collections import Counter
from datetime import datetime, timezone

from .config import settings
from .graph import LABELS, classify_issue
from .indexer import ISSUE_COLLECTION, load_issues, make_store, search_issues
from .models import get_embeddings, get_llm


def _save(name: str, result: dict) -> None:
    settings.results_dir.mkdir(parents=True, exist_ok=True)
    result["run_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    result["llm_model"] = settings.llm_model
    result["embedding_model"] = settings.embedding_model
    path = settings.results_dir / f"{name}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved results to {path}")


def eval_labels(limit: int | None = None) -> dict:
    """Compare the model's label with the label a maintainer put on the issue."""
    issues = [i for i in load_issues() if len([l for l in i["labels"] if l in LABELS]) == 1]
    issues = [i for i in issues if i["body"].strip()]
    if limit:
        issues = issues[:limit]
    if not issues:
        raise SystemExit("No issues with exactly one of bug/enhancement/question found.")

    llm = get_llm()
    correct, failed = 0, 0
    confusion: Counter = Counter()
    truth_counts: Counter = Counter()
    for n, issue in enumerate(issues, 1):
        truth = next(l for l in issue["labels"] if l in LABELS)
        truth_counts[truth] += 1
        try:
            pred = classify_issue(llm, issue["title"], issue["body"]).label
        except Exception:
            failed += 1
            pred = "failed"
        confusion[(truth, pred)] += 1
        correct += pred == truth
        if n % 20 == 0:
            print(f"  {n}/{len(issues)} done")

    majority_label, majority_count = truth_counts.most_common(1)[0]
    result = {
        "issues_tested": len(issues),
        "accuracy": round(correct / len(issues), 3),
        "failed_calls": failed,
        # An honest baseline: how well would "always guess the most common label" do?
        "baseline_always_guess": {"label": majority_label, "accuracy": round(majority_count / len(issues), 3)},
        "truth_counts": dict(truth_counts),
        "confusion (truth|predicted)": {f"{t}|{p}": c for (t, p), c in sorted(confusion.items())},
    }
    print(json.dumps(result, indent=2))
    _save("eval_labels", result)
    return result


def eval_duplicates(k: int = 5) -> dict:
    """For each hand-checked duplicate pair, does search find the original in the top k?"""
    if not settings.pairs_file.exists():
        raise SystemExit(
            f"{settings.pairs_file} not found. Run `python -m triage seed-pairs`, "
            "check the pairs on GitHub, and save the real ones there."
        )
    pairs = json.loads(settings.pairs_file.read_text(encoding="utf-8"))
    issues = {i["number"]: i for i in load_issues()}
    store = make_store(ISSUE_COLLECTION, get_embeddings())

    ranks: list[int | None] = []
    for pair in pairs:
        issue = issues[pair["issue"]]
        query = f"{issue['title']}\n{issue['body'][:1500]}"
        # Replay history: only issues filed before this one, and never itself.
        results = search_issues(store, query, k=10, before=issue["number"], exclude=issue["number"])
        numbers = [r["number"] for r in results]
        ranks.append(numbers.index(pair["duplicate_of"]) + 1 if pair["duplicate_of"] in numbers else None)

    total = len(ranks)
    hit = lambda n: round(sum(1 for r in ranks if r and r <= n) / total, 3)
    result = {
        "pairs_tested": total,
        "recall_at_1": hit(1),
        "recall_at_3": hit(3),
        f"recall_at_{k}": hit(k),
        "mean_reciprocal_rank": round(sum(1 / r for r in ranks if r) / total, 3),
        "missed_pairs": [p for p, r in zip(pairs, ranks) if r is None],
    }
    print(json.dumps(result, indent=2))
    _save("eval_duplicates", result)
    return result
