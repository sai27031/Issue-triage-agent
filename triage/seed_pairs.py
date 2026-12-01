"""Finds likely duplicate pairs by reading comments, to save you hand-labeling time.

It only proposes candidates. YOU must open each pair on GitHub, confirm it is a real
duplicate, and copy the good ones into evals/duplicate_pairs.json.
"""
import json
import re

from .config import settings
from .indexer import load_issues

# "duplicate of #12", "same issue as #12", "closing in favor of https://github.com/x/y/issues/12", ...
PATTERN = re.compile(
    r"(?:duplicate(?:d)? of|dupe of|dup of|same (?:issue |problem )?as|"
    r"closing in favou?r of|already (?:reported|tracked|covered) (?:in|by)|"
    r"this is (?:a )?duplicate of)\s*:?\s*"
    r"(?:https?://github\.com/[\w.-]+/[\w.-]+/issues/|#)(\d+)",
    re.IGNORECASE,
)


def find_candidates(issues: list[dict]) -> list[dict]:
    known = {i["number"] for i in issues}
    found: dict[tuple[int, int], dict] = {}
    for issue in issues:
        texts = [("body", issue["body"])] + [(f"comment by {c['author']}", c["body"]) for c in issue["comments"]]
        for where, text in texts:
            for match in PATTERN.finditer(text or ""):
                original = int(match.group(1))
                # The original must be an older issue that we actually have.
                if original != issue["number"] and original in known and original < issue["number"]:
                    found[(issue["number"], original)] = {
                        "issue": issue["number"],
                        "duplicate_of": original,
                        "evidence": f"{where}: ...{text[max(0, match.start() - 30):match.end() + 10]}...".replace("\n", " "),
                    }
    return sorted(found.values(), key=lambda c: c["issue"])


def run() -> None:
    candidates = find_candidates(load_issues())
    settings.candidates_file.parent.mkdir(parents=True, exist_ok=True)
    settings.candidates_file.write_text(json.dumps(candidates, indent=2), encoding="utf-8")
    print(f"Found {len(candidates)} candidate pairs -> {settings.candidates_file}")
    print("Review each on GitHub, then copy the REAL duplicates into evals/duplicate_pairs.json")
    for c in candidates[:20]:
        print(f"  #{c['issue']} -> #{c['duplicate_of']}   {c['evidence'][:90]}")
