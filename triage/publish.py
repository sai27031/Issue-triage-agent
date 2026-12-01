"""Posts the approved reply and label to GitHub. Only runs when you pass --post."""
import requests

from .config import settings


def _headers() -> dict:
    if not settings.github_token:
        raise SystemExit("Posting needs GITHUB_TOKEN in .env (with write access to the repo).")
    return {"Accept": "application/vnd.github+json", "Authorization": f"Bearer {settings.github_token}"}


def post_comment(repo: str, number: int, body: str) -> None:
    url = f"https://api.github.com/repos/{repo}/issues/{number}/comments"
    requests.post(url, headers=_headers(), json={"body": body}, timeout=30).raise_for_status()


def add_label(repo: str, number: int, label: str) -> None:
    url = f"https://api.github.com/repos/{repo}/issues/{number}/labels"
    requests.post(url, headers=_headers(), json={"labels": [label]}, timeout=30).raise_for_status()


def make_publisher(repo: str):
    """Build the function the graph calls after a human approves."""

    def publisher(state: dict) -> bool:
        number = state.get("issue_number")
        if not number:
            print("No issue number given, so nothing was posted.")
            return False
        post_comment(repo, number, state["final_text"])
        if state.get("label") in ("bug", "enhancement", "question"):
            add_label(repo, number, state["label"])
        print(f"Posted comment and label to {repo}#{number}")
        return True

    return publisher
