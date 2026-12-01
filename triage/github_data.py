"""Step 1: download issues (with comments) and the source code of the target repo."""
import json
import subprocess
import time
from pathlib import Path

import requests

from .config import settings


def _headers() -> dict:
    headers = {"Accept": "application/vnd.github+json"}
    if settings.github_token:
        headers["Authorization"] = f"Bearer {settings.github_token}"
    return headers


def _request(url: str, params: dict | None = None) -> requests.Response:
    """GET with retries for network problems and simple rate-limit handling."""
    for attempt in range(6):
        try:
            resp = requests.get(url, headers=_headers(), params=params, timeout=30)
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
            wait = 2 ** (attempt + 1)
            print(f"Network problem ({type(exc).__name__}). Retrying in {wait}s...")
            time.sleep(wait)
            continue
        limited = resp.status_code in (403, 429) and resp.headers.get("X-RateLimit-Remaining") == "0"
        if not limited:
            resp.raise_for_status()
            return resp
        reset = int(resp.headers.get("X-RateLimit-Reset", time.time() + 60))
        wait = max(reset - int(time.time()), 1) + 1
        print(f"Rate limit reached. Waiting {wait}s...")
        time.sleep(wait)
    raise RuntimeError("Request kept failing after 6 tries. Check your internet and GITHUB_TOKEN.")


def _get_all_pages(url: str, params: dict | None = None) -> list:
    results: list = []
    while url:
        resp = _request(url, params)
        results.extend(resp.json())
        url = resp.links.get("next", {}).get("url")
        params = None  # the "next" URL already contains the params
        time.sleep(0.2)
    return results


def download_issues(repo: str | None = None, out_file: Path | None = None) -> list[dict]:
    repo = repo or settings.repo
    out_file = out_file or settings.issues_file
    if not settings.github_token:
        print("Warning: no GITHUB_TOKEN set. You get only 60 requests/hour and this will stall.")

    raw = _get_all_pages(
        f"https://api.github.com/repos/{repo}/issues",
        {"state": "all", "per_page": 100},
    )
    # This endpoint also returns pull requests. Remove them.
    issues = [i for i in raw if "pull_request" not in i]
    print(f"Found {len(issues)} issues (removed {len(raw) - len(issues)} pull requests)")

    cleaned = []
    for n, issue in enumerate(issues, 1):
        comments = []
        if issue["comments"] > 0:
            for c in _get_all_pages(issue["comments_url"], {"per_page": 100}):
                comments.append({"author": c["user"]["login"], "body": c["body"] or ""})
        cleaned.append(
            {
                "number": issue["number"],
                "title": issue["title"],
                "body": issue["body"] or "",
                "state": issue["state"],
                "labels": [label["name"] for label in issue["labels"]],
                "created_at": issue["created_at"],
                "comments": comments,
            }
        )
        if n % 25 == 0:
            print(f"  fetched comments for {n}/{len(issues)} issues")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(cleaned, indent=2), encoding="utf-8")
    print(f"Saved {len(cleaned)} issues to {out_file}")
    return cleaned


def clone_code(repo: str | None = None, dest: Path | None = None) -> Path:
    repo = repo or settings.repo
    dest = dest or settings.code_dir
    if dest.exists():
        print(f"Code already at {dest}. Delete that folder to download again.")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", f"https://github.com/{repo}.git", str(dest)],
        check=True,
    )
    print(f"Cloned {repo} to {dest}")
    return dest