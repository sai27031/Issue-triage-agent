"""The tools the agent can call. The agent decides which ones to use and when."""
from dataclasses import dataclass

from langchain_core.tools import tool

from .indexer import search_code, search_issues


@dataclass
class SearchScope:
    """Set per run. Lets us replay an old issue as if it was brand new:
    only issues filed BEFORE it can be returned, and never the issue itself."""

    before: int | None = None
    exclude: int | None = None


def build_tools(issue_store, code_store, issues_by_number: dict[int, dict], scope: SearchScope) -> list:
    @tool
    def search_similar_issues(query: str) -> str:
        """Search past GitHub issues for ones similar to the query. Use this to find
        duplicates or earlier discussions. The query should describe the problem in plain words."""
        results = search_issues(issue_store, query, k=5, before=scope.before, exclude=scope.exclude)
        if not results:
            return "No similar issues found."
        return "\n".join(
            f"#{r['number']} [{r['state']}] labels={r['labels'] or 'none'} "
            f"similarity={r['similarity']} title={r['title']!r}"
            for r in results
        )

    @tool
    def search_code_files(query: str) -> str:
        """Search the project's source code for files related to the query.
        Use this to find which module or function the problem may be in."""
        results = search_code(code_store, query, k=4)
        if not results:
            return "No code found."
        return "\n\n".join(f"{r['path']} (similarity={r['similarity']})\n{r['snippet']}" for r in results)

    @tool
    def get_issue(number: int) -> str:
        """Read one past issue in full (title, state, labels, body and first comments).
        Use this to check if a similar issue really matches, and how it was resolved."""
        issue = issues_by_number.get(number)
        if issue is None or (scope.before is not None and number >= scope.before):
            return f"Issue #{number} not found."
        comments = "\n".join(
            f"- {c['author']}: {c['body'][:400]}" for c in issue.get("comments", [])[:3]
        )
        return (
            f"#{issue['number']} [{issue['state']}] labels={issue['labels']}\n"
            f"Title: {issue['title']}\n\n{issue['body'][:1500]}\n\nFirst comments:\n{comments or 'none'}"
        )

    return [search_similar_issues, search_code_files, get_issue]
