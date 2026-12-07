"""Expose the triage agent's retrieval tools over MCP stdio."""
import argparse

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from .config import settings
from .indexer import CODE_COLLECTION, ISSUE_COLLECTION, load_issues, make_store
from .models import get_embeddings
from .tools import SearchScope, build_tools


def create_server(issue_store, code_store, issues, before: int | None = None) -> FastMCP:
    server = FastMCP("Issue Triage Agent")
    scope = SearchScope(before=before, exclude=before)
    by_number = {issue["number"]: issue for issue in issues}
    for tool in build_tools(issue_store, code_store, by_number, scope):
        server.add_tool(
            tool.func,
            name=tool.name,
            description=tool.description,
            annotations=ToolAnnotations(readOnlyHint=True),
        )
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=int, help="Only show issues older than this number")
    args = parser.parse_args()
    issues = load_issues()
    if not (settings.chroma_dir / "chroma.sqlite3").is_file():
        parser.error("Missing Chroma index. Run python -m triage index first.")
    embeddings = get_embeddings()
    server = create_server(
        make_store(ISSUE_COLLECTION, embeddings),
        make_store(CODE_COLLECTION, embeddings),
        issues,
        args.before,
    )
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
