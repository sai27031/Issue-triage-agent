import asyncio

from langchain_core.embeddings import DeterministicFakeEmbedding
from mcp.shared.memory import create_connected_server_and_client_session

from triage.indexer import CODE_COLLECTION, ISSUE_COLLECTION, code_documents, issue_documents, make_store
from triage.mcp_server import create_server


def test_mcp_tools_and_replay_scope(tmp_path, issues, code_repo):
    embeddings = DeterministicFakeEmbedding(size=64)
    issue_store = make_store(ISSUE_COLLECTION, embeddings, tmp_path / "db")
    code_store = make_store(CODE_COLLECTION, embeddings, tmp_path / "db")
    issue_store.add_documents(issue_documents(issues))
    code_store.add_documents(code_documents(code_repo, "mylib"))
    server = create_server(issue_store, code_store, issues, before=3)

    async def check():
        async with create_connected_server_and_client_session(server) as client:
            tools = (await client.list_tools()).tools
            assert {t.name for t in tools} == {"get_issue", "search_similar_issues", "search_code_files"}
            assert all(t.annotations.readOnlyHint for t in tools)
            hits = await client.call_tool("search_similar_issues", {"query": "closed sink"})
            assert {line.split()[0] for line in hits.content[0].text.splitlines()} == {"#1", "#2"}
            code = await client.call_tool("search_code_files", {"query": "closed sink"})
            assert "mylib/sinks.py" in code.content[0].text
            issue = await client.call_tool("get_issue", {"number": 1})
            assert issues[0]["title"] in issue.content[0].text
            hidden = await client.call_tool("get_issue", {"number": 3})
            assert hidden.content[0].text == "Issue #3 not found."

    asyncio.run(check())
