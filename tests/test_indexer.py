from langchain_core.embeddings import DeterministicFakeEmbedding

from triage.indexer import (CODE_COLLECTION, ISSUE_COLLECTION, code_documents, issue_documents,
                            make_store, search_code, search_issues)


def test_issue_documents_have_title_and_kinds(issues):
    docs = issue_documents(issues)
    kinds = {d.metadata["kind"] for d in docs}
    assert kinds == {"issue", "comment"}
    assert all(d.page_content.startswith(("Issue #", "Comment on #")) for d in docs)


def test_short_comments_and_bots_are_skipped():
    issues = [{"number": 1, "title": "t", "body": "body text here", "state": "open", "labels": [],
               "comments": [{"author": "x", "body": "ok"}, {"author": "dependabot[bot]", "body": "x" * 100}]}]
    assert {d.metadata["kind"] for d in issue_documents(issues)} == {"issue"}


def test_code_documents_skip_empty_files(code_repo):
    docs = code_documents(code_repo, "mylib")
    assert docs and all(d.metadata["path"] == "mylib/sinks.py" for d in docs)


def test_search_replays_history(tmp_path, issues):
    emb = DeterministicFakeEmbedding(size=64)
    store = make_store(ISSUE_COLLECTION, emb, tmp_path / "db")
    store.add_documents(issue_documents(issues))

    results = search_issues(store, "crash logging after sink closed", k=5, before=4, exclude=4)
    numbers = [r["number"] for r in results]
    assert 4 not in numbers          # never the issue itself
    assert all(n < 4 for n in numbers)  # never newer issues
    assert len(numbers) == len(set(numbers))  # one result per issue


def test_search_code(tmp_path, code_repo):
    emb = DeterministicFakeEmbedding(size=64)
    store = make_store(CODE_COLLECTION, emb, tmp_path / "db")
    store.add_documents(code_documents(code_repo, "mylib"))
    assert search_code(store, "closed sink", k=2)[0]["path"] == "mylib/sinks.py"
