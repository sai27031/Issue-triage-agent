"""Runs the whole workflow with a scripted fake model, so no Ollama or internet is needed."""
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command

from triage.graph import Classification, build_graph
from triage.indexer import (CODE_COLLECTION, ISSUE_COLLECTION, code_documents, issue_documents, make_store)


class ScriptedLLM(BaseChatModel):
    replies: list
    idx: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        reply = self.replies[min(self.idx, len(self.replies) - 1)]
        self.idx += 1
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(lambda _: schema(label="bug", confidence="high"))


def make_graph(tmp_path, issues, code_repo, replies, publisher=None):
    emb = DeterministicFakeEmbedding(size=64)
    issue_store = make_store(ISSUE_COLLECTION, emb, tmp_path / "db")
    issue_store.add_documents(issue_documents(issues))
    code_store = make_store(CODE_COLLECTION, emb, tmp_path / "db")
    code_store.add_documents(code_documents(code_repo, "mylib"))
    llm = ScriptedLLM(replies=replies)
    return build_graph(llm, issue_store, code_store, {i["number"]: i for i in issues}, publisher)


TOOL_CALL = AIMessage(content="", tool_calls=[
    {"name": "search_similar_issues", "args": {"query": "crash after sink closed"}, "id": "c1"}])
LOOKUP = AIMessage(content="", tool_calls=[
    {"name": "get_issue", "args": {"number": 1}, "id": "c2"}])
FINDINGS = AIMessage(content="- Similar issues: #1 - same crash\n- Related files: mylib/sinks.py"
                             "\n- Missing info: version")
DRAFT = AIMessage(content="Thanks! This looks related to #1. Which version are you on?")


def test_full_flow_approve_publishes(tmp_path, issues, code_repo):
    posted = []
    graph, scope = make_graph(tmp_path, issues, code_repo, [TOOL_CALL, LOOKUP, FINDINGS, DRAFT],
                              publisher=lambda s: posted.append(s["final_text"]) or True)
    scope.before = scope.exclude = 4
    thread = {"configurable": {"thread_id": "t1"}}

    out = graph.invoke({"issue_number": 4, "title": issues[3]["title"], "body": issues[3]["body"]}, thread)
    assert out["label"] == "bug"
    assert [c["tool"] for c in out["tool_calls"]] == ["search_similar_issues", "get_issue"]
    assert "#1" in out["findings"]
    assert out["__interrupt__"][0].value["draft"].startswith("Thanks!")

    out = graph.invoke(Command(resume={"action": "approve"}), thread)
    assert out["decision"] == "approve" and out["published"] is True
    assert posted == [DRAFT.content]


def test_reject_does_not_publish(tmp_path, issues, code_repo):
    posted = []
    findings = AIMessage(content="Similar issues: #1 - same crash\nMissing info: None")
    reply = AIMessage(content="This issue seems related to #N. What's the stacktrace?")
    graph, _ = make_graph(tmp_path, issues, code_repo, [TOOL_CALL, findings, reply],
                          publisher=lambda s: posted.append(1) or True)
    thread = {"configurable": {"thread_id": "t2"}}
    out = graph.invoke({"issue_number": None, "title": "t", "body": "b"}, thread)
    assert out["__interrupt__"][0].value["draft"] == "Thanks for reporting this issue."
    out = graph.invoke(Command(resume={"action": "reject"}), thread)
    assert out["decision"] == "reject" and posted == [] and not out.get("published")


def test_edit_uses_human_text(tmp_path, issues, code_repo):
    posted = []
    graph, _ = make_graph(tmp_path, issues, code_repo, [FINDINGS, DRAFT],
                          publisher=lambda s: posted.append(s["final_text"]) or True)
    thread = {"configurable": {"thread_id": "t3"}}
    graph.invoke({"issue_number": 9, "title": "t", "body": "b"}, thread)
    graph.invoke(Command(resume={"action": "edit", "text": "My own words"}), thread)
    assert posted == ["My own words"]


def test_search_records_similarity_scores(tmp_path, issues, code_repo):
    graph, scope = make_graph(tmp_path, issues, code_repo, [TOOL_CALL, FINDINGS, DRAFT])
    scope.before = 4
    out = graph.invoke({"title": "Crash", "body": "Sink closed"},
                       {"configurable": {"thread_id": "scores"}})
    assert any(hit["number"] == 1 for hit in out["retrieved"])
    assert all(hit["number"] < 4 and isinstance(hit["similarity"], float)
               for hit in out["retrieved"])


def test_findings_separate_verified_and_invented_numbers(tmp_path, issues, code_repo):
    findings = AIMessage(content="Similar issues: #1 and #999 - sink crashes")
    graph, _ = make_graph(tmp_path, issues, code_repo, [TOOL_CALL, LOOKUP, findings, DRAFT])
    out = graph.invoke({"title": "Crash", "body": "Sink closed"},
                       {"configurable": {"thread_id": "evidence"}})
    assert out["allowed_issues"] == [1]
    assert out["unverified"] == [999]


def test_draft_cannot_introduce_an_unverified_issue(tmp_path, issues, code_repo):
    invalid_lookup = AIMessage(content="", tool_calls=[
        {"name": "get_issue", "args": {"number": "none found"}, "id": "c2"}])
    reply = AIMessage(content="Looks related to #1.")
    graph, _ = make_graph(tmp_path, issues, code_repo, [TOOL_CALL, invalid_lookup, FINDINGS, reply])
    out = graph.invoke({"title": "Crash", "body": "Sink closed"},
                       {"configurable": {"thread_id": "draft"}})
    draft = out["__interrupt__"][0].value["draft"]
    assert out["allowed_issues"] == []
    assert out["unverified"] == [1]
    assert draft.strip() and "#1" not in draft
