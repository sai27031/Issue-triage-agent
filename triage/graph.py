"""The LangGraph workflow:

    classify -> investigate (tool-calling agent) -> draft -> approve (human) -> publish

Only the 'investigate' step is a true agent loop: the model chooses which tools to
call and how many times. The other steps are fixed, because they do not need choices.
"""
import re
from typing import Callable, Literal, Optional, TypedDict

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from .config import settings
from .tools import SearchScope, build_tools

LABELS = ("bug", "enhancement", "question")


class Classification(BaseModel):
    """How to label a new GitHub issue."""

    label: Literal["bug", "enhancement", "question"] = Field(
        description="bug = something is broken; enhancement = a request for a new or better feature; "
        "question = the user needs help or information"
    )
    confidence: Literal["low", "medium", "high"]


class TriageState(TypedDict, total=False):
    issue_number: Optional[int]
    title: str
    body: str
    label: str
    confidence: str
    findings: str
    tool_calls: list
    retrieved: list  # issues the tools returned, with similarity scores
    unverified: list  # citations without both a search hit and a successful lookup
    allowed_issues: list  # issue numbers the draft may mention
    draft: str
    decision: str  # approve | edit | reject
    final_text: str
    published: bool


def classify_issue(llm, title: str, body: str) -> Classification:
    """Label one issue. Also used by the eval script."""
    structured = llm.with_structured_output(Classification)
    prompt = (
        "Choose the label that best matches the author's main intent.\n"
        "- question: asks for help configuring, using, or understanding existing behavior.\n"
        "- enhancement: asks to add or change a capability, default, or documentation.\n"
        "- bug: reports that an existing capability fails or contradicts documented behavior.\n\n"
        "Examples:\n"
        '"How can I write logs to a different file each day?" -> question\n'
        '"Please add a built-in JSON output format." -> enhancement\n'
        '"The documented file rotation setting raises an error with a valid value." -> bug\n\n'
        "An error mentioned while asking for configuration help can be a question. "
        "A request for support the project has never offered is an enhancement. "
        "A report of a regression is a bug even if its title is phrased as a question.\n\n"
        f"Issue title: {title}\n\nIssue body:\n{body[:3000]}"
    )
    return structured.invoke(prompt)


INVESTIGATE_PROMPT = """You help maintainers of the GitHub project {repo} triage a NEW issue.
Use your tools to:
1. Look for past issues that are duplicates of or closely related to the new issue.
2. Find the source files that are most likely related.
Rules for tools:
- Use at most 4 tool calls.
- Pass an integer from a search result to get_issue. If there is no promising result, skip get_issue.
- Read the issue body with get_issue before describing any connection. A search score alone is not evidence.
Then write short findings in exactly this form:
- Similar issues: "#number - the specific shared detail" (or "none found")
- Related files: "path - the specific function or class that matches" (or "none found")
- Missing info: what the reporter did not say (version, steps, error text), or "none"
Rules for findings:
- List at most 3 issues. Only list an issue if you can name a SPECIFIC shared detail, such as the same
  error text, function, or behavior. "Also deals with exceptions" is NOT specific enough. If nothing is
  specific, write "none found".
- Only mention issues and files that appeared in your tool results. Never invent numbers or paths."""

DRAFT_PROMPT = """Write a short draft reply to a new GitHub issue. A human maintainer will review it before it is posted.

Issue title: {title}
Issue body:
{body}

Suggested label: {label}
Research findings:
{findings}

Issue numbers you may mention: {allowed}

Rules:
- You are an AI assistant. Never say or imply that you read the code, ran anything, or reproduced the problem.
- Mention an issue number only if it is in the allowed list above. If the list is "none", mention no issue numbers.
- Describe verified issues as possibly related. Never say they are the same or fixed.
- Ask for a specific detail only when the "Missing info" line identifies it and the issue body omits it.
- If the "Missing info" line is absent or says "none", just acknowledge the report.
- Start directly with the reply. Omit introductions such as "Here's a draft reply".
- If the issue is already detailed, just acknowledge it and say what looks related.
- Never promise a fix or a date.
- Maximum 100 words. Output only the comment text."""


def build_graph(llm, issue_store, code_store, issues_by_number: dict[int, dict],
                publisher: Callable[[TriageState], bool] | None = None):
    """Returns (compiled_graph, scope). Set scope.before / scope.exclude before each run."""
    scope = SearchScope()
    tools = build_tools(issue_store, code_store, issues_by_number, scope)
    agent = create_agent(llm, tools, system_prompt=INVESTIGATE_PROMPT.format(repo=settings.repo))

    def classify(state: TriageState) -> dict:
        try:
            result = classify_issue(llm, state["title"], state["body"])
            return {"label": result.label, "confidence": result.confidence}
        except Exception as exc:  # local models sometimes return bad JSON
            print(f"Warning: classification failed ({exc}). Using 'unknown'.")
            return {"label": "unknown", "confidence": "low"}

    def investigate(state: TriageState) -> dict:
        question = f"New issue title: {state['title']}\n\nBody:\n{state['body'][:3000]}"
        result = agent.invoke(
            {"messages": [("user", question)]},
            config={"recursion_limit": settings.max_agent_steps},
        )
        messages = result["messages"]
        calls = [
            {"tool": call["name"], "args": call["args"]}
            for m in messages
            if isinstance(m, AIMessage)
            for call in (m.tool_calls or [])
        ]
        findings = str(
            next(
                (m.content for m in reversed(messages) if isinstance(m, AIMessage) and m.content),
                "No findings.",
            )
        )

        search_text = "\n".join(
            str(m.content) for m in messages
            if isinstance(m, ToolMessage) and m.name == "search_similar_issues"
        )
        retrieved = [
            {"number": int(n), "similarity": float(sim)}
            for n, sim in re.findall(r"^#(\d+) \[.*?similarity=(-?[\d.]+)", search_text, re.MULTILINE)
        ]
        searched = {hit["number"] for hit in retrieved}
        reviewed = set()
        for message in messages:
            if isinstance(message, ToolMessage) and message.name == "get_issue" and message.status == "success":
                header = re.match(r"^#(\d+) \[", str(message.content))
                if header:
                    reviewed.add(int(header[1]))
        cited = {int(n) for n in re.findall(r"#(\d+)", findings)}
        allowed = cited & searched & reviewed
        return {
            "findings": findings,
            "tool_calls": calls,
            "retrieved": retrieved,
            "unverified": sorted(cited - allowed),
            "allowed_issues": sorted(allowed),
        }

    def draft(state: TriageState) -> dict:
        allowed_issues = state.get("allowed_issues", [])
        findings = "\n".join(
            line for line in state.get("findings", "").splitlines()
            if line.startswith(("Similar issues:", "- Similar issues:", "Missing info:", "- Missing info:"))
            and not set(map(int, re.findall(r"#(\d+)", line))).intersection(state.get("unverified", []))
        )
        missing_info = re.search(r"^(?:-\s*)?Missing info:[ \t]*(.*)$", findings, re.IGNORECASE | re.MULTILINE)
        acknowledgment = "Thanks for reporting this issue."
        if not missing_info or missing_info[1].strip().casefold().rstrip(".") in ("", "none", "n/a"):
            if allowed_issues:
                references = ", ".join(f"#{number}" for number in allowed_issues)
                acknowledgment += f" This may be related to {references}."
            return {"draft": acknowledgment}

        prompt = DRAFT_PROMPT.format(
            title=state["title"],
            body=state["body"][:2000],
            label=state.get("label", "unknown"),
            findings=findings,
            allowed=", ".join(f"#{n}" for n in allowed_issues) or "none",
        )
        reply = str(llm.invoke(prompt).content).strip()
        cited = {int(n) for n in re.findall(r"#(\d+)", reply)}
        if not reply or cited.difference(allowed_issues) or re.search(r"#N\b", reply, re.IGNORECASE):
            reply = acknowledgment
        return {"draft": reply}

    def approve(state: TriageState) -> dict:
        # Pauses the graph. The caller resumes it with {"action": ..., "text": ...}.
        answer = interrupt({"draft": state["draft"], "label": state.get("label")})
        action = answer.get("action", "reject")
        text = answer.get("text") or state["draft"]
        return {"decision": action, "final_text": text}

    def after_approve(state: TriageState) -> str:
        return "publish" if state.get("decision") in ("approve", "edit") else END

    def publish(state: TriageState) -> dict:
        done = publisher(state) if publisher else False
        return {"published": done}

    graph = StateGraph(TriageState)
    graph.add_node("classify", classify)
    graph.add_node("investigate", investigate)
    graph.add_node("draft", draft)
    graph.add_node("approve", approve)
    graph.add_node("publish", publish)
    graph.add_edge(START, "classify")
    graph.add_edge("classify", "investigate")
    graph.add_edge("investigate", "draft")
    graph.add_edge("draft", "approve")
    graph.add_conditional_edges("approve", after_approve, {"publish": "publish", END: END})
    graph.add_edge("publish", END)
    return graph.compile(checkpointer=MemorySaver()), scope
