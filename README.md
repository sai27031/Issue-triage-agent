# Issue Triage Agent

[Try the interactive demo](https://issue-triage-agent.vercel.app/) to review a recorded run on Loguru #237. Review decisions stay in your browser.

An open-source agent that triages new GitHub issues. For each issue it:

1. **Labels it** (`bug`, `enhancement` or `question`).
2. **Investigates** with a tool-calling agent: searches past issues for duplicates and searches the source code for related files.
3. **Drafts a maintainer reply** that cites only what the tools really found.
4. **Waits for a human** to approve, edit or reject before anything is posted.

Built with LangChain, LangGraph, Chroma (vector search) and a local Ollama model. No paid API needed.

```
issue -> classify -> investigate (agent + tools) -> draft -> human approval -> publish
                           |
              search_similar_issues / search_code_files / get_issue
```

## Why an agent and not a plain script

Only the **investigate** step is an agent. The model decides which tool to call, in what order, and when it has enough evidence. A short vague issue needs more searches than a detailed one. The other steps are fixed because they need no decisions. A step limit (`MAX_AGENT_STEPS`) stops runaway loops.

## Setup (macOS)

You need Python 3.11 or newer (`python3 --version`). If it is older: `brew install python@3.12`.

```bash
# 1. Local models (free)
brew install ollama
ollama serve                      # keep this running in another terminal tab
ollama pull llama3.2
ollama pull nomic-embed-text

# 2. Project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # then put your GITHUB_TOKEN in .env

# 3. Check everything works (no internet or Ollama needed for these)
python -m pytest tests
```

## Run it

```bash
python -m triage download         # issues + comments + source code of the target repo
python -m triage index            # build the search index
python -m triage triage --number 237      # replay an old issue as if it was just filed
python -m triage triage --title "Crash when sink is closed" --body "Steps: ..."
```

When you replay `--number N`, the agent can only see issues filed **before** N, and never N itself. That keeps the test fair.

To post to GitHub, add `--post`. It needs a token with write access to `TARGET_REPO`, so use a repo you own for that.

## Connect an MCP client

After setup, download and index the repository as shown above. Keep Ollama running
for semantic searches. Open the project root in VS Code on macOS or Linux and
start `issue-triage` from `.vscode/mcp.json`. Other MCP clients can launch
`python -m triage.mcp_server` over stdio from the project root using the virtual
environment's Python interpreter.

The server exposes the same read-only tools as the graph. Try asking the client
to call `get_issue` with number 227, then use `search_similar_issues` and
`search_code_files` with the query "Coroutine sink exceptions". Retrieved
content goes to your connected client, so use a client you trust with the repository.

Append `--before 237` to the server arguments to restrict issue lookup and
search to earlier issues. Code search uses the indexed source snapshot.
Publishing remains in the CLI's human approval workflow.

### Verify the MCP tools

In a live stdio session with the local Loguru index and Ollama, the query
`Coroutine sink exceptions` returned #227 as the closest issue and
`loguru/_logger.py` as the top code match. The client also retrieved #227
with `get_issue`. The automated MCP test uses deterministic embeddings so it
can run offline.

If Ollama reports a Metal command queue or buffer allocation error on macOS,
quit the running Ollama server and start it in CPU mode for this session:

```bash
LLAMA_ARG_DEVICE=none LLAMA_ARG_N_GPU_LAYERS=0 ollama serve
```

## Measure it

```bash
python -m triage eval-labels --limit 40      # label accuracy vs. maintainers' labels
python -m triage eval-dups                   # does search find the original in the top 5?
```

Duplicate retrieval uses six reviewed Loguru pairs in [evals/duplicate_pairs.json](evals/duplicate_pairs.json). To expand the benchmark, run `python -m triage seed-pairs` and review the issue reports and comments before adding pairs. Results are saved in `evals/results/`.

### Results

| Test | Setup | Result |
|------|-------|--------|
| Label accuracy | Llama 3.2, 40 Loguru issues | 40% (16/40), matching the majority-label baseline |
| Duplicate search | nomic-embed-text, 6 reviewed pairs | Recall@1 50% (3/6), recall@5 66.7% (4/6), MRR 0.556 |

The revised classification prompt improved accuracy from 32.5% to 40% on the same 40 issues. It still predicted `bug` for 29 issues, nine of which carried that label. The duplicate benchmark is small, so a single pair changes recall by about 17 percentage points.

### Live GitHub publishing

The publishing smoke test used this repository. The test called the same publisher used after human approval, verified through the GitHub API that the reply and `question` label were present, then closed the issue and confirmed its closed status. [View the closed test issue](https://github.com/sai27031/Issue-triage-agent/issues/1).

## Project layout

```
triage/
  config.py        settings from .env
  github_data.py   download issues and code
  indexer.py       chunking, embeddings, Chroma search (the RAG part)
  tools.py         the agent's three tools
  graph.py         the LangGraph workflow
  publish.py       posts the approved reply
  evals.py         label and duplicate evals
  seed_pairs.py    proposes duplicate pairs to review
tests/             offline tests using a scripted fake model
```

## Known limits

- Small local models sometimes return bad structured output. Classification falls back to `unknown` instead of crashing.
- The index is built once. New issues are not added automatically yet.
- No GitHub Action yet. A hosted model is needed for that, because Actions cannot run Ollama easily. Set `LLM_MODEL` to another provider (for example `anthropic:...`) and install its LangChain package.

## License

MIT
