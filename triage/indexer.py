"""Step 2: turn issues and code into searchable chunks (the RAG part)."""
import json
import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from .config import settings

ISSUE_COLLECTION = "issues"
CODE_COLLECTION = "code"

# Chunk settings. These are the numbers to experiment with and report in your README.
ISSUE_CHUNK_SIZE = 1000
ISSUE_CHUNK_OVERLAP = 100
CODE_CHUNK_SIZE = 1200
CODE_CHUNK_OVERLAP = 150

# Embedding is sent to Ollama in small batches. One giant request can crash its runner.
EMBED_BATCH_SIZE = 32
MAX_CHUNK_CHARS = 2000  # hard cap, so no chunk can be huge


def load_issues(path: Path | None = None) -> list[dict]:
    path = path or settings.issues_file
    if not path.exists():
        raise SystemExit(f"{path} not found. Run: python -m triage download")
    return json.loads(path.read_text(encoding="utf-8"))


def issue_documents(issues: list[dict]) -> list[Document]:
    """One kind='issue' chunk set per issue body, plus kind='comment' chunks for human comments."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=ISSUE_CHUNK_SIZE, chunk_overlap=ISSUE_CHUNK_OVERLAP
    )
    docs: list[Document] = []
    for issue in issues:
        meta = {
            "number": issue["number"],
            "title": issue["title"],
            "state": issue["state"],
            "labels": ",".join(issue["labels"]),
        }
        body = issue["body"].strip()
        # Put the title in every chunk so a chunk from the middle of a long
        # issue still carries the topic.
        for chunk in splitter.split_text(body) or [""]:
            text = f"Issue #{issue['number']}: {issue['title']}\n{chunk}".strip()
            docs.append(Document(page_content=text, metadata={**meta, "kind": "issue"}))

        for comment in issue.get("comments", []):
            text = comment["body"].strip()
            if len(text) < 40 or comment["author"].endswith("[bot]"):
                continue
            for chunk in splitter.split_text(text):
                docs.append(
                    Document(
                        page_content=f"Comment on #{issue['number']} ({issue['title']}):\n{chunk}",
                        metadata={**meta, "kind": "comment", "author": comment["author"]},
                    )
                )
    return docs


def code_documents(code_dir: Path | None = None, subdir: str | None = None) -> list[Document]:
    code_dir = code_dir or settings.code_dir
    subdir = subdir if subdir is not None else settings.code_subdir
    root = code_dir / subdir
    if not root.exists():
        raise SystemExit(f"{root} not found. Run: python -m triage download")
    splitter = RecursiveCharacterTextSplitter.from_language(
        Language.PYTHON, chunk_size=CODE_CHUNK_SIZE, chunk_overlap=CODE_CHUNK_OVERLAP
    )
    docs: list[Document] = []
    for path in sorted(root.rglob("*.py")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if not text.strip():
            continue
        rel = str(path.relative_to(code_dir))
        for chunk in splitter.split_text(text):
            docs.append(Document(page_content=f"File: {rel}\n{chunk}", metadata={"path": rel, "kind": "code"}))
    return docs


def make_store(name: str, embeddings, persist_dir: Path | None = None) -> Chroma:
    persist_dir = persist_dir or settings.chroma_dir
    return Chroma(
        collection_name=name,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
        collection_metadata={"hnsw:space": "cosine"},  # cosine distance
    )


def add_documents_safely(store: Chroma, docs: list[Document], label: str) -> int:
    """Add documents in small batches. If a batch fails, retry its chunks one by one,
    skip the ones that still fail, and stop early if too many fail (Ollama is broken)."""
    skipped = 0
    for start in range(0, len(docs), EMBED_BATCH_SIZE):
        batch = [
            Document(page_content=d.page_content[:MAX_CHUNK_CHARS], metadata=d.metadata)
            for d in docs[start : start + EMBED_BATCH_SIZE]
        ]
        try:
            store.add_documents(batch)
        except Exception:
            for doc in batch:
                try:
                    store.add_documents([doc])
                except Exception as exc:
                    skipped += 1
                    where = doc.metadata.get("number") or doc.metadata.get("path")
                    print(f"  skipped one {label} chunk ({where}): {str(exc)[:100]}")
            if skipped > max(20, len(docs) // 20):
                raise RuntimeError(
                    f"Too many {label} chunks failed ({skipped}). Check that Ollama is running "
                    "and that `ollama list` shows nomic-embed-text."
                )
        done = min(start + EMBED_BATCH_SIZE, len(docs))
        if (start // EMBED_BATCH_SIZE) % 10 == 0 or done == len(docs):
            print(f"  {label}: {done}/{len(docs)} chunks")
    return skipped


def build_index(embeddings, persist_dir: Path | None = None, issues_path: Path | None = None,
                code_dir: Path | None = None, subdir: str | None = None) -> dict:
    persist_dir = persist_dir or settings.chroma_dir
    if persist_dir.exists():
        shutil.rmtree(persist_dir)  # rebuild from scratch so we never get duplicates

    issue_docs = issue_documents(load_issues(issues_path))
    code_docs = code_documents(code_dir, subdir)

    skipped_issues = add_documents_safely(make_store(ISSUE_COLLECTION, embeddings, persist_dir), issue_docs, "issue")
    skipped_code = add_documents_safely(make_store(CODE_COLLECTION, embeddings, persist_dir), code_docs, "code")
    stats = {
        "issue_chunks": len(issue_docs) - skipped_issues,
        "code_chunks": len(code_docs) - skipped_code,
        "skipped": skipped_issues + skipped_code,
    }
    print(f"Indexed {stats['issue_chunks']} issue chunks and {stats['code_chunks']} code chunks "
          f"({stats['skipped']} skipped)")
    return stats


def _issue_filter(kind: str, before: int | None, exclude: int | None) -> dict:
    conditions: list[dict] = [{"kind": {"$eq": kind}}]
    if before is not None:
        conditions.append({"number": {"$lt": before}})
    if exclude is not None:
        conditions.append({"number": {"$ne": exclude}})
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def search_issues(store: Chroma, query: str, k: int = 5, before: int | None = None,
                  exclude: int | None = None, kind: str = "issue") -> list[dict]:
    """Return the k best DIFFERENT issues for a query (best chunk per issue).

    before: only look at issues with a lower number (what existed when this issue was filed).
    exclude: never return this issue number (the issue itself).
    """
    hits = store.similarity_search_with_score(
        query, k=k * 4, filter=_issue_filter(kind, before, exclude)
    )
    best: dict[int, dict] = {}
    for doc, distance in hits:
        number = doc.metadata["number"]
        similarity = 1 - distance
        if number not in best or similarity > best[number]["similarity"]:
            best[number] = {
                "number": number,
                "title": doc.metadata["title"],
                "state": doc.metadata["state"],
                "labels": doc.metadata["labels"],
                "similarity": round(similarity, 3),
                "snippet": doc.page_content[:300].replace("\n", " "),
            }
    return sorted(best.values(), key=lambda r: r["similarity"], reverse=True)[:k]


def search_code(store: Chroma, query: str, k: int = 4) -> list[dict]:
    hits = store.similarity_search_with_score(query, k=k)
    return [
        {"path": doc.metadata["path"], "similarity": round(1 - d, 3), "snippet": doc.page_content[:400]}
        for doc, d in hits
    ]