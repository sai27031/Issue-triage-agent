"""All settings come from environment variables. A .env file is loaded if present."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Chroma sends anonymous usage data by default. Turn it off.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    # Which GitHub repo we triage issues for.
    repo: str = os.getenv("TARGET_REPO", "Delgan/loguru")
    # Folder inside that repo that holds the source code we want to search.
    code_subdir: str = os.getenv("CODE_SUBDIR", "loguru")
    github_token: str | None = os.getenv("GITHUB_TOKEN") or None

    # "provider:model". Any provider LangChain supports works if its package is installed.
    llm_model: str = os.getenv("LLM_MODEL", "ollama:llama3.1")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "ollama:nomic-embed-text")

    # Hard limit on agent steps. Stops runaway loops and runaway cost.
    max_agent_steps: int = int(os.getenv("MAX_AGENT_STEPS", "12"))

    @property
    def data_dir(self) -> Path:
        return ROOT / "data"

    @property
    def issues_file(self) -> Path:
        return self.data_dir / "issues.json"

    @property
    def code_dir(self) -> Path:
        return self.data_dir / "repo"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def candidates_file(self) -> Path:
        return self.data_dir / "duplicate_candidates.json"

    @property
    def pairs_file(self) -> Path:
        return ROOT / "evals" / "duplicate_pairs.json"

    @property
    def results_dir(self) -> Path:
        return ROOT / "evals" / "results"


settings = Settings()
