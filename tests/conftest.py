import pytest

ISSUES = [
    {"number": 1, "title": "Crash when logging to a closed file", "body": "Logging after the sink is closed raises ValueError in the handler.",
     "state": "closed", "labels": ["bug"], "created_at": "2020-01-01", "comments": []},
    {"number": 2, "title": "Add JSON output option", "body": "Please support serialize to JSON lines for every record.",
     "state": "open", "labels": ["enhancement"], "created_at": "2020-01-02", "comments": []},
    {"number": 3, "title": "How do I rotate log files daily?", "body": "I want a new file every day. Which argument do I use?",
     "state": "closed", "labels": ["question"], "created_at": "2020-01-03",
     "comments": [{"author": "maintainer", "body": "Use rotation='00:00' when you call logger.add, it rotates at midnight."}]},
    {"number": 4, "title": "ValueError after sink closed", "body": "Same crash: I log after closing the file sink and get a ValueError.",
     "state": "open", "labels": ["bug"], "created_at": "2020-01-04",
     "comments": [{"author": "maintainer", "body": "This is a duplicate of #1, closing."}]},
]


@pytest.fixture
def issues():
    return ISSUES


@pytest.fixture
def code_repo(tmp_path):
    pkg = tmp_path / "repo" / "mylib"
    pkg.mkdir(parents=True)
    (pkg / "sinks.py").write_text(
        "class FileSink:\n    def write(self, message):\n        if self.closed:\n            raise ValueError('closed')\n"
    )
    (pkg / "empty.py").write_text("")
    return tmp_path / "repo"
