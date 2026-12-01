from triage.seed_pairs import find_candidates


def test_finds_duplicate_from_comment(issues):
    pairs = find_candidates(issues)
    assert [(p["issue"], p["duplicate_of"]) for p in pairs] == [(4, 1)]


def test_ignores_unknown_and_newer_issue_numbers():
    issues = [
        {"number": 5, "title": "a", "body": "duplicate of #99", "comments": []},
        {"number": 2, "title": "b", "body": "same issue as #5", "comments": []},
    ]
    assert find_candidates(issues) == []  # #99 unknown, #5 is newer than #2


def test_understands_full_urls():
    issues = [
        {"number": 1, "title": "a", "body": "", "comments": []},
        {"number": 3, "title": "b", "body": "Closing in favor of https://github.com/o/r/issues/1", "comments": []},
    ]
    assert len(find_candidates(issues)) == 1
