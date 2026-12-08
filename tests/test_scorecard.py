"""The page's scorecard (web/metrics.json) says what the committed reports say, no more."""

import json
import re

import pytest

from finrag import models, scorecard

CARD = json.loads(scorecard.OUT.read_text(encoding="utf-8"))
PAGE = (scorecard.ROOT / "web" / "index.html").read_text(encoding="utf-8")


def test_the_committed_file_matches_the_reports():
    # Fails when a report changes and web/metrics.json was not regenerated.
    assert scorecard.main(["--check"]) == 0


@pytest.mark.parametrize(("k", "n", "lo", "hi"), [
    (0, 8, 0.0, 0.324),    # no wrong answer on 8 traps still allows up to ~32 %
    (8, 8, 0.676, 1.0),
    (7, 8, 0.529, 0.978),
    (11, 12, 0.646, 0.985),
])
def test_wilson_intervals(k, n, lo, hi):
    assert scorecard.wilson(k, n) == (lo, hi)


def test_wilson_needs_cases():
    with pytest.raises(ValueError):
        scorecard.wilson(0, 0)


def test_a_rate_that_is_not_a_count_is_rejected():
    with pytest.raises(ValueError):
        scorecard._hits(0.9, 12, "recall@5")


def test_every_count_is_consistent():
    def counts(node):
        if isinstance(node, dict):
            if {"k", "n", "ci95"} <= node.keys():
                yield node
            for v in node.values():
                yield from counts(v)
        elif isinstance(node, list):
            for v in node:
                yield from counts(v)
    found = list(counts(CARD))
    assert found
    for c in found:
        assert 0 <= c["k"] <= c["n"] and c["n"] > 0
        assert c["ci95"][0] <= c["k"] / c["n"] <= c["ci95"][1]


def test_every_figure_names_a_report_that_exists():
    paths = [CARD["retrieval"][s]["report"] for s in ("seed", "figures")]
    paths += [p for m in CARD["models"] for p in m["reports"]]
    for rel in paths:
        assert (scorecard.ROOT / rel).is_file(), rel


def test_models_are_registered_and_the_default_comes_first():
    names = [m["name"] for m in CARD["models"]]
    assert names[0] == models.DEFAULT_MODEL and CARD["models"][0]["default"]
    for name in names:
        models.get(name)  # raises if not in the registry


def test_the_limits_are_shown_with_the_numbers():
    assert any("section" in limit for limit in CARD["limits"])


def test_the_page_renders_the_scorecard_from_the_file():
    assert 'id="scorecard"' in PAGE
    assert re.search(r'fetch\("/metrics\.json"\)', PAGE)
    # No figure is typed into the page: the section is empty until the file is read.
    section = PAGE.split('id="scorecard"', 1)[1].split("</section>", 1)[0]
    assert not re.search(r"\d+\s*/\s*\d+", section)
