"""answer(): a copied excerpt is retried once, then refused at stage "form"."""

import pytest

from finrag import answer as ans
from finrag import scope
from finrag.config import Settings

PASSAGE = {"ticker": "ACME", "form": "10-K", "period": "2025-09-27", "section": "7",
           "section_title": "MD&A", "url": "u", "fiscal_year": 2025,
           "text": ("Net sales increased during 2025 compared to 2024 primarily due to higher "
                    "net sales of widgets and services in every region. The strength of foreign "
                    "currencies relative to the U.S. dollar had a favorable impact on net sales "
                    "during 2025. Total net sales | 12,345 | 8 | 11,430")}
COPY = "[1] (ACME 10-K 2025-09-27, MD&A)\n" + PASSAGE["text"]
GOOD = "Acme's total net sales in 2025 were 12,345 million dollars [1]."
S = Settings(sec_user_agent="x y@z", min_score=0.55)


class Store:
    def search(self, query, k, tickers=frozenset(), years=frozenset()):
        return [(0.8, PASSAGE)]


@pytest.fixture
def sc(filing_10k, sec_names):
    return scope.Scope.build([filing_10k], sec_names)


def scripted(*replies):
    """A fake model that answers each call with the next reply, and records the prompts."""
    prompts = []

    def llm(prompt, settings):
        prompts.append(prompt)
        return replies[len(prompts) - 1]
    return llm, prompts


def test_a_good_first_answer_is_not_retried(sc):
    llm, prompts = scripted(GOOD)
    a = ans.answer("What were Acme's total net sales?", sc, Store(), S, llm=llm)
    assert (a.stage, a.answer, a.copied) == ("answered", GOOD, False)
    assert len(prompts) == 1


def test_a_copy_is_retried_once_and_the_answer_kept(sc):
    llm, prompts = scripted(COPY, GOOD)
    a = ans.answer("What were Acme's total net sales?", sc, Store(), S, llm=llm)
    assert (a.stage, a.answer, a.copied) == ("answered", GOOD, False)
    assert len(prompts) == 2
    # The retry says why, and the prompt still ends where the answer starts.
    assert ans.RETRY in prompts[1] and prompts[1].endswith("Answer:")
    assert prompts[1].replace(ans.RETRY + "\n", "") == prompts[0]


def test_two_copies_are_refused_at_stage_form(sc):
    llm, prompts = scripted(COPY, COPY)
    a = ans.answer("What were Acme's total net sales?", sc, Store(), S, llm=llm)
    assert a.refused and a.stage == "form" and a.answer == ans.REFUSAL
    assert a.copied and len(prompts) == 2


def test_a_refusal_after_a_copy_stays_a_refusal(sc):
    llm, _ = scripted(COPY, ans.REFUSAL)
    a = ans.answer("What were Acme's total net sales?", sc, Store(), S, llm=llm)
    assert a.refused and a.stage == "model"
