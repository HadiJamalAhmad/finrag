"""form.py: a pasted excerpt is not an answer; a sentence quoting a figure is."""

from finrag import form

# Excerpt [1] as finrag retrieved it for "What were Apple's total net sales in 2026?"
EXCERPT = (
    "Greater China net sales increased during 2026 compared to 2025 primarily due to higher "
    "net sales of iPhone and Mac. The strength in the renminbi relative to the U.S. dollar "
    "had a favorable year-over-year impact on Greater China net sales during 2026. Japan "
    "Japan net sales increased during 2026 compared to 2025 due to higher net sales of "
    "iPhone. The weakness in the yen relative to the U.S. dollar had an unfavorable "
    "year-over-year impact on Japan net sales during 2026. Total net sales | 478,834 | 15 | "
    "416,161 | 6 | 391,035")

# What llama-3b answered on the live site, 2026-12-08: the excerpt, header included.
LLAMA_ANSWER = (
    "[1] (AAPL 10-K 2026-09-26, Management's Discussion and Analysis (MD&A))\n" + EXCERPT)
# What mistral-24b, gpt-luna and claude-haiku answered to the same question.
GOOD_ANSWERS = [
    "Apple's total net sales in 2026 were $478,834 million [1][3].",
    "Apple's total net sales in 2026 were 478,834 million dollars. [1]",
    "Apple's total net sales in 2026 were 478,834 (dollars in millions) [1][3].",
]


def test_the_pasted_excerpt_is_a_copy():
    c = form.check(LLAMA_ANSWER, [EXCERPT])
    assert c.copied and c.echoed_header and c.copy_ratio > form.MAX_COPY_RATIO


def test_the_same_paste_without_its_header_is_still_a_copy():
    c = form.check(EXCERPT, [EXCERPT])
    assert c.copied and not c.echoed_header


def test_one_sentence_quoting_the_figure_is_an_answer():
    for answer in GOOD_ANSWERS:
        assert not form.check(answer, [EXCERPT]).copied, answer


def test_a_long_answer_in_its_own_words_is_not_a_copy():
    answer = ("Apple reports total net sales of 478,834 million dollars for fiscal 2026, up "
              "15 percent from the previous year [1]. Growth came mostly from iPhone and Mac "
              "in Greater China, helped by a stronger renminbi, while in Japan a weaker yen "
              "reduced the gain from iPhone [1].")
    c = form.check(answer, [EXCERPT])
    assert not c.copied and c.copy_ratio < form.MAX_COPY_RATIO


def test_a_short_quote_of_the_filing_is_allowed():
    # Under MIN_WORDS words, quoting the filing's own sentence is a fine answer.
    quote = "Greater China net sales increased during 2026 compared to 2025 [1]."
    assert not form.check(quote, [EXCERPT]).copied


def test_contains_figure_accepts_any_spelling_of_the_expected_figure():
    accepted = ["478,834", "478.8 billion"]
    assert form.contains_figure("Net sales were $478,834 million [1].", accepted)
    assert form.contains_figure("about $478.8 billion", accepted)
    assert form.contains_figure("478834", accepted)
    assert not form.contains_figure("Net sales were 416,161 [1].", accepted)
