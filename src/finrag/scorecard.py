"""The page's scorecard, built from the committed eval reports and nothing else.

    uv run python -m finrag.scorecard          # writes web/metrics.json
    uv run python -m finrag.scorecard --check  # exit 1 if web/metrics.json is stale

Why a generated file: a number typed into the HTML drifts from the report it came from,
and nobody notices. Here every figure on the page is a count (k of n) read from a report
in eval/reports/, with that report's path beside it; tests/test_scorecard.py fails CI when
the committed web/metrics.json no longer matches what the reports say.

Why counts and intervals rather than rates: the suites are small (12 answerable seed
questions, 8 traps, 8 figures). "1.00" on 8 cases reads as a guarantee; "8/8, 95 %
interval 68-100 %" says what 8 cases can and cannot show. The interval is Wilson's,
which stays inside [0, 1] and is sensible at k = 0 and k = n, where the textbook
normal approximation collapses to a zero-width interval.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from finrag.models import DEFAULT_MODEL, SELF_HOSTED

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "eval" / "reports"
OUT = ROOT / "web" / "metrics.json"
REPO = "https://github.com/HadiJamalAhmad/finrag/blob/main/"

# The series the page shows: prompt v3 with the copy retry, the version deployed on
# 2026-12-08. Changing this is a decision, made here and visible in review.
SERIES = "p3"
# Default first, then open models, then hosted: the order a reader compares them in.
MODELS = [DEFAULT_MODEL, "qwen3-8b", "llama-3b", "qwen3-4b", "gpt-luna", "claude-haiku"]

LIMITS = [
    "Small suites: 12 answerable questions, 8 that must be refused, 8 headline figures. "
    "The intervals show how little 8 cases can prove.",
    "Recall@5 and MRR count a hit when a retrieved passage comes from the right filing "
    "section (eval gold is ticker, form and section, so the suite survives re-chunking). "
    "That is why recall is 8/8 on the figures suite while every model misses NVIDIA's "
    "Data Center revenue: the right section is found, not the revenue-by-market table.",
    "The questions were written while building the system: these are development "
    "numbers. A held-out suite, written before any run, is the next measurement.",
    "Latency is measured with a GPU that sleeps when idle, so p95 includes model loads.",
]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval for k successes out of n."""
    if n == 0:
        raise ValueError("no cases")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)


def count(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "ci95": [lo, hi]}


def _report(suite: str, model: str) -> tuple[dict, str]:
    rel = f"eval/reports/bakeoff-{suite}-{SERIES}-{model}.json"
    return json.loads((ROOT / rel).read_text(encoding="utf-8")), rel


def _hits(rate: float, n: int, name: str) -> int:
    """A report stores recall as a rounded rate; recover the count and prove it."""
    k = round(rate * n)
    if round(k / n, 3) != rate:
        raise ValueError(f"{name}={rate} is not a count out of {n}")
    return k


def _model(name: str) -> dict:
    seed, seed_path = _report("seed", name)
    figs, figs_path = _report("figures", name)
    traps = [c for c in seed["cases"] if not c["answerable"]]
    answerable = [c for c in seed["cases"] if c["answerable"]]
    answered = [c for r in (seed, figs) for c in r["cases"] if "copied" in c]
    figures = [c for c in figs["cases"] if "figure_ok" in c]
    m = seed["model"]
    return {
        "name": name,
        "label": m["label"],
        "where": f"{m['gpu']} GPU (Modal)" if m.get("gpu") else "vendor API",
        "open": m["provider"] in SELF_HOSTED,
        "default": name == DEFAULT_MODEL,
        "wrong_answers_on_traps": count(sum(not c["refused"] for c in traps), len(traps)),
        "over_refusals": count(sum(c["refused"] for c in answerable), len(answerable)),
        "figures_right": count(sum(c["figure_ok"] for c in figures), len(figures)),
        "copies": count(sum(bool(c["copied"]) for c in answered), len(answered)),
        "latency_s": {"p50": seed["latency_s"]["p50"], "p95": seed["latency_s"]["p95"]},
        "cost_usd_per_answer": seed["usage"]["est_cost_usd_per_llm_answer"],
        "measured_at": seed["generated_at"],
        "reports": [seed_path, figs_path],
    }


def build() -> dict:
    seed, seed_path = _report("seed", DEFAULT_MODEL)
    figs, figs_path = _report("figures", DEFAULT_MODEL)
    n_seed, n_figs = seed["n_answerable"], figs["n_answerable"]
    retrieval = {
        "seed": {"recall_at_5": count(_hits(seed["recall@5"], n_seed, "recall@5"), n_seed),
                 "mrr": seed["mrr"], "report": seed_path},
        "figures": {"recall_at_5": count(_hits(figs["recall@5"], n_figs, "recall@5"), n_figs),
                    "mrr": figs["mrr"], "report": figs_path},
    }
    # Retrieval runs before any model: identical in every report, or something is wrong.
    for name in MODELS:
        for suite, ref in (("seed", seed), ("figures", figs)):
            other, _ = _report(suite, name)
            if (other["recall@5"], other["mrr"]) != (ref["recall@5"], ref["mrr"]):
                raise ValueError(f"retrieval differs for {name} on {suite}")
    return {
        "series": f"prompt v3 + one retry on a copied answer ({SERIES})",
        "repo": REPO,
        "retrieval": retrieval,
        "models": [_model(name) for name in MODELS],
        "limits": LIMITS,
    }


def render(card: dict) -> str:
    return json.dumps(card, indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if web/metrics.json is stale")
    args = ap.parse_args(argv)
    text = render(build())
    if args.check:
        if OUT.read_text(encoding="utf-8") != text:
            print("web/metrics.json is stale: run `uv run python -m finrag.scorecard`")
            return 1
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
