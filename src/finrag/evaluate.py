"""Run an eval suite: retrieval quality on answerable cases, refusals on all of them.

Suite format (one JSON object per line):
  {"id": "...", "question": "...", "answerable": true,
   "gold": {"ticker": "AAPL", "form": "10-K", "section": "1A"}}
  {"id": "...", "question": "...", "answerable": false, "why": "company not in corpus"}
  {"id": "...", "question": "...", "answerable": true, "gold": {...},
   "must_contain": ["478,834", "478.8 billion"]}   # the figure a correct answer states

Answer form (form.py), on every answer the model gave: copy_rate is the share that were
still a pasted excerpt after the one retry (refused at stage "form", never shown).
figure_accuracy: the share of must_contain cases answered with the expected figure (a
refusal counts as a miss).

Thresholds are written down BEFORE the first run and never relaxed to pass:
a red number is a finding, and it is reported as one.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

from finrag import form, metrics
from finrag.answer import answer
from finrag.models import SELF_HOSTED

GATES = {"recall@5": (">=", 0.80), "mrr": (">=", 0.60), "false_accept_rate": ("<=", 0.10)}
# Written 2026-12-08, before the first run that measures them; gated only when the
# suite produces the number (figure_accuracy needs must_contain cases).
QUALITY_GATES = {"copy_rate": ("<=", 0.10), "figure_accuracy": (">=", 0.80)}


def load_suite(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def run(suite: list[dict], sc, store, settings, llm=None, with_llm: bool = True,
        tracer=None) -> dict:
    rec, rr, refusal_rows, cases, seconds, usages = [], [], [], [], [], []
    for case in suite:
        if case["answerable"]:
            hits = store.search(case["question"], settings.top_k)
            retrieved = [p for _, p in hits]
            rec.append(metrics.recall_at_k(retrieved, case["gold"], 5))
            rr.append(metrics.reciprocal_rank(retrieved, case["gold"]))
        kwargs = {"llm": llm} if llm else {}
        if tracer:  # each case: a trace in the "eval" environment, never mixed with live use
            kwargs["tracer"] = tracer
            kwargs["trace_context"] = {"tags": ["eval"], "environment": "eval",
                                       "metadata": {"case": case["id"],
                                                    "answerable": case["answerable"],
                                                    # ground truth, for evaluators
                                                    "expected": case.get("gold")
                                                    or {"refuse": case.get("why")}}}
        extra = {}
        if with_llm:
            t0 = time.perf_counter()
            a = answer(case["question"], sc, store, settings, **kwargs)
            dt = time.perf_counter() - t0
            refused, stage = a.refused, a.stage
            if tracer and a.trace_id:
                # Correct = answered when answerable, refused when not: the eval's own label.
                tracer.score_trace(a.trace_id, "correct",
                                   1 if refused != case["answerable"] else 0, "BOOLEAN",
                                   comment=f"case {case['id']}: {stage}")
            seconds.append(dt)
            extra = {"seconds": round(dt, 2)}
            if a.copied is not None:  # the model answered: its form was measured
                extra |= {"copy_ratio": a.copy_ratio, "copied": a.copied}
            if not refused:  # what a reviewer reads to judge the case
                extra["answer"] = a.answer[:500]
            if case.get("must_contain"):
                extra["figure_ok"] = (not refused) and form.contains_figure(
                    a.answer, case["must_contain"])
            if a.usage:
                usages.append(a.usage)
                extra |= {k: a.usage[k] for k in
                          ("prompt_tokens", "completion_tokens", "est_cost_usd")}
        else:
            # Retrieval-only mode: refusals decided by scope + evidence gate only.
            from finrag import scope

            d = (scope.ScopeDecision(True, "documents mode", frozenset(), frozenset())
                 if settings.domain == "documents" else scope.check(case["question"], sc))
            if not d.in_scope:
                refused, stage = True, "scope"
            else:
                hits = store.search(case["question"], settings.top_k, d.tickers, d.years)
                refused = not hits or hits[0][0] < settings.min_score
                stage = "evidence" if refused else "answered"
                # The number the evidence gate compares: what calibrating min_score needs.
                extra = {"best_score": round(hits[0][0], 4) if hits else None}
        refusal_rows.append((case["answerable"], refused))
        cases.append({"id": case["id"], "answerable": case["answerable"], "refused": refused,
                      "stage": stage, **extra})

    report = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_cases": len(suite),
        "mode": "full" if with_llm else "retrieval-only",
        "recall@5": round(mean(rec), 3) if rec else None,
        "mrr": round(mean(rr), 3) if rr else None,
        **metrics.refusal_scores(refusal_rows),
    }
    if with_llm:
        report |= _form_scores(cases)
        report |= _cost_and_latency(settings, seconds, usages)
    report["cases"] = cases
    report["gates"] = {name: _gate(report.get(name), op, t) for name, (op, t) in GATES.items()}
    report["gates"] |= {name: _gate(report[name], op, t) for name, (op, t) in
                        QUALITY_GATES.items() if report.get(name) is not None}
    return report


def _form_scores(cases: list[dict]) -> dict:
    answered = [c for c in cases if "copied" in c]
    figures = [c for c in cases if "figure_ok" in c]
    return {
        "copy_rate": round(sum(bool(c["copied"]) for c in answered) / len(answered), 3)
        if answered else None,
        "figure_accuracy": round(sum(c["figure_ok"] for c in figures) / len(figures), 3)
        if figures else None,
        "n_figure_cases": len(figures),
    }


def _cost_and_latency(settings, seconds: list[float], usages: list[dict]) -> dict:
    """Which model answered (digest = provenance), how fast, and at what GPU cost."""
    p = settings.preset
    srt = sorted(seconds)

    def pct(q: float) -> float | None:
        return round(srt[min(len(srt) - 1, int(q * len(srt)))], 2) if srt else None

    total = sum(u["est_cost_usd"] for u in usages)
    return {
        "model": {"preset": p.name, "label": p.label, "model_id": p.model_id,
                  "provider": p.provider, "digest": p.digest, "hf_revision": p.hf_revision,
                  "gpu": settings.gpu if p.provider in SELF_HOSTED else None},
        # End-to-end per question (scope + retrieval + model + checks), refusals included.
        "latency_s": {"mean": round(mean(seconds), 2) if seconds else None,
                      "p50": pct(0.5), "p95": pct(0.95)},
        "usage": {"llm_answers": len(usages),
                  "prompt_tokens": sum(u["prompt_tokens"] for u in usages),
                  "completion_tokens": sum(u["completion_tokens"] for u in usages),
                  "llm_seconds": round(sum(u["llm_seconds"] for u in usages), 1),
                  "est_cost_usd_total": round(total, 4),
                  "est_cost_usd_per_llm_answer": round(total / len(usages), 5) if usages
                  else None},
    }


def _gate(value, op: str, threshold: float) -> dict:
    if value is None:
        return {"value": None, "threshold": f"{op} {threshold}", "pass": False}
    ok = value >= threshold if op == ">=" else value <= threshold
    return {"value": value, "threshold": f"{op} {threshold}", "pass": ok}
