"""One set of metric definitions for every dataset. Denominators are stated in each name's comment.

Gold evidence is matched per dataset type only:
  pages (housing):     a context chunk covers a gold page
  texts (PrivacyQA):   a gold segment's text is contained in a context chunk
  spans (CUAD):        a context chunk's character range overlaps a gold span
"""
from __future__ import annotations

import math

from .text import normalize, token_f1


def hit(chunks: list[dict], gold: dict) -> bool:
    if "pages" in gold and gold["pages"]:
        return any(p in c["pages"] for c in chunks for p in gold["pages"])
    if "spans" in gold and gold["spans"]:
        return any(c["start"] is not None and max(c["start"], s) < min(c["end"], e) for c in chunks for s, e in gold["spans"])
    if gold.get("texts"):
        gold_n = [normalize(t) for t in gold["texts"] if normalize(t)]
        return any(g in normalize(c["text"]) for c in chunks for g in gold_n)
    return False


def score_record(r: dict, q: dict, cfg: dict, independent: list[float] | None = None) -> dict:
    """`independent`: per-sentence entailment from the independent NLI model (evaluate.py), if computed."""
    first = r["retrieved"][: r.get("n_context_first", r["n_context"])]   # what the first attempt saw (retrieval metric)
    ctx = r["retrieved"][: r["n_context"]]                               # what the final answer was generated from
    chk = r["check"] or {}
    answered = not r["refused"]
    supported = answered and chk.get("valid", False)
    ind = independent or []
    thr = cfg["validation"]["min_entailment"]
    f1 = max((token_f1(r["answer"], g) for g in q["gold_answers"]), default=0.0) if answered else 0.0
    hit_ctx = hit(first, q["gold"]) if q["answerable"] else None
    hit_ans = hit(ctx, q["gold"]) if q["answerable"] else None
    return {
        "qid": r["qid"], "answerable": q["answerable"], "answered": answered,
        "hit_context": hit_ctx, "hit_topk": hit(r["retrieved"], q["gold"]) if q["answerable"] else None,
        "citation_valid": answered and chk.get("citation_valid", False), "raw_citation_valid": answered and r["raw_citation_valid"],
        "supported": supported, "independent_all": answered and bool(ind) and min(ind) >= thr,
        "independent_any": answered and bool(ind) and max(ind) >= thr,
        "grounded_correct": q["answerable"] and answered and bool(hit_ans) and supported,
        "expanded": bool(r.get("expanded")),
        "answer_f1": round(f1, 4), "has_gold_text": bool(q["gold_answers"]),
        "regeneration_attempted": r["regeneration_attempted"], "regeneration_accepted": r["regeneration_accepted"],
    }


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def summarize(scored: list[dict], answer_f1_threshold: float = 0.30) -> dict:
    A = [s for s in scored if s["answerable"]]
    U = [s for s in scored if not s["answerable"]]
    ans = [s for s in scored if s["answered"]]
    ans_a = [s for s in A if s["answered"]]
    m = {}

    def add(name, k, n):
        lo, hi = wilson(k, n)
        m[name] = {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": [round(lo, 4), round(hi, 4)] if n else None}

    add("retrieval_hit_context", sum(bool(s["hit_context"]) for s in A), len(A))     # / answerable
    add("retrieval_hit_topk", sum(bool(s["hit_topk"]) for s in A), len(A))           # / answerable
    add("grounded_accuracy", sum(s["grounded_correct"] for s in A), len(A))          # / answerable
    add("false_refusal", sum(not s["answered"] for s in A), len(A))                  # / answerable
    add("true_refusal", sum(not s["answered"] for s in U), len(U))                   # / unanswerable
    add("false_answer", sum(s["answered"] for s in U), len(U))                       # / unanswerable
    add("overall_accuracy", sum(s["grounded_correct"] for s in A) + sum(not s["answered"] for s in U), len(scored))
    add("citation_validity", sum(s["citation_valid"] for s in ans), len(ans))        # / answered
    add("raw_citation_validity", sum(s["raw_citation_valid"] for s in ans), len(ans))  # / answered, before repair
    add("evidence_support", sum(s["supported"] for s in ans), len(ans))              # / answered (system's checker)
    add("independent_support_all", sum(s["independent_all"] for s in ans), len(ans))  # / answered: every sentence entailed (independent NLI)
    add("independent_support_any", sum(s["independent_any"] for s in ans), len(ans))  # / answered: at least one sentence entailed
    add("unsupported_answer", sum(not s["supported"] for s in ans), len(ans))        # / answered
    add("regeneration_attempted", sum(s["regeneration_attempted"] for s in scored), len(scored))
    add("regeneration_accepted", sum(s["regeneration_accepted"] for s in scored), len(scored))
    add("expansion_used", sum(s.get("expanded", False) for s in scored), len(scored))                # / all questions
    g = [s for s in ans_a if s["has_gold_text"]]
    if g:
        add("answer_f1_at_threshold", sum(s["answer_f1"] >= answer_f1_threshold for s in g), len(g))  # / answered answerable
        m["mean_answer_f1"] = round(sum(s["answer_f1"] for s in g) / len(g), 4)
    m["counts"] = {"questions": len(scored), "answerable": len(A), "unanswerable": len(U), "answered": len(ans)}
    return m