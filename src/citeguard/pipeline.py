"""Algorithm 1: retrieve -> generate -> validate -> (regenerate once) -> accept or refuse,
with one evidence-expansion retry when the model refuses on the first context.

Every record also carries a scoring check made with the DEFAULT validator settings, plus the
system's NLI signal per sentence (used by calibrated abstention). Neither changes the answer.
The independent grounding check runs after the fact, with a different NLI model (evaluate.py).

Record fields about context:
  n_context_first  chunks the first attempt saw (retrieval.context_chunks)
  n_context        chunks the FINAL answer was generated from and cites (= first, or all top_k after expansion)
  expanded         True if the evidence-expansion retry ran
"""
from __future__ import annotations

from .llm import REFUSAL, answer_prompt, regeneration_prompt
from .validate import entailment, is_refusal, repair_citations, validate


def _postprocess(text: str, chunks: list[dict], gcfg: dict) -> str:
    text = " ".join((text or "").split())
    if is_refusal(text):
        return REFUSAL
    return repair_citations(text, chunks) if gcfg["citation_repair"] else text


def _attempt(question: str, context: list[dict], llm, cfg: dict, num_ctx: int | None = None) -> dict:
    """One pass of generate -> validate -> (regenerate once) -> accept or refuse, on a fixed context."""
    gcfg, vcfg = cfg["generation"], cfg["validation"]
    raw = llm(answer_prompt(question, context), num_ctx=num_ctx) if context else REFUSAL
    answer = _postprocess(raw, context, gcfg)
    out = {"raw": raw, "regen_attempted": False, "regen_accepted": False, "reason": "answered"}
    if vcfg["enabled"] and not is_refusal(answer):
        v = validate(answer, context, vcfg, bool(cfg.get("_fake")))
        if not v["valid"]:
            if vcfg["regenerate"]:
                out["regen_attempted"] = True
                new = _postprocess(llm(regeneration_prompt(question, context, answer, v["problems"]), num_ctx=num_ctx),
                                   context, gcfg)
                nv = validate(new, context, vcfg, bool(cfg.get("_fake")))
                if is_refusal(new) or nv["valid"]:
                    answer, out["regen_accepted"] = new, True
                    out["reason"] = "refused_after_regeneration" if is_refusal(new) else "answered_after_regeneration"
                else:
                    answer, out["reason"] = REFUSAL, "refused_validation_failed"
            else:
                answer, out["reason"] = REFUSAL, "refused_validation_failed"
    if is_refusal(answer):
        answer = REFUSAL
        if out["reason"] == "answered":
            out["reason"] = "refused_by_model" if context else "refused_no_evidence"
    out["answer"] = answer
    return out


def answer_question(q: dict, index, llm, cfg: dict, score_cfg: dict, fake: bool) -> dict:
    gcfg, vcfg = cfg["generation"], cfg["validation"]
    cfg = {**cfg, "_fake": fake}
    retrieved = index.search(q["question"], q["doc_id"])
    first_ctx = retrieved[: cfg["retrieval"]["context_chunks"]]
    att = _attempt(q["question"], first_ctx, llm, cfg)
    context, expanded = first_ctx, False
    # Evidence-expansion retry: the model refused on the first context, but more retrieved evidence exists.
    if (vcfg["enabled"] and vcfg.get("expand_on_refusal", False) and att["reason"] == "refused_by_model"
            and len(retrieved) > len(first_ctx)):
        expanded, context = True, retrieved
        att2 = _attempt(q["question"], retrieved, llm, cfg, num_ctx=gcfg.get("num_ctx_expanded"))
        att2["reason"] = {"answered": "answered_after_expansion",
                          "answered_after_regeneration": "answered_after_expansion_regeneration",
                          "refused_by_model": "refused_after_expansion"}.get(att2["reason"], att2["reason"] + "_expanded")
        att2["first_raw"] = att["raw"]
        att = att2
    answer = att["answer"]
    raw_check = validate(" ".join(att["raw"].split()), context, score_cfg["validation"], fake) if not is_refusal(att["raw"]) else None
    refused = answer == REFUSAL
    score = validate(answer, context, score_cfg["validation"], fake) if not refused else None
    if score:  # the system's own NLI signal per sentence: used by calibrated abstention (never by the scoring)
        sents = score["sentences"]
        ev = [" ".join(context[i - 1]["text"] for i in s["cites"]) for s in sents]
        for s, e in zip(sents, entailment(ev, [s["text"] for s in sents], vcfg["nli_model"], fake)):
            s["entailment"] = round(float(e), 4)
    keep = ("chunk_id", "pages", "unit_ids", "start", "end", "score", "semantic", "lexical")
    rec = {
        "qid": q["qid"], "doc_id": q["doc_id"], "question": q["question"], "answerable": q["answerable"],
        "retrieved": [{k: c[k] for k in keep} | {"text": c["text"]} for c in retrieved],
        "n_context_first": len(first_ctx), "n_context": len(context), "expanded": expanded,
        "raw_answer": att["raw"], "answer": answer, "refused": refused, "decision": att["reason"],
        "regeneration_attempted": att["regen_attempted"], "regeneration_accepted": att["regen_accepted"],
        "raw_citation_valid": bool(raw_check and raw_check["citation_valid"]),
        "check": score,
    }
    if expanded:
        rec["first_raw_answer"] = att["first_raw"]
    return rec


def without_expansion(r: dict) -> dict:
    """The same record as if the expansion retry had not run: the first attempt's refusal stands.
    Exact, because the retry only runs after the first attempt ended in the model's own refusal."""
    if not r.get("expanded"):
        return r
    return {**r, "n_context": r["n_context_first"], "expanded": False, "raw_answer": r.get("first_raw_answer", REFUSAL),
            "answer": REFUSAL, "refused": True, "decision": "refused_by_model", "regeneration_attempted": False,
            "regeneration_accepted": False, "raw_citation_valid": False, "check": None}