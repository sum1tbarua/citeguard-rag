"""Sentence-level citation and grounding validation.

A sentence is supported when it carries a valid citation (or inherits the previous sentence's)
and the cited text supports it:
  lexsem: lexical overlap >= min_overlap OR semantic similarity >= min_semantic
  nli:    entailment probability (cited text => sentence) >= min_entailment
  both:   lexsem AND nli
"""
from __future__ import annotations

import re

import numpy as np

from .llm import REFUSAL
from .retrieval import embed
from .text import CITATION_RE, content_tokens, sentence_spans, split_answer_sentences

REFUSAL_PATTERNS = [
    "does not contain sufficient information", "do not contain sufficient information", "not enough information",
    "insufficient information", "cannot be determined", "cannot answer", "can't answer", "i do not know",
    "i don't know", "not mentioned in the sources", "not stated in the sources", "not provided in the sources",
    "sources do not answer", "no information about",
]
_NLI = {}


def is_refusal(text: str) -> bool:
    t = " ".join((text or "").lower().split())
    return not t or any(p in t for p in REFUSAL_PATTERNS)


def cited_ids(sentence: str, n_sources: int) -> list[int]:
    ids = set()
    for block in CITATION_RE.findall(sentence):
        for num in re.findall(r"\d+", block):
            if 1 <= int(num) <= n_sources:
                ids.add(int(num))
    return sorted(ids)


def has_any_citation(sentence: str) -> bool:
    return bool(CITATION_RE.search(sentence))


def repair_citations(answer: str, chunks: list[dict]) -> str:
    """Attach [Source k] (best lexical overlap) to each uncited sentence. Disclosed as a system component."""
    if is_refusal(answer) or not chunks:
        return answer
    out = []
    for s in split_answer_sentences(answer):
        if cited_ids(s, len(chunks)):
            out.append(s)
            continue
        toks = content_tokens(s)
        best = max(range(len(chunks)), key=lambda i: len(toks & content_tokens(chunks[i]["text"])))
        out.append(f"{CITATION_RE.sub('', s).rstrip(' .')}. [Source {best + 1}]")
    return " ".join(out)


def _windows(text: str, size: int = 3, cap: int = 40) -> list[str]:
    """Overlapping windows of `size` sentences: short premises the NLI model reads whole (it truncates at 512 tokens)."""
    sents = [text[s:e] for s, e in sentence_spans(text)] or [text]
    if len(sents) <= size:
        return [" ".join(sents)]
    return [" ".join(sents[i:i + size]) for i in range(0, len(sents) - size + 1)][:cap]


def entailment(premises: list[str], hypotheses: list[str], model: str, fake: bool) -> list[float]:
    """For each (premise, hypothesis): the best entailment probability over short windows of the premise."""
    if not premises:
        return []
    if fake:
        return [len(content_tokens(h) & content_tokens(p)) / max(len(content_tokens(h)), 1) for p, h in zip(premises, hypotheses)]
    if model not in _NLI:
        from sentence_transformers import CrossEncoder
        _NLI[model] = CrossEncoder(model, max_length=512)
    ce = _NLI[model]
    labels = [str(v).lower() for v in ce.model.config.id2label.values()]
    pairs, owner = [], []
    for i, (p, h) in enumerate(zip(premises, hypotheses)):
        for w in _windows(p or " "):
            pairs.append((w, h))
            owner.append(i)
    logits = np.asarray(ce.predict(pairs, show_progress_bar=False, batch_size=32))
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    ent = (probs / probs.sum(axis=1, keepdims=True))[:, labels.index("entailment")]
    best = [0.0] * len(premises)
    for i, e in zip(owner, ent):
        best[i] = max(best[i], float(e))
    return best


def validate(answer: str, chunks: list[dict], vcfg: dict, fake: bool, method: str | None = None) -> dict:
    method = method or vcfg["method"]
    if is_refusal(answer):
        return {"refusal": True, "sentences": [], "citation_valid": False, "supported_ratio": 0.0, "valid": False, "problems": []}
    sents, prev = [], []
    for s in split_answer_sentences(answer):
        ids = cited_ids(s, len(chunks))
        own = bool(ids)
        if not ids and not has_any_citation(s):
            ids = prev  # a sentence without any citation inherits the previous sentence's sources
        prev = ids or prev
        sents.append({"text": CITATION_RE.sub("", s).strip(), "cites": ids, "own_citation": own,
                      "invalid_citation": has_any_citation(s) and not own})
    evid = [" ".join(chunks[i - 1]["text"] for i in s["cites"]) for s in sents]
    if sents:
        a = embed([s["text"] for s in sents], vcfg["embedding_model"], "query", fake)
        b = embed([e or " " for e in evid], vcfg["embedding_model"], "passage", fake)
        sims = (a * b).sum(axis=1).tolist()
    else:
        sims = []
    need_nli = method in ("nli", "both")
    ent = entailment(evid, [s["text"] for s in sents], vcfg["nli_model"], fake) if need_nli else [None] * len(sents)
    problems = set()
    for s, e, sim, en in zip(sents, evid, sims, ent):
        toks = content_tokens(s["text"])
        s["overlap"] = round(len(toks & content_tokens(e)) / max(len(toks), 1), 4) if e else 0.0
        s["semantic"] = round(float(sim), 4) if e else 0.0
        s["entailment"] = None if en is None else round(float(en), 4)
        lexsem = s["overlap"] >= vcfg["min_overlap"] or s["semantic"] >= vcfg["min_semantic"]
        nli_ok = en is not None and en >= vcfg["min_entailment"]
        grounded = {"lexsem": lexsem, "nli": nli_ok, "both": lexsem and nli_ok}[method]
        s["supported"] = bool(s["cites"]) and grounded
        if not s["cites"]:
            problems.add("Some sentences have no valid [Source N] citation.")
        elif not grounded:
            problems.add("Some sentences are not supported by the source they cite.")
    ratio = sum(s["supported"] for s in sents) / max(len(sents), 1)
    cit_ok = bool(sents) and all(s["cites"] and not s["invalid_citation"] for s in sents)
    return {"refusal": False, "sentences": sents, "citation_valid": cit_ok, "supported_ratio": round(ratio, 4),
            "valid": bool(sents) and cit_ok and ratio >= vcfg["min_supported_ratio"], "problems": sorted(problems)}


__all__ = ["REFUSAL", "is_refusal", "validate", "repair_citations", "entailment", "cited_ids"]