"""Small text helpers shared by every stage."""
from __future__ import annotations

import re
from collections import Counter

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "that", "this", "is", "are",
    "was", "were", "be", "by", "as", "at", "it", "from", "their", "they", "them", "if", "but", "not", "do",
    "does", "must", "may", "can", "will", "would", "should", "such", "within", "every", "also", "only",
    "into", "than", "then", "so",
}
CITATION_RE = re.compile(r"\[[^\]]*source[^\]]*\]", re.I)


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+", (text or "").lower())


def content_tokens(text: str) -> set[str]:
    return {t for t in words(CITATION_RE.sub(" ", text)) if t not in STOPWORDS and len(t) > 2}


def normalize(text: str) -> str:
    return " ".join(words(text))


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of sentences (also splits on blank lines and list breaks)."""
    spans = []
    for m in re.finditer(r"[^.!?\n]+(?:[.!?]+[\"')\]]*|\n+|$)", text):
        s, e = m.start(), m.end()
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            spans.append((s, e))
    return spans


def split_answer_sentences(text: str) -> list[str]:
    """Split an answer into sentences; a trailing citation ("... rent. [Source 2]") stays with its sentence."""
    text = re.sub(r"\s+", " ", text or "").strip()
    parts = [p.strip() for p in re.split(r"(?<=[.!?\]])\s+(?=[A-Z(\"'\[])", text) if p.strip()]
    out, carry = [], ""
    for p in parts:
        lead = re.match(r"^((?:\[[^\]]*source[^\]]*\][.;,]?\s*)+)(.*)$", p, re.I)
        if lead and out:  # citation(s) at the start of a part belong to the previous sentence
            out[-1] = f"{out[-1]} {lead.group(1).strip()}"
            p = lead.group(2).strip()
        elif lead and not lead.group(2).strip():  # a citation before any sentence: keep it for the next one
            carry = f"{carry} {lead.group(1).strip()}".strip()
            continue
        if p:
            out.append(f"{carry} {p}".strip() if carry else p)
            carry = ""
    if carry and out:
        out[-1] = f"{out[-1]} {carry}"
    return out


def token_f1(pred: str, gold: str) -> float:
    p, g = words(CITATION_RE.sub(" ", pred)), words(gold)
    if not p or not g:
        return 0.0
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)
