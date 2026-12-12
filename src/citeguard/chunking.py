"""One chunker for every dataset.

Units are split into sentences (keeping page, unit id and character offset), then consecutive
sentences are packed into chunks of at most `chunk_words` words with `overlap_words` of overlap.
A chunk never spans more than `max_page_span` pages. Each chunk keeps what gold evidence is
matched against: its pages (housing), its unit ids (PrivacyQA) and its character range (CUAD).
"""
from __future__ import annotations

from .text import sentence_spans


def _sentences(doc: dict) -> list[dict]:
    out = []
    for u in doc["units"]:
        text = u["text"] or ""
        for s, e in sentence_spans(text):
            out.append({"text": text[s:e], "n": len(text[s:e].split()), "page": u["page"], "unit_id": u["unit_id"],
                        "start": (u["offset"] + s) if u["offset"] is not None else None,
                        "end": (u["offset"] + e) if u["offset"] is not None else None})
    return out


def _pack(sents: list[dict], doc_id: str, idx: int) -> dict:
    pages = sorted({s["page"] for s in sents if s["page"] is not None})
    starts = [s["start"] for s in sents if s["start"] is not None]
    ends = [s["end"] for s in sents if s["end"] is not None]
    return {"chunk_id": f"{doc_id}::{idx}", "doc_id": doc_id, "text": " ".join(s["text"] for s in sents),
            "pages": pages, "unit_ids": sorted({s["unit_id"] for s in sents if s["unit_id"]}),
            "start": min(starts) if starts else None, "end": max(ends) if ends else None}


def chunk_document(doc: dict, cfg: dict) -> list[dict]:
    size, overlap = cfg["chunk_words"], cfg["overlap_words"]
    span, min_words = cfg["max_page_span"], cfg["min_chunk_words"]
    chunks, cur = [], []

    def flush():
        nonlocal cur
        if cur and sum(s["n"] for s in cur) >= min_words:
            chunks.append(_pack(cur, doc["doc_id"], len(chunks)))
        keep, n = [], 0
        for s in reversed(cur):  # sentence-level overlap
            if n + s["n"] > overlap:
                break
            keep.insert(0, s)
            n += s["n"]
        cur = keep

    for s in _sentences(doc):
        pages = [x["page"] for x in cur if x["page"] is not None] + ([s["page"]] if s["page"] is not None else [])
        too_wide = bool(pages) and (max(pages) - min(pages)) >= span
        if cur and (sum(x["n"] for x in cur) + s["n"] > size or too_wide):
            flush()
            if too_wide:
                cur = [x for x in cur if x["page"] == s["page"]]
        cur.append(s)
    if cur and sum(s["n"] for s in cur) >= min_words:
        chunks.append(_pack(cur, doc["doc_id"], len(chunks)))
    return chunks
