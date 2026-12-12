"""PrivacyQA (Ravichander et al., EMNLP 2019). Gold evidence = expert-labelled relevant policy segments.

test: the frozen 200-question subset of the official test split (8 policies).
dev:  150 questions sampled (seed 42) from the official train split (27 policies, none shared with test).
"""
from __future__ import annotations

import ast
import json
import random
import re

import pandas as pd

from ..config import DATA_DIR

DIR = DATA_DIR / "privacyqa"


def _lit(v):
    return ast.literal_eval(v) if isinstance(v, str) and v[:1] in "[{" else v


def _read(split: str) -> pd.DataFrame:
    df = pd.read_csv(DIR / "raw" / f"policy_{split}_data.csv", sep="\t", engine="python")
    label = "Any_Relevant" if "Any_Relevant" in df.columns else "Label"
    df["relevant"] = df[label].astype(str).str.strip().str.lower().eq("relevant")
    for c in ["DocID", "QueryID", "SentID", "Query", "Segment"]:
        df[c] = df[c].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    return df


def _documents(df: pd.DataFrame) -> dict:
    docs = {}
    for doc_id, g in df.groupby("DocID", sort=False):
        g = g.assign(order=g["SentID"].map(lambda s: int(re.findall(r"_(\d+)$", s)[0]) if re.search(r"_(\d+)$", s) else 0))
        seen, units = set(), []
        for _, r in g.sort_values("order").iterrows():
            key = r["Segment"].lower()
            if r["Segment"] and key not in seen:
                seen.add(key)
                units.append({"text": r["Segment"], "page": None, "unit_id": f"{doc_id}__seg_{r['order']}", "offset": None})
        docs[doc_id] = {"doc_id": doc_id, "units": units}
    return docs


def load(split: str):
    if split == "test":
        df = _read("test")
        qs = [json.loads(l) for l in (DIR / "test_200.jsonl").read_text().splitlines() if l.strip()]
        questions = []
        for q in qs:
            gold = [g["text"] for g in _lit(q["gold_segments"])]
            questions.append({"qid": q["question_id"], "doc_id": q["doc_id"], "question": q["question"],
                              "answerable": str(q["answerable"]) == "True",
                              "gold": {"texts": gold}, "gold_answers": gold})
    elif split == "dev":
        df = _read("train")
        groups = list(df.groupby("QueryID", sort=False))
        rows = [{"qid": qid, "doc_id": g["DocID"].iloc[0], "question": g["Query"].iloc[0],
                 "texts": g.loc[g["relevant"], "Segment"].tolist()} for qid, g in groups]
        random.Random(42).shuffle(rows)
        un = [r for r in rows if not r["texts"]][:40]
        an = [r for r in rows if r["texts"]][: 150 - len(un)]
        mixed = an + un
        random.Random(7).shuffle(mixed)  # answerable and unanswerable interleaved, so any partial run has both
        questions = [{"qid": r["qid"], "doc_id": r["doc_id"], "question": r["question"], "answerable": bool(r["texts"]),
                      "gold": {"texts": r["texts"]}, "gold_answers": r["texts"]} for r in mixed]
        df = df[df["DocID"].isin({q["doc_id"] for q in questions})]
    else:
        raise ValueError(split)
    docs = _documents(df)
    return {d: docs[d] for d in {q["doc_id"] for q in questions}}, questions