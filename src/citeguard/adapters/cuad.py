"""CUAD v1 (Hendrycks et al., 2021). Gold evidence = annotated clause spans (character offsets).

test: the frozen 200-question stratified set (100 answerable / 100 unanswerable).
dev:  150 questions (75/75, seed 42) from contracts that appear nowhere in the test set.
"""
from __future__ import annotations

import ast
import json
import random

from ..config import DATA_DIR

DIR = DATA_DIR / "cuad"
_CONTRACTS = None


def _lit(v):
    return ast.literal_eval(v) if isinstance(v, str) and v[:1] in "[{" else v


def _contracts() -> dict:
    global _CONTRACTS
    if _CONTRACTS is None:
        data = json.loads((DIR / "raw" / "CUAD_v1.json").read_text())["data"]
        _CONTRACTS = {e["title"]: e["paragraphs"][0] for e in data}
    return _CONTRACTS


def _doc(title: str) -> dict:
    return {"doc_id": title, "units": [{"text": _contracts()[title]["context"], "page": None, "unit_id": None, "offset": 0}]}


def load(split: str):
    test = [json.loads(l) for l in (DIR / "test_200.jsonl").read_text().splitlines() if l.strip()]
    if split == "test":
        questions = []
        for q in test:
            spans = _lit(q["gold_spans"])
            questions.append({"qid": q["question_id"], "doc_id": q["title"], "question": q["question"],
                              "answerable": str(q["answerable"]) == "True",
                              "gold": {"spans": [[s["answer_start"], s["answer_end"]] for s in spans],
                                       "texts": [s["text"] for s in spans]},
                              "gold_answers": [s["text"] for s in spans]})
    elif split == "dev":
        test_titles = {q["title"] for q in test}
        pool = []
        for title, para in _contracts().items():
            if title in test_titles:
                continue
            for qa in para["qas"]:
                spans = [[a["answer_start"], a["answer_start"] + len(a["text"])] for a in qa["answers"]]
                pool.append({"qid": qa["id"], "doc_id": title, "question": qa["question"], "answerable": not qa["is_impossible"],
                             "gold": {"spans": spans, "texts": [a["text"] for a in qa["answers"]]},
                             "gold_answers": [a["text"] for a in qa["answers"]]})
        rng = random.Random(42)
        rng.shuffle(pool)
        questions = [q for q in pool if q["answerable"]][:75] + [q for q in pool if not q["answerable"]][:75]
        random.Random(7).shuffle(questions)  # interleaved, so any partial run has both kinds
    else:
        raise ValueError(split)
    return {d: _doc(d) for d in {q["doc_id"] for q in questions}}, questions