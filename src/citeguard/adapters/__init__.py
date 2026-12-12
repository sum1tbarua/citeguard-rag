"""Dataset adapters: the ONLY dataset-specific code.

Each adapter returns (documents, questions) in one common format:

document = {"doc_id": str, "units": [{"text": str, "page": int|None, "unit_id": str|None, "offset": int|None}]}
    units are pages (housing PDFs), policy segments (PrivacyQA) or the whole contract (CUAD, with char offset 0)
question = {"qid", "doc_id", "question", "answerable": bool,
            "gold": {"pages": [...]} | {"texts": [...]} | {"spans": [[start, end], ...], "texts": [...]},
            "gold_answers": [str]}   # gold answer text, where the dataset has it (else [])
"""
from . import cuad, housing, privacyqa

ADAPTERS = {"housing": housing, "privacyqa": privacyqa, "cuad": cuad}


def load(dataset: str, split: str):
    return ADAPTERS[dataset].load(split)
