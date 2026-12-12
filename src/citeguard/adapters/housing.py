"""Housing-law PDFs (controlled set). Gold evidence = PDF viewer page numbers. No dev split exists."""
from __future__ import annotations

import json
import re

from ..config import CACHE_DIR, DATA_DIR

DIR = DATA_DIR / "housing"


def _clean(raw: str) -> str:
    lines = []
    for line in raw.replace(" ", " ").replace("\r", "\n").splitlines():
        line = re.sub(r"[ \t]+", " ", line).strip()
        line = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", line)          # "handbookThis" -> "handbook This"
        line = re.sub(r"(?<=[.,;:!?])(?=[A-Za-z])", " ", line)
        lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def parse_pdf(path) -> list[dict]:
    """One unit per page; page number = the viewer's page label when it is numeric, else the physical index."""
    import fitz
    from pypdf import PdfReader

    try:
        labels = PdfReader(str(path)).page_labels
    except Exception:
        labels = None
    units = []
    with fitz.open(str(path)) as doc:
        for i, page in enumerate(doc):
            lab = labels[i] if labels and i < len(labels) else None
            num = int(lab) if lab is not None and str(lab).strip().isdigit() else i + 1
            units.append({"text": _clean(page.get_text("text") or ""), "page": num, "unit_id": None, "offset": None})
    return units


def _documents() -> dict:
    cache = CACHE_DIR / "parsed" / "housing.json"
    pdfs = sorted((DIR / "pdfs").glob("TestPDF_*.pdf"), key=lambda p: int(re.findall(r"\d+", p.stem)[0]))
    stamp = {p.name: p.stat().st_size for p in pdfs}
    if cache.exists():
        saved = json.loads(cache.read_text())
        if saved.get("stamp") == stamp:
            return saved["docs"]
    docs = {p.name: {"doc_id": p.name, "units": parse_pdf(p)} for p in pdfs}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"stamp": stamp, "docs": docs}))
    return docs


def load(split: str):
    if split != "test":
        raise ValueError("The housing set has no dev split; tuning uses PrivacyQA and CUAD dev data only.")
    docs = _documents()
    questions, current, n = [], None, 0
    for line in (DIR / "questions_test.txt").read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*Test\s*-\s*(\d+)", line)
        if m:
            current, n = f"TestPDF_{m.group(1)}.pdf", 0
            continue
        if current and "|" in line:
            parts = [p.strip() for p in line.split("|")] + ["", ""]
            n += 1
            questions.append({
                "qid": f"{current.replace('.pdf', '')}_q{n:02d}", "doc_id": current, "question": parts[0],
                "answerable": parts[1].lower() != "true",
                "gold": {"pages": [int(x) for x in re.findall(r"\d+", parts[2])]}, "gold_answers": [],
            })
    return docs, questions
