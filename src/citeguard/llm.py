"""Prompts (one set for every dataset) and the language-model client."""
from __future__ import annotations

import re
import time

import requests

REFUSAL = "The document does not contain sufficient information to answer this question."

SYSTEM = (
    "You answer questions about a document STRICTLY from the numbered sources provided.\n"
    "Rules:\n"
    "1. Every sentence of the answer must end with a citation such as [Source 1] or [Source 1, Source 2].\n"
    "2. Use only information explicitly stated in the sources; prefer quoting or close paraphrase.\n"
    "3. Do not use outside knowledge and do not infer beyond the text.\n"
    "4. Keep the answer concise; no headings or bullet points.\n"
    "5. Questions may be informal or worded differently from the document. If any source contains\n"
    "   information that answers the question, even partly, answer with what the sources say.\n"
    f"6. Only if no source contains relevant information, reply exactly: {REFUSAL}\n"
    "   Never combine that sentence with an answer, do not add citations to it and do not explain it."
)


def format_sources(chunks: list[dict]) -> str:
    return "\n\n".join(f"[Source {i}]\n{c['text']}" for i, c in enumerate(chunks, 1))


def answer_prompt(question: str, chunks: list[dict]) -> str:
    return f"SOURCES:\n{format_sources(chunks)}\n\nQUESTION:\n{question}\n\nANSWER:"


def regeneration_prompt(question: str, chunks: list[dict], previous: str, problems: list[str]) -> str:
    fb = "\n".join(f"- {p}" for p in problems) or "- The answer was not fully supported by the cited sources."
    return (f"SOURCES:\n{format_sources(chunks)}\n\nQUESTION:\n{question}\n\n"
            f"PREVIOUS ANSWER (failed validation):\n{previous}\n\nVALIDATION FEEDBACK:\n{fb}\n\n"
            "Rewrite the answer so that every sentence is directly supported by the source it cites. "
            "Remove any claim the sources do not state. If the sources do not answer the question, "
            f"reply exactly: {REFUSAL}\n\nCORRECTED ANSWER:")


class LLM:
    def __init__(self, gcfg: dict):
        self.cfg = gcfg

    def __call__(self, prompt: str, num_ctx: int | None = None) -> str:
        if self.cfg["backend"] == "fake":
            return _fake(prompt)
        body = {"model": self.cfg["model"], "stream": False,
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                "options": {"temperature": self.cfg["temperature"], "seed": self.cfg["seed"], "num_ctx": num_ctx or self.cfg["num_ctx"],
                            "num_predict": self.cfg["num_predict"], "num_thread": self.cfg["num_thread"]}}
        for attempt in range(3):
            try:
                r = requests.post(f"{self.cfg['ollama_url']}/api/chat", json=body, timeout=600)
                r.raise_for_status()
                return r.json()["message"]["content"].strip()
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(5 * (attempt + 1))


def _fake(prompt: str) -> str:
    """Deterministic stand-in: quotes the first sentence of the best-overlapping source, or refuses."""
    q = prompt.split("QUESTION:\n", 1)[1].split("\n", 1)[0].lower()
    qw = set(re.findall(r"[a-z]{4,}", q))
    best, best_i, best_s = 0, 0, ""
    for i, block in enumerate(re.findall(r"\[Source \d+\]\n(.*?)(?=\n\n\[Source|\n\nQUESTION:)", prompt, re.S), 1):
        first = re.split(r"(?<=[.!?])\s+", block.strip())[0]
        ov = len(qw & set(re.findall(r"[a-z]{4,}", block.lower())))
        if ov > best:
            best, best_i, best_s = ov, i, first
    return f"{best_s.rstrip('.')}. [Source {best_i}]" if best >= 2 else REFUSAL