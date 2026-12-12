"""Independent grounding check, run after the fact on saved answers.

It uses a different, larger NLI model than the system's own (evaluation.independent_model), so the
system is not graded by its own checker. For each answer sentence it takes the best entailment of
the sentence by short windows of each source the sentence cites (each source is windowed on its own,
so no cited text is skipped however many sources a sentence cites). Results are cached beside each
run (independent.json), keyed by the configured model and method, so they are computed once and a
stopped report resumes where it left off.

Memory: the checker scores in small batches and releases the GPU cache after every answer, so long
reports fit in a laptop GPU. Set CITEGUARD_NLI_DEVICE=cpu to run it on the CPU instead (slower).
Changing either never changes an answer: this module only scores saved answers.
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import numpy as np

from .text import content_tokens
from .validate import _windows

METHOD = "per-source-windows-v3"   # v3: batch 8, cache released per answer (all runs rescored alike)
BATCH = 8
_MODEL = {}


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _checker(model: str):
    if model not in _MODEL:
        from sentence_transformers import CrossEncoder
        device = os.environ.get("CITEGUARD_NLI_DEVICE") or None
        _MODEL[model] = CrossEncoder(model, max_length=512, device=device)
    return _MODEL[model]


def _entail(premises: list[str], hypotheses: list[str], model: str, fake: bool) -> list[float]:
    """Best entailment probability of each hypothesis over short windows of its premise."""
    if not premises:
        return []
    if fake:
        return [len(content_tokens(h) & content_tokens(p)) / max(len(content_tokens(h)), 1)
                for p, h in zip(premises, hypotheses)]
    ce = _checker(model)
    labels = [str(v).lower() for v in ce.model.config.id2label.values()]
    pairs, owner = [], []
    for i, (p, h) in enumerate(zip(premises, hypotheses)):
        for w in _windows(p or " "):
            pairs.append((w, h))
            owner.append(i)
    logits = np.asarray(ce.predict(pairs, show_progress_bar=False, batch_size=BATCH))
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    ent = (probs / probs.sum(axis=1, keepdims=True))[:, labels.index("entailment")]
    best = [0.0] * len(premises)
    for i, e in zip(owner, ent):
        best[i] = max(best[i], float(e))
    return best


def independent_scores(run_path: Path, preds: list[dict], model: str, fake: bool) -> dict:
    cache_path = run_path / "independent.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    if cache.get("model") != model or cache.get("method") != METHOD:
        cache = {"model": model, "method": METHOD, "scores": {}}
    todo = [r for r in preds if not r["refused"] and r["check"] and r["qid"] not in cache["scores"]]
    if todo:
        print(f"  independent NLI check: {len(todo)} answers ({model}) in {run_path.parent.name}/{run_path.name}", flush=True)
    for n, r in enumerate(todo, 1):
        ctx = r["retrieved"][: r["n_context"]]
        sents = r["check"]["sentences"]
        prem, hyp, owner = [], [], []
        for j, s in enumerate(sents):
            for i in s["cites"]:
                prem.append(ctx[i - 1]["text"]); hyp.append(s["text"]); owner.append(j)
        best = [0.0] * len(sents)
        for j, e in zip(owner, _entail(prem, hyp, model, fake)):
            best[j] = max(best[j], float(e))
        cache["scores"][r["qid"]] = [round(e, 4) for e in best]
        if not fake:
            _free_gpu()
        if n % 10 == 0 or n == len(todo):
            cache_path.write_text(json.dumps(cache))
    if not fake:
        _MODEL.clear()
        _free_gpu()
    return cache["scores"]