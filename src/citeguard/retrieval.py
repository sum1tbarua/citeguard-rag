"""Hybrid semantic + BM25 retrieval, restricted to the question's own document (same for every dataset).

Chunk embeddings are cached on disk per (dataset, split, chunking settings, embedding model),
so re-runs and ablations that share them never embed twice.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from difflib import SequenceMatcher

import numpy as np

from .chunking import chunk_document
from .config import CACHE_DIR
from .text import normalize, words

_MODELS: dict = {}


class FakeEmbedder:
    """Hashed bag of words: lets the whole pipeline run offline for a smoke test."""

    def encode(self, texts, **_):
        out = np.zeros((len(texts), 512), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in words(t):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 512] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        n[n == 0] = 1
        return out / n


def get_embedder(name: str, fake: bool = False):
    key = "fake" if fake else name
    if key not in _MODELS:
        if fake:
            _MODELS[key] = FakeEmbedder()
        else:
            from sentence_transformers import SentenceTransformer
            _MODELS[key] = SentenceTransformer(name)
    return _MODELS[key]


def _prefix(model: str, kind: str) -> str:
    return f"{kind}: " if "e5" in model.lower() else ""


def embed(texts: list[str], model: str, kind: str, fake: bool) -> np.ndarray:
    m = get_embedder(model, fake)
    return np.asarray(m.encode([_prefix(model, kind) + t for t in texts], normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=False, batch_size=32), dtype=np.float32)


class Index:
    def __init__(self, dataset: str, split: str, docs: dict, cfg: dict, fake: bool = False):
        self.cfg, self.fake = cfg, fake
        self.model = cfg["retrieval"]["embedding_model"]
        self.chunks = {d: chunk_document(doc, cfg["chunking"]) for d, doc in docs.items()}
        flat = [c for d in sorted(self.chunks) for c in self.chunks[d]]
        tag = hashlib.sha1(json.dumps([cfg["chunking"], self.model, fake, [c["chunk_id"] for c in flat],
                                       [len(c["text"]) for c in flat]]).encode()).hexdigest()[:12]
        path = CACHE_DIR / "embeddings" / f"{dataset}_{split}_{tag}.npy"
        if path.exists():
            vecs = np.load(path)
        else:
            vecs = embed([c["text"] for c in flat], self.model, "passage", fake)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, vecs)
        self.vec = {}
        i = 0
        for d in sorted(self.chunks):
            n = len(self.chunks[d])
            self.vec[d] = vecs[i:i + n]
            i += n
        self.bm25 = {d: _BM25([words(c["text"]) for c in cs]) for d, cs in self.chunks.items()}

    def search(self, question: str, doc_id: str) -> list[dict]:
        r = self.cfg["retrieval"]
        chunks = self.chunks.get(doc_id, [])
        if not chunks:
            return []
        q = embed([question], self.model, "query", self.fake)[0]
        sem = self.vec[doc_id] @ q
        lex = self.bm25[doc_id].scores(words(question))
        if r["mode"] == "semantic":
            fused = sem
        elif r["mode"] == "lexical":
            fused = lex
        else:
            fused = r["semantic_weight"] * _minmax(sem) + (1 - r["semantic_weight"]) * _minmax(lex)
        order = np.argsort(-fused, kind="stable")[: r["top_k"]]
        hits = [dict(chunks[i], score=float(fused[i]), semantic=float(sem[i]), lexical=float(lex[i])) for i in order]
        return _dedup(hits, r["dedup_similarity"])


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(x)), float(np.max(x))
    return np.zeros_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)


def _dedup(hits: list[dict], threshold: float) -> list[dict]:
    kept, seen = [], []
    for h in hits:
        t = normalize(h["text"])
        if all(SequenceMatcher(None, t, s).ratio() < threshold for s in seen):
            kept.append(h)
            seen.append(t)
    return kept


class _BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=float)
        self.avg = float(self.len.mean()) if len(docs) else 0.0
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tf))
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / max(self.avg, 1e-9))
            out[i] = sum(self.idf.get(t, 0.0) * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in query if t in tf)
        return out
