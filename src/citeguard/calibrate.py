"""Calibrated abstention.

A logistic model predicts, from validator and retrieval signals only (never gold labels at test
time), whether a delivered answer is grounded and correct. It is fitted on DEV predictions
(PrivacyQA + CUAD dev), and its threshold is the lowest score at which the dev error rate among
answered questions stays within `target_risk`. At test time an answer scoring below the
threshold becomes a refusal. Applied after the run, so no language-model call is repeated.
"""
from __future__ import annotations

import json

import numpy as np

FEATURES = ["n_sentences", "supported_ratio", "min_overlap", "mean_overlap", "min_semantic", "mean_semantic",
            "top_semantic", "mean_context_semantic", "top_lexical", "regenerated", "answer_words", "expanded",
            "max_entailment", "mean_entailment", "min_entailment", "hedged"]
HEDGES = ["does not contain", "do not contain", "does not provide", "do not provide", "does not specify",
          "do not specify", "not mentioned", "not explicitly", "does not state", "do not state"]


def features(r: dict) -> list[float] | None:
    """Signals the system has at answer time (validator, retrieval, its own NLI model). Never gold labels."""
    if r["refused"] or not r["check"]:
        return None
    s = r["check"]["sentences"]
    ov = [x["overlap"] for x in s] or [0.0]
    se = [x["semantic"] for x in s] or [0.0]
    en = [x.get("entailment") or 0.0 for x in s] or [0.0]
    ctx = r["retrieved"][: r["n_context"]] or [{"semantic": 0.0, "lexical": 0.0}]
    return [len(s), r["check"]["supported_ratio"], min(ov), float(np.mean(ov)), min(se), float(np.mean(se)),
            ctx[0]["semantic"], float(np.mean([c["semantic"] for c in ctx])), ctx[0]["lexical"],
            float(r["regeneration_accepted"]), float(len(r["answer"].split())), float(bool(r.get("expanded"))),
            max(en), float(np.mean(en)), min(en), float(any(h in r["answer"].lower()[:200] for h in HEDGES))]


def fit(records: list[dict], labels: dict, target_risk: float, objective: str = "accuracy") -> dict:
    """records: dev predictions; labels: qid -> True if the delivered answer is grounded-correct.

    objective "accuracy": threshold that maximises dev accuracy of the keep/refuse decision
              (keep good answers, refuse bad ones). "risk": lowest threshold whose dev error rate
              among kept answers is <= target_risk.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X, y = [], []
    for r in records:
        f = features(r)
        if f is not None:
            X.append(f)
            y.append(int(labels[r["qid"]]))
    X, y = np.array(X), np.array(y)
    if len(set(y)) < 2:
        return {"usable": False, "reason": "dev answers are all one class", "n": int(len(y))}
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(max_iter=1000, C=1.0).fit(sc.transform(X), y)
    p = lr.predict_proba(sc.transform(X))[:, 1]
    if objective == "accuracy":
        best = -1
        for t in [0.0] + sorted(set(p.tolist())):
            acc = int(((p >= t) & (y == 1)).sum() + ((p < t) & (y == 0)).sum())
            if acc > best:
                best, threshold = acc, float(t)
    else:
        threshold = float(p.max())
        for t in sorted(set(p.tolist())):
            keep = p >= t
            if keep.sum() and (1 - y[keep].mean()) <= target_risk:
                threshold = float(t)
                break
    return {"usable": True, "features": FEATURES, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
            "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]), "threshold": threshold,
            "target_risk": target_risk, "objective": objective, "n_dev_answered": int(len(y)), "dev_positive_rate": float(y.mean())}


def score(model: dict, r: dict) -> float | None:
    f = features(r)
    if f is None or not model.get("usable"):
        return None
    z = (np.array(f) - np.array(model["mean"])) / np.array(model["scale"])
    return float(1 / (1 + np.exp(-(z @ np.array(model["coef"]) + model["intercept"]))))


def apply(model: dict, r: dict) -> dict:
    """Return a copy of the record with calibrated abstention applied."""
    s = score(model, r)
    if s is None or s >= model["threshold"]:
        return dict(r, calibrated_score=s)
    return dict(r, refused=True, answer="The document does not contain sufficient information to answer this question.",
                decision="refused_calibrated", check=None, calibrated_score=s)


def save(model: dict, path) -> None:
    path.write_text(json.dumps(model, indent=2))