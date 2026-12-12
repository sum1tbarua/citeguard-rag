"""Confirmatory statistics of the frozen analysis plan, computed from saved test predictions only.

    PYTHONPATH=src python -m citeguard.stats [--results results] [--boot 2000]

Writes results/stats/: metrics_all.csv (every run, with Wilson 95% CIs), confirmatory_tests.csv
(exact McNemar, percentage-point differences, Holm-adjusted p-values, document-level bootstrap CIs),
calibration_sensitivity.csv and descriptives.json. No language model is called and no answer changes.

Per-question outcomes (the denominators the paper states):
  grounded        answerable questions: answered, gold evidence in the answer's context, every sentence supported
  false_refusal   answerable questions: refused
  false_answer    unanswerable questions: answered
  overall         all questions: grounded if answerable, refused if unanswerable
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from . import adapters, calibrate
from .config import load_config
from .metrics import score_record, summarize
from .pipeline import without_expansion

DATASETS = ("housing", "privacyqa", "cuad")
GENERATORS = ("main", "claude_haiku", "gpt_mini")
NAMES = {"main": "Mistral 7B", "claude_haiku": "Claude Haiku 5.5", "gpt_mini": "gpt-4.1-mini"}
# CUAD dev contracts that are near-duplicates of test contracts (TF-IDF cosine 0.95 and 0.87; see analysis plan)
NEAR_DUP_DEV_DOCS = {
    "ChinaRealEstateInformationCorp_20090929_F-1_EX-10.32_4771615_EX-10.32_Content License Agreement",
    "IdeanomicsInc_20151124_8-K_EX-10.2_9354744_EX-10.2_Content License Agreement",
}


# ---------- statistics ----------
def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Exact (binomial) McNemar test on paired binary outcomes. Returns (b10, b01, two-sided p)."""
    n10 = int(np.sum(a & ~b))   # a yes, b no
    n01 = int(np.sum(~a & b))   # a no, b yes
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    k = min(n10, n01)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return n10, n01, min(1.0, p)


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def cluster_boot(a: np.ndarray, b: np.ndarray, docs: list[str], n_boot: int, seed: int = 0) -> tuple[float, float]:
    """95% percentile CI of mean(b) - mean(a), resampling whole documents (questions of one document stay together)."""
    rng = np.random.default_rng(seed)
    groups = {}
    for i, d in enumerate(docs):
        groups.setdefault(d, []).append(i)
    keys = list(groups)
    idx = [np.array(groups[k]) for k in keys]
    diffs = np.empty(n_boot)
    for t in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        rows = np.concatenate([idx[j] for j in pick])
        diffs[t] = b[rows].mean() - a[rows].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)


# ---------- data ----------
def _load(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open() if l.strip()]


def outcomes(preds: list[dict], qs: dict, cfg: dict) -> dict:
    """qid -> per-question outcome flags."""
    out = {}
    for r in preds:
        q = qs[r["qid"]]
        s = score_record(r, q, cfg)
        answered = not r["refused"]
        out[r["qid"]] = {
            "answerable": q["answerable"], "doc": q["doc_id"],
            "grounded": bool(s["grounded_correct"]), "false_refusal": q["answerable"] and not answered,
            "false_answer": (not q["answerable"]) and answered,
            "overall": bool(s["grounded_correct"]) if q["answerable"] else not answered,
        }
    return out


SCOPE = {"grounded": True, "false_refusal": True, "false_answer": False, "overall": None}


def paired(oa: dict, ob: dict, metric: str):
    want = SCOPE[metric]
    qids = sorted(q for q in oa if want is None or oa[q]["answerable"] == want)
    a = np.array([oa[q][metric] for q in qids], bool)
    b = np.array([ob[q][metric] for q in qids], bool)
    return a, b, [oa[q]["doc"] for q in qids]


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    z, p = 1.959964, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def refit_calibration(results: Path, exclude_docs: set[str], objective: str, target_risk: float) -> dict:
    cfg = load_config()
    recs, labels = [], {}
    for ds in ("privacyqa", "cuad"):
        qs = {q["qid"]: q for q in adapters.load(ds, "dev")[1]}
        for r in _load(results / "runs/dev" / ds / "main" / "predictions.jsonl"):
            if qs[r["qid"]]["doc_id"] in exclude_docs:
                continue
            r = without_expansion(r)
            recs.append(r)
            labels[r["qid"]] = score_record(r, qs[r["qid"]], cfg)["grounded_correct"]
    return calibrate.fit(recs, labels, target_risk, objective)


# ---------- main ----------
def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(argv)
    out_dir = a.results / "stats"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    cal = json.loads((a.results / "calibration.json").read_text())
    Q = {ds: {q["qid"]: q for q in adapters.load(ds, "test")[1]} for ds in DATASETS}
    runs = {(ds, p.parent.name): _load(p) for ds in DATASETS for p in (a.results / "runs/test" / ds).glob("*/predictions.jsonl")}
    for g in GENERATORS:
        for ds in DATASETS:
            if (ds, g) in runs:
                runs[(ds, g + "+calibrated")] = [calibrate.apply(cal, r) for r in runs[(ds, g)]]

    # 1. every run, every metric, with Wilson CIs
    keys = ["retrieval_hit_context", "grounded_accuracy", "false_refusal", "true_refusal", "false_answer",
            "overall_accuracy", "citation_validity", "raw_citation_validity", "evidence_support",
            "regeneration_attempted", "answer_f1_at_threshold"]
    rows = []
    for (ds, name), preds in sorted(runs.items()):
        m = summarize([score_record(r, Q[ds][r["qid"]], cfg) for r in preds])
        row = {"dataset": ds, "config": name, **m["counts"]}
        for k in keys:
            if k in m and m[k]["n"]:
                row[f"{k}_k"], row[f"{k}_n"], row[f"{k}_rate"] = m[k]["k"], m[k]["n"], round(m[k]["rate"], 4)
                row[f"{k}_ci_lo"], row[f"{k}_ci_hi"] = m[k]["ci95"]
        rows.append(row)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("dataset", "config"), k))
    with (out_dir / "metrics_all.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

    # 2. confirmatory family (frozen plan), exact McNemar + Holm + document bootstrap
    O = {k: outcomes(v, Q[k[0]], cfg) for k, v in runs.items()}
    tests = []
    def add(family, ds, ref, alt, metric):
        if (ds, ref) not in O or (ds, alt) not in O:
            return
        x, y, docs = paired(O[(ds, ref)], O[(ds, alt)], metric)
        n10, n01, p = mcnemar_exact(x, y)
        lo, hi = cluster_boot(x.astype(float), y.astype(float), docs, a.boot)
        tests.append({"family": family, "dataset": ds, "reference": ref, "comparison": alt, "metric": metric,
                      "n": len(x), "ref_k": int(x.sum()), "cmp_k": int(y.sum()),
                      "ref_rate": round(x.mean(), 4), "cmp_rate": round(y.mean(), 4),
                      "diff_pp": round(100 * (y.mean() - x.mean()), 2),
                      "boot_ci_pp_lo": round(100 * lo, 2), "boot_ci_pp_hi": round(100 * hi, 2),
                      "ref_only": n10, "cmp_only": n01, "p_exact": p})
    for ds in DATASETS:
        for m in ("grounded", "false_answer"):
            add("1 validation on vs off", ds, "validation_off", "main", m)
        for ref, alt in (("main", "claude_haiku"), ("main", "gpt_mini"), ("claude_haiku", "gpt_mini")):
            for m in ("grounded", "false_refusal", "false_answer"):
                add("2 generator", ds, ref, alt, m)
        for m in ("false_answer", "false_refusal", "overall"):
            add("3 calibrated vs uncalibrated", ds, "main", "main+calibrated", m)
    for m in ("grounded", "false_refusal"):
        add("4 lexsem vs NLI validator", "housing", "main", "validator_nli", m)
    for t, padj in zip(tests, holm([t["p_exact"] for t in tests])):
        t["p_holm"] = padj
        t["significant_holm_0.05"] = padj < 0.05
    with (out_dir / "confirmatory_tests.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tests[0])); w.writeheader(); w.writerows(tests)

    # 3. calibration sensitivity: refit without the 2 near-duplicate CUAD dev questions
    cc = cfg["calibration"]
    full = refit_calibration(a.results, set(), cc.get("objective", "accuracy"), cc["target_risk"])
    excl = refit_calibration(a.results, NEAR_DUP_DEV_DOCS, cc.get("objective", "accuracy"), cc["target_risk"])
    sens = []
    for label, model in (("as fitted (calibration.json)", cal), ("refit, all dev", full), ("refit, near-duplicates excluded", excl)):
        for ds in DATASETS:
            o = outcomes([calibrate.apply(model, r) for r in runs[(ds, "main")]], Q[ds], cfg)
            sens.append({"calibration": label, "threshold": round(model["threshold"], 6), "dataset": ds,
                         **{m: sum(v[m] for v in o.values()) for m in ("grounded", "false_refusal", "false_answer", "overall")}})
    with (out_dir / "calibration_sensitivity.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sens[0])); w.writeheader(); w.writerows(sens)

    # 4. descriptives: refusal detection, failure breakdown by retrieval
    from .validate import is_refusal
    from .llm import REFUSAL
    desc = {}
    for ds in DATASETS:
        for g in GENERATORS + ("qwen",):
            if (ds, g) not in runs:
                continue
            P = runs[(ds, g)]
            raw = [" ".join((r["raw_answer"] or "").split()) for r in P]
            desc[f"{ds}/{g}"] = {
                "raw_exact_refusal": sum(t == REFUSAL for t in raw),
                "raw_refusal_phrase_inside_longer_text": sum(is_refusal(t) and t != REFUSAL and bool(t) for t in raw),
                "raw_hedged_with_however": sum(is_refusal(t) and t != REFUSAL and "however" in t.lower() for t in raw),
                "raw_empty": sum(not t for t in raw),
                "decisions": {k: sum(r["decision"] == k for r in P) for k in sorted({r["decision"] for r in P})},
            }
            fb = {}
            for r in P:
                q = Q[ds][r["qid"]]
                if not q["answerable"]:
                    continue
                s = score_record(r, q, cfg)
                outcome = "grounded" if s["grounded_correct"] else ("refused" if r["refused"] else "answered_not_grounded")
                where = "gold_in_context" if s["hit_context"] else ("gold_in_topk_only" if s["hit_topk"] else "gold_not_retrieved")
                fb[f"{outcome}|{where}"] = fb.get(f"{outcome}|{where}", 0) + 1
            desc[f"{ds}/{g}"]["answerable_outcome_by_retrieval"] = dict(sorted(fb.items()))
    (out_dir / "descriptives.json").write_text(json.dumps(desc, indent=2))
    print(f"wrote {out_dir}: metrics_all.csv ({len(rows)} rows), confirmatory_tests.csv ({len(tests)} tests), "
          f"calibration_sensitivity.csv, descriptives.json")


if __name__ == "__main__":
    main()