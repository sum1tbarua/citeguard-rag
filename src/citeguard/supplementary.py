"""Supplementary analyses added after the test results were seen (not part of the frozen 44-test family).

    PYTHONPATH=src python -m citeguard.supplementary [--results results] [--boot 2000]

Reads the same saved test predictions as stats.py; no language model is called and no answer changes.
Writes results/stats/:
  retrieval_breakdown.csv        answerable questions by outcome and by where the gold evidence was:
                                 in the 4 passages given to the generator / ranked 5-8 / not in the top 8
  regeneration_tests.csv         housing, regeneration on (main) vs off (no_regeneration), exact McNemar,
                                 unadjusted p and the Holm p it would get if added to the 44-test family
  regeneration_pairs.csv         the recovered questions: first vs regenerated answer, similarity without citations
  refusal_sensitivity.csv        refusals whose raw text holds more than the refusal sentence, per run
  refusal_sensitivity_tests.csv  the 44 confirmatory tests recomputed with every refusal whose raw text
                                 continues with "however" counted as an answer, scored as grounded whenever
                                 gold evidence was in its context (best case for the hedging generator)
  privacyqa_false_answer_by_document.csv  the one significant PrivacyQA result, per document
  independent_by_run.csv         independent NLI check (pre-specified metric) per run, and its agreement with the
                                 system's own support check
  independent_tests.csv          validation on/off, regeneration on/off and lexsem vs NLI validator, re-tested on
                                 independently grounded answers (supplementary; Holm within these tests)
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np

from . import adapters, calibrate
from . import stats as S
from .config import load_config
from .llm import REFUSAL
from .metrics import hit, score_record
from .validate import is_refusal


def _raw(r: dict) -> str:
    return " ".join((r["raw_answer"] or "").split())


def hedged(r: dict) -> bool:
    """Refused, and the raw text holds the refusal phrase plus other text."""
    t = _raw(r)
    return r["refused"] and bool(t) and t != REFUSAL and is_refusal(t)


def however(r: dict) -> bool:
    return hedged(r) and "however" in _raw(r).lower()


def _in_context(r: dict, q: dict) -> bool:
    return bool(hit(r["retrieved"][: r["n_context"]], q["gold"]))


def reclassify(preds: list[dict], qs: dict, out: dict) -> dict:
    out = copy.deepcopy(out)
    for r in preds:
        if not however(r):
            continue
        q, v = qs[r["qid"]], out[r["qid"]]
        if q["answerable"]:
            g = _in_context(r, q)
            v.update(grounded=g, false_refusal=False, overall=g)
        else:
            v.update(false_answer=True, overall=False)
    return out


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(argv)
    out_dir = a.results / "stats"
    cfg = load_config()
    cal = json.loads((a.results / "calibration.json").read_text())
    Q = {ds: {q["qid"]: q for q in adapters.load(ds, "test")[1]} for ds in S.DATASETS}
    runs = {(ds, p.parent.name): S._load(p) for ds in S.DATASETS for p in (a.results / "runs/test" / ds).glob("*/predictions.jsonl")}
    for g in S.GENERATORS:
        for ds in S.DATASETS:
            runs[(ds, g + "+calibrated")] = [calibrate.apply(cal, r) for r in runs[(ds, g)]]
    O = {k: S.outcomes(v, Q[k[0]], cfg) for k, v in runs.items()}

    # 1. retrieval breakdown (context = the 4 passages the answer was generated from; top-k = all 8 retrieved)
    rows = []
    for ds in S.DATASETS:
        for g in S.GENERATORS:
            c = {}
            for r in runs[(ds, g)]:
                q = Q[ds][r["qid"]]
                if not q["answerable"]:
                    continue
                s = score_record(r, q, cfg)
                where = "in_context" if s["hit_context"] else ("ranked_5_to_8" if s["hit_topk"] else "not_in_top8")
                what = "grounded" if s["grounded_correct"] else ("refused" if r["refused"] else "answered_not_grounded")
                c[(what, where)] = c.get((what, where), 0) + 1
            for what in ("grounded", "refused", "answered_not_grounded"):
                rows.append({"dataset": ds, "generator": g, "outcome": what,
                             **{w: c.get((what, w), 0) for w in ("in_context", "ranked_5_to_8", "not_in_top8")}})
    _write(out_dir / "retrieval_breakdown.csv", rows)

    # 2. regeneration on vs off (housing only has the no_regeneration ablation)
    conf = list(csv.DictReader((out_dir / "confirmatory_tests.csv").open()))
    rg = []
    for m in ("grounded", "false_refusal", "false_answer", "overall"):
        x, y, docs = S.paired(O[("housing", "no_regeneration")], O[("housing", "main")], m)
        n10, n01, p = S.mcnemar_exact(x, y)
        lo, hi = S.cluster_boot(x.astype(float), y.astype(float), docs, a.boot)
        rg.append({"dataset": "housing", "reference": "no_regeneration", "comparison": "main", "metric": m, "n": len(x),
                   "ref_k": int(x.sum()), "cmp_k": int(y.sum()), "diff_pp": round(100 * (y.mean() - x.mean()), 2),
                   "boot_ci_pp_lo": round(100 * lo, 2), "boot_ci_pp_hi": round(100 * hi, 2),
                   "ref_only": n10, "cmp_only": n01, "p_exact": p})
    allp = S.holm([float(t["p_exact"]) for t in conf] + [t["p_exact"] for t in rg])
    for t, padj in zip(rg, allp[len(conf):]):
        t["p_holm_if_added_to_family"] = padj
    _write(out_dir / "regeneration_tests.csv", rg)
    # 2b. the recovered questions: first answer (failed the check) vs regenerated answer (passed), text compared
    #     with citation markers removed (word-sequence similarity, difflib ratio)
    import difflib
    import re
    strip = lambda t: re.sub(r"\[[^\]]*Source[^\]]*\]", "", t or "").lower().split()
    off = {r["qid"]: r for r in runs[("housing", "no_regeneration")]}
    pairs = []
    for r in runs[("housing", "main")]:
        if r["regeneration_accepted"] and not r["refused"] and off[r["qid"]]["refused"]:
            w1, w2 = strip(r["raw_answer"]), strip(r["answer"])
            pairs.append({"qid": r["qid"], "words_first": len(w1), "words_regenerated": len(w2),
                          "similarity_without_citations": round(difflib.SequenceMatcher(None, w1, w2).ratio(), 3)})
    _write(out_dir / "regeneration_pairs.csv", pairs)

    # 3. refusal-classification sensitivity
    sens = []
    for ds in S.DATASETS:
        for g in S.GENERATORS + ("validation_off",):
            P = runs[(ds, g)]
            for label, f in (("refusal_plus_text", hedged), ("refusal_plus_however", however)):
                H = [r for r in P if f(r)]
                A = [r for r in H if Q[ds][r["qid"]]["answerable"]]
                sens.append({"dataset": ds, "run": g, "definition": label, "refusals_total": sum(r["refused"] for r in P),
                             "matching": len(H), "answerable": len(A),
                             "answerable_gold_in_context": sum(_in_context(r, Q[ds][r["qid"]]) for r in A),
                             "unanswerable": len(H) - len(A)})
    _write(out_dir / "refusal_sensitivity.csv", sens)
    O2 = {k: reclassify(runs[k], Q[k[0]], v) for k, v in O.items()}
    rs = []
    for t in conf:
        x, y, docs = S.paired(O2[(t["dataset"], t["reference"])], O2[(t["dataset"], t["comparison"])], t["metric"])
        n10, n01, p = S.mcnemar_exact(x, y)
        rs.append({k: t[k] for k in ("family", "dataset", "reference", "comparison", "metric", "ref_k", "cmp_k", "p_holm")}
                  | {"sens_ref_k": int(x.sum()), "sens_cmp_k": int(y.sum()),
                     "sens_diff_pp": round(100 * (y.mean() - x.mean()), 2), "sens_p_exact": p})
    for t, padj in zip(rs, S.holm([t["sens_p_exact"] for t in rs])):
        t["sens_p_holm"] = padj
        t["significant_before"] = float(t["p_holm"]) < 0.05
        t["significant_after"] = padj < 0.05
    _write(out_dir / "refusal_sensitivity_tests.csv", rs)

    # 4. PrivacyQA false answers, Mistral vs gpt-4.1-mini, per document (8 documents in the test split)
    a_, b_ = O[("privacyqa", "main")], O[("privacyqa", "gpt_mini")]
    per = {}
    for q, v in a_.items():
        if v["answerable"]:
            continue
        d = per.setdefault(v["doc"], {"document": v["doc"], "unanswerable": 0, "mistral_false_answers": 0, "gpt_false_answers": 0})
        d["unanswerable"] += 1; d["mistral_false_answers"] += v["false_answer"]; d["gpt_false_answers"] += b_[q]["false_answer"]
    _write(out_dir / "privacyqa_false_answer_by_document.csv", sorted(per.values(), key=lambda d: -d["unanswerable"]))
    # 5. independent NLI check (pre-specified metric; the paired tests below are supplementary)
    #    independently grounded = answered, gold evidence in context, every sentence entailed (>= min_entailment)
    #    by cross-encoder/nli-deberta-v3-base against the passage it cites (evaluate.py, independent.json)
    thr = cfg["validation"]["min_entailment"]
    have = {k for k in runs if "+" not in k[1] and (a.results / "runs/test" / k[0] / k[1] / "independent.json").exists()}
    ind_rows, IO = [], {}
    for ds, run in sorted(have):
        meta = json.loads((a.results / "runs/test" / ds / run / "independent.json").read_text())
        sc, o = meta["scores"], {}
        sent_e, sent_n = 0, 0
        for r in runs[(ds, run)]:
            q = Q[ds][r["qid"]]
            s = score_record(r, q, cfg, sc.get(r["qid"]))
            ans = not r["refused"]
            if ans and r["check"]:
                sent_n += len(sc[r["qid"]]); sent_e += sum(e >= thr for e in sc[r["qid"]])
            o[r["qid"]] = {"doc": q["doc_id"], "answerable": q["answerable"], "answered": ans, "sys": s["supported"],
                           "all": s["independent_all"], "any": s["independent_any"],
                           "ind_grounded": q["answerable"] and ans and _in_context(r, q) and s["independent_all"]}
        IO[(ds, run)] = o
        A = [v for v in o.values() if v["answered"]]
        U = [v for v in A if not v["answerable"]]
        ind_rows.append({"dataset": ds, "run": run, "model": meta["model"], "method": meta["method"], "answered": len(A),
                         "system_supported": sum(v["sys"] for v in A), "independent_all": sum(v["all"] for v in A),
                         "independent_any": sum(v["any"] for v in A), "sentences": sent_n, "sentences_entailed": sent_e,
                         "answerable": sum(v["answerable"] for v in o.values()),
                         "independently_grounded": sum(v["ind_grounded"] for v in o.values()),
                         "false_answers": len(U), "false_answers_independent_all": sum(v["all"] for v in U),
                         "system_passed_independent_all": sum(v["all"] for v in A if v["sys"]),
                         "system_failed": sum(not v["sys"] for v in A),
                         "system_failed_independent_all": sum(v["all"] for v in A if not v["sys"])})
    if ind_rows:
        _write(out_dir / "independent_by_run.csv", ind_rows)
        it = []
        for ds, ref, cmp in [(d, "validation_off", "main") for d in S.DATASETS] + [("housing", "no_regeneration", "main"), ("housing", "main", "validator_nli")]:
            if (ds, ref) not in IO or (ds, cmp) not in IO:
                continue
            x_, y_ = IO[(ds, ref)], IO[(ds, cmp)]
            qs = sorted(k for k in x_ if x_[k]["answerable"])
            x = np.array([x_[k]["ind_grounded"] for k in qs]); y = np.array([y_[k]["ind_grounded"] for k in qs])
            n10, n01, p = S.mcnemar_exact(x, y)
            lo, hi = S.cluster_boot(x.astype(float), y.astype(float), [x_[k]["doc"] for k in qs], a.boot)
            it.append({"dataset": ds, "reference": ref, "comparison": cmp, "metric": "independently_grounded", "n": len(qs),
                       "ref_k": int(x.sum()), "cmp_k": int(y.sum()), "diff_pp": round(100 * (y.mean() - x.mean()), 2),
                       "boot_ci_pp_lo": round(100 * lo, 2), "boot_ci_pp_hi": round(100 * hi, 2),
                       "ref_only": n10, "cmp_only": n01, "p_exact": p})
        for t, padj in zip(it, S.holm([t["p_exact"] for t in it])):
            t["p_holm_within_these"] = padj
        _write(out_dir / "independent_tests.csv", it)
        # exploratory (added 2026-12-12 after seeing the PrivacyQA ordering): every generator pair on every dataset,
        # independently grounded answers, Holm within these 9; compare with the frozen family's grounded tests
        gx = []
        for ds in S.DATASETS:
            for ref, cmp in (("main", "claude_haiku"), ("main", "gpt_mini"), ("claude_haiku", "gpt_mini")):
                if (ds, ref) not in IO or (ds, cmp) not in IO:
                    continue
                x_, y_ = IO[(ds, ref)], IO[(ds, cmp)]
                qs = sorted(k for k in x_ if x_[k]["answerable"])
                x = np.array([x_[k]["ind_grounded"] for k in qs]); y = np.array([y_[k]["ind_grounded"] for k in qs])
                n10, n01, p = S.mcnemar_exact(x, y)
                lo, hi = S.cluster_boot(x.astype(float), y.astype(float), [x_[k]["doc"] for k in qs], a.boot)
                frozen = next(t for t in conf if t["dataset"] == ds and t["reference"] == ref and t["comparison"] == cmp and t["metric"] == "grounded")
                gx.append({"dataset": ds, "reference": ref, "comparison": cmp, "n": len(qs),
                           "runtime_ref_k": int(frozen["ref_k"]), "runtime_cmp_k": int(frozen["cmp_k"]), "runtime_p_holm_44": float(frozen["p_holm"]),
                           "independent_ref_k": int(x.sum()), "independent_cmp_k": int(y.sum()),
                           "independent_diff_pp": round(100 * (y.mean() - x.mean()), 2),
                           "boot_ci_pp_lo": round(100 * lo, 2), "boot_ci_pp_hi": round(100 * hi, 2),
                           "ref_only": n10, "cmp_only": n01, "p_exact": p})
        for t, padj in zip(gx, S.holm([t["p_exact"] for t in gx])):
            t["p_holm_within_9"] = padj
        if gx:
            _write(out_dir / "independent_generator_tests_exploratory.csv", gx)
        if ("housing", "main") in IO and ("housing", "validator_nli") in IO:
            m_, n_ = IO[("housing", "main")], IO[("housing", "validator_nli")]
            ks = [k for k in m_ if m_[k]["answerable"] and m_[k]["answered"] and not n_[k]["answered"]]
            _write(out_dir / "independent_nli_refused.csv",
                   [{"answerable_answered_by_default_refused_by_nli": len(ks),
                     "default_answer_all_sentences_entailed": sum(m_[k]["all"] for k in ks),
                     "default_answer_independently_grounded": sum(m_[k]["ind_grounded"] for k in ks)}])
    print(f"wrote {out_dir}: retrieval_breakdown.csv, regeneration_tests.csv, regeneration_pairs.csv, refusal_sensitivity.csv, "
          f"refusal_sensitivity_tests.csv, privacyqa_false_answer_by_document.csv"
          + (", independent_by_run.csv, independent_tests.csv" if ind_rows else " (no independent.json found)"))


if __name__ == "__main__":
    main()