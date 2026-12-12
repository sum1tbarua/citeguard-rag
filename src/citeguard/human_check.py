"""Human check analysis (reduced protocol, claude/human-check-protocol-scope-change.md), written before any result was seen.

    PYTHONPATH=src python -m citeguard.human_check --key KEY.csv --a1 Annotator_1.xlsx --a2 Annotator_2.xlsx \
        [--a3 Annotator_3.xlsx] [--adjudicated Adjudicated.xlsx] [--out results/stats/human_check]

Annotators 1 and 2 are authors; annotator 3 is an independent annotator (a graduate student not involved in the
study), added by the amendment of 2026-12-12, before any label of annotators 2 or 3 was seen.

Inputs: the item key (code -> dataset, generator, sampling weight, automated outcome, both checks' results) and the
returned workbooks (Answers sheet: E relevance, F correctness, G grounding). Only the 63 representative items are used.

Outputs (CSV + JSON):
  agreement.csv     raw percent agreement and Cohen's kappa for each pair of annotators, and Fleiss' kappa for all
                    three when --a3 is given, per label (unweighted, all 63 items)
  resolved labels   with three annotators: the majority label (at least 2 of 3) per item and label; where all three
                    differ, the label agreed by discussion, read from --adjudicated (no_majority.csv lists those
                    items; the script stops until they are adjudicated). With two annotators: --adjudicated as before.
  estimates.csv     design-weighted estimates (weights = cell size / 7) with 95% intervals from a stratified bootstrap
                    (resampling items within each dataset x generator cell; 2000 resamples; seed 0), per label source:
                    each annotator separately, and the resolved labels (majority / adjudicated)
                      - correctness: share of answered responses judged correct (and correct or partially correct)
                      - refusals: share of refusals judged appropriate
                      - grounding: share of answered responses judged all supported
                      - system check vs humans: among answered responses the system check passed (all of them by
                        construction), share judged all supported
                      - independent check vs humans: share judged all supported among responses the independent check
                        passed, and among those it failed; agreement of the independent check with the human label
                      - grounded proxy vs humans: among responses the frozen metric counts as grounded, share judged correct
No language model is called; nothing in the key or the predictions changes.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

REFUSAL_COR = {"appropriate refusal", "unwarranted refusal"}


def read_labels(path: Path) -> dict:
    ws = load_workbook(path, data_only=True)["Answers"]
    out = {}
    for r in range(3, ws.max_row + 1):
        code = ws.cell(r, 1).value
        if code and str(code).startswith("A"):
            out[code] = {k: (str(ws.cell(r, c).value or "").strip()) for k, c in (("rel", 5), ("cor", 6), ("grd", 7))}
    return out


def kappa(a: list, b: list) -> float:
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in cats) / (n * n)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def fleiss_kappa(rows: list) -> float:
    """Fleiss' kappa for items each labelled by the same number of raters (rows: one list of labels per item)."""
    n, cats = len(rows[0]), sorted({x for r in rows for x in r}, key=str)
    counts = [[r.count(c) for c in cats] for r in rows]
    p_i = [(sum(x * x for x in row) - n) / (n * (n - 1)) for row in counts]
    p_j = [sum(row[j] for row in counts) / (len(rows) * n) for j in range(len(cats))]
    pe = sum(p * p for p in p_j)
    return float("nan") if pe == 1 else (sum(p_i) / len(p_i) - pe) / (1 - pe)


def weighted_share(items: list, num, den, boot: int = 2000, seed: int = 0) -> dict:
    """Design-weighted share sum(w*num)/sum(w*den) over items with den, with a stratified bootstrap 95% interval."""
    sel = [it for it in items if den(it)]
    if not sel:
        return {"n": 0, "k": 0, "estimate": None, "ci_lo": None, "ci_hi": None}
    def est(xs):
        d = sum(x["w"] for x in xs)
        return sum(x["w"] for x in xs if num(x)) / d if d else float("nan")
    cells = {}
    for it in sel:
        cells.setdefault(it["cell"], []).append(it)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(boot):
        xs = []
        for members in cells.values():
            xs += [members[i] for i in rng.integers(0, len(members), len(members))]
        vals.append(est(xs))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return {"n": len(sel), "k": sum(bool(num(x)) for x in sel), "estimate": round(est(sel), 4),
            "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("--a1", type=Path, required=True)
    ap.add_argument("--a2", type=Path)
    ap.add_argument("--a3", type=Path, help="independent annotator")
    ap.add_argument("--adjudicated", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/stats/human_check"))
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)

    key = {k["code"]: k for k in csv.DictReader(a.key.open()) if k["kind"] == "representative"}
    assert len(key) == 63, f"expected 63 representative items, found {len(key)}"
    sources = {"annotator_1": read_labels(a.a1)}
    if a.a2:
        sources["annotator_2"] = read_labels(a.a2)
    if a.a3:
        assert a.a2, "--a3 needs --a2"
        sources["annotator_3"] = read_labels(a.a3)
    for name, lab in sources.items():
        missing = [c for c in key if c not in lab or not all(lab[c].values())]
        assert not missing, f"{name}: missing labels for {missing[:5]}"
    adjudicated = read_labels(a.adjudicated) if a.adjudicated else None
    if "annotator_3" in sources:
        trio = [sources[n] for n in ("annotator_1", "annotator_2", "annotator_3")]
        resolved, open_items = {}, []
        for c in sorted(key):
            resolved[c] = {}
            for lab in ("rel", "cor", "grd"):
                top, cnt = Counter(t[c][lab] for t in trio).most_common(1)[0]
                if cnt >= 2:
                    resolved[c][lab] = top
                elif adjudicated and adjudicated.get(c, {}).get(lab):
                    resolved[c][lab] = adjudicated[c][lab]
                else:
                    open_items.append({"code": c, "label": lab, **{f"annotator_{i+1}": t[c][lab] for i, t in enumerate(trio)}})
        if open_items:
            with (a.out / "no_majority.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(open_items[0])); w.writeheader(); w.writerows(open_items)
            raise SystemExit(f"{len(open_items)} item-labels have no majority; resolve them by discussion, enter the agreed "
                             f"labels in a copy of a workbook and pass it as --adjudicated (list: {a.out / 'no_majority.csv'})")
        sources["resolved"] = resolved
    elif adjudicated:
        missing = [c for c in key if c not in adjudicated or not all(adjudicated[c].values())]
        assert not missing, f"adjudicated: missing labels for {missing[:5]}"
        sources["adjudicated"] = adjudicated

    # agreement between annotators (all 63 items, unweighted)
    agree = []
    names = [n for n in ("annotator_1", "annotator_2", "annotator_3") if n in sources]
    if len(names) >= 2:
        codes = sorted(key)
        labels = [(n, (lambda lab: (lambda l: l[lab]))(lab), None) for lab, n in (("rel", "relevance"), ("cor", "correctness"), ("grd", "grounding"))]
        labels += [("correct (vs not), answered only", lambda l: l["cor"] == "correct", True),
                   ("all supported (vs not), answered only", lambda l: l["grd"] == "all supported", True)]
        for name, f, answered_only in labels:
            sel = [c for c in codes if not answered_only or all(sources[n][c]["cor"] not in REFUSAL_COR for n in names)]
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    x = [f(sources[names[i]][c]) for c in sel]; y = [f(sources[names[j]][c]) for c in sel]
                    agree.append({"label": name, "annotators": f"{names[i]} vs {names[j]}", "n": len(sel),
                                  "percent_agreement": round(100 * sum(p == q for p, q in zip(x, y)) / max(len(sel), 1), 1),
                                  "kappa": round(kappa(x, y), 3) if sel else None, "kappa_type": "Cohen"})
            if len(names) == 3 and sel:
                rows3 = [[f(sources[n][c]) for n in names] for c in sel]
                agree.append({"label": name, "annotators": "all three", "n": len(sel),
                              "percent_agreement": round(100 * sum(len(set(r)) == 1 for r in rows3) / len(sel), 1),
                              "kappa": round(fleiss_kappa(rows3), 3), "kappa_type": "Fleiss"})
        with (a.out / "agreement.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(agree[0])); w.writeheader(); w.writerows(agree)

    # design-weighted estimates per label source
    rows = []
    for name, lab in sources.items():
        items = []
        for c, k in key.items():
            l = lab[c]
            items.append({"code": c, "cell": (k["dataset"], k["generator"]), "w": float(k["weight"]),
                          "answered": l["cor"] not in REFUSAL_COR, "cor": l["cor"], "grd": l["grd"],
                          "sys": k["system_check_supported"] == "True", "ind": k["independent_all_entailed"] == "True",
                          "auto_grounded": k["automated_outcome"] == "grounded"})
        def add(what, num, den):
            rows.append({"labels": name, "estimate_of": what, **weighted_share(items, num, den, a.boot)})
        add("answered responses judged correct", lambda x: x["cor"] == "correct", lambda x: x["answered"])
        add("answered responses judged correct or partially correct", lambda x: x["cor"] in ("correct", "partially correct"), lambda x: x["answered"])
        add("refusals judged appropriate", lambda x: x["cor"] == "appropriate refusal", lambda x: not x["answered"])
        add("answered responses judged all supported", lambda x: x["grd"] == "all supported", lambda x: x["answered"])
        add("system check passed: judged all supported", lambda x: x["grd"] == "all supported", lambda x: x["answered"] and x["sys"])
        add("independent check passed: judged all supported", lambda x: x["grd"] == "all supported", lambda x: x["answered"] and x["ind"])
        add("independent check failed: judged all supported", lambda x: x["grd"] == "all supported", lambda x: x["answered"] and not x["ind"])
        add("independent check agrees with human (all supported vs not)", lambda x: x["ind"] == (x["grd"] == "all supported"), lambda x: x["answered"])
        add("system check agrees with human (all supported vs not)", lambda x: x["sys"] == (x["grd"] == "all supported"), lambda x: x["answered"])
        add("frozen metric 'grounded': judged correct", lambda x: x["cor"] == "correct", lambda x: x["auto_grounded"])
    with (a.out / "estimates.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (a.out / "summary.json").write_text(json.dumps({"agreement": agree, "estimates": rows}, indent=2))
    print(f"wrote {a.out}: agreement.csv ({len(agree)} rows), estimates.csv ({len(rows)} rows), summary.json")


if __name__ == "__main__":
    main()