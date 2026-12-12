"""Command-line entry point. Every stage is resumable: stop at any time (Ctrl-C, sleep, --max-minutes)
and run the same command again; finished questions are skipped.

  python -m citeguard.runner run --dataset housing --split test [--config main|<ablation>] [--limit N] [--max-minutes M]
  python -m citeguard.runner retrieval-ablations
  python -m citeguard.runner calibrate
  python -m citeguard.runner report
  python -m citeguard.runner status
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import signal
import sys
import time
from pathlib import Path

from . import __version__, adapters, calibrate
from .config import RESULTS_DIR, fingerprint, load_ablations, load_config
from .evaluate import independent_scores
from .llm import LLM
from .metrics import hit, score_record, summarize
from .pipeline import answer_question, without_expansion
from .retrieval import Index

DATASETS = ["housing", "privacyqa", "cuad"]
_STOP = False


def _on_signal(*_):
    global _STOP
    _STOP = True
    print("\nStopping after the current question… (run the same command again to resume)", flush=True)


def config_for(name: str) -> dict:
    if name == "main":
        return load_config()
    abl = load_ablations()
    specs = abl["full"] | abl.get("generators", {})
    if name not in specs:
        sys.exit(f"Unknown config '{name}'. Choose main or one of: {', '.join(specs)}")
    return load_config(specs[name]["overrides"])


API_BACKENDS = ("anthropic", "openai")


def code_hash(parts: list[str] | None = None) -> str:
    """Hash of the code that decides answers, so a code change counts as a new configuration."""
    import hashlib
    here = Path(__file__).parent
    parts = parts or ["chunking.py", "retrieval.py", "llm.py", "validate.py", "pipeline.py", "text.py"]
    return hashlib.sha1(b"".join((here / p).read_bytes() for p in parts)).hexdigest()[:10]


def run_dir(results: Path, split: str, dataset: str, name: str) -> Path:
    return results / "runs" / split / dataset / name


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a line cut off by a hard stop is simply redone
    return out


class CachedLLM:
    """Reuses an earlier model response for an identical request (same model and decoding settings, same
    system prompt, same prompt). Exact because local decoding is deterministic (temperature 0, fixed seed):
    the first-attempt answers of two separate dev runs were identical on 300/300 questions. Ablations that
    share the main run's first prompt (validation_off, raw_generation, no_regeneration, validator_nli) then
    ask the model only for what is new, e.g. regenerations. Every call is logged as cached or live."""

    GEN_KEYS = ("backend", "model", "temperature", "seed", "num_ctx", "num_predict", "num_thread")

    def __init__(self, llm, gcfg: dict, results: Path):
        from .llm import SYSTEM, answer_prompt
        import hashlib
        self.llm, self._h = llm, hashlib.sha1
        self.sig = json.dumps({k: gcfg.get(k) for k in self.GEN_KEYS}, sort_keys=True) + SYSTEM
        self.path = Path("cache") / "llm_responses.jsonl"
        self.mem, self.cached, self.live = {}, 0, 0
        for line in (self.path.read_text().splitlines() if self.path.exists() else []):
            try:
                d = json.loads(line); self.mem[d["k"]] = d["r"]
            except (json.JSONDecodeError, KeyError):
                pass
        # seed from first attempts already saved in finished runs made with the same generation settings
        for meta in (results / "runs").glob("*/*/*/config.json"):
            try:
                g = json.loads(meta.read_text())["config"]["generation"]
            except (json.JSONDecodeError, KeyError):
                continue
            if json.dumps({k: g.get(k) for k in self.GEN_KEYS}, sort_keys=True) + SYSTEM != self.sig:
                continue
            for r in read_jsonl(meta.parent / "predictions.jsonl"):
                n = r.get("n_context_first", r["n_context"])
                raw = r.get("first_raw_answer", r["raw_answer"]) if r.get("expanded") else r["raw_answer"]
                if n and raw is not None:
                    self.mem.setdefault(self._key(answer_prompt(r["question"], r["retrieved"][:n]), None), raw)

    def _key(self, prompt: str, num_ctx) -> str:
        return self._h((self.sig + f"|{num_ctx}|" + prompt).encode()).hexdigest()

    def __call__(self, prompt: str, num_ctx: int | None = None) -> str:
        k = self._key(prompt, num_ctx)
        if k in self.mem:
            self.cached += 1
            return self.mem[k]
        out = self.llm(prompt, num_ctx=num_ctx)
        self.live += 1
        self.mem[k] = out
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps({"k": k, "r": out}) + "\n")
        return out


def _model_digest(cfg: dict) -> str | None:
    if cfg["generation"]["backend"] in API_BACKENDS:
        return "hosted API: served model versions are recorded in results/api_spend.json"
    if cfg["generation"]["backend"] != "ollama":
        return "fake"
    try:
        import requests
        tags = requests.get(f"{cfg['generation']['ollama_url']}/api/tags", timeout=10).json()["models"]
        m = cfg["generation"]["model"]
        for t in tags:
            if t["name"] in (m, f"{m}:latest"):
                return t.get("digest")
    except Exception:
        return None
    return None


def _log_calls(out: Path, llm) -> None:
    if isinstance(llm, CachedLLM):
        p = out / "llm_calls.json"
        old = json.loads(p.read_text()) if p.exists() else {"cached": 0, "live": 0}
        new = {"cached": old["cached"] + llm.cached, "live": old["live"] + llm.live}
        p.write_text(json.dumps(new))
        llm.cached = llm.live = 0
        print(f"  model calls this session: reused {new['cached'] - old['cached']}, new {new['live'] - old['live']} "
              f"(all sessions: reused {new['cached']}, new {new['live']})", flush=True)


def cmd_run(a) -> None:
    cfg = config_for(a.config)
    if a.fake:
        cfg["generation"]["backend"] = "fake"
    fake = cfg["generation"]["backend"] == "fake"
    score_cfg = load_config()
    out = run_dir(a.results, a.split, a.dataset, a.config)
    out.mkdir(parents=True, exist_ok=True)
    meta_path, pred_path = out / "config.json", out / "predictions.jsonl"
    # only what decides the answers counts: chunking, retrieval, generation, validation and the code
    api = cfg["generation"]["backend"] in API_BACKENDS
    code = code_hash() + (code_hash(["api.py"]) if api else "")  # API code counts only for API runs
    fp = fingerprint({"config": {k: cfg[k] for k in ("chunking", "retrieval", "generation", "validation")}, "code": code})
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old["fingerprint"] != fp:
            sys.exit(f"{out} was started with a different configuration or code version ({old['fingerprint']} vs {fp}).\n"
                     "Delete that folder to start it again, or restore the original config.")
    else:
        meta_path.write_text(json.dumps({"fingerprint": fp, "config": cfg, "dataset": a.dataset, "split": a.split,
                                         "citeguard_version": __version__, "python": platform.python_version(),
                                         "model_digest": _model_digest(cfg), "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    docs, questions = adapters.load(a.dataset, a.split)
    if a.limit:
        questions = questions[: a.limit]
    done = {r["qid"] for r in read_jsonl(pred_path)}
    todo = [q for q in questions if q["qid"] not in done]
    print(f"[{a.dataset}/{a.split}/{a.config}] {len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        return
    index = Index(a.dataset, a.split, docs, cfg, fake=fake)
    if api:
        from .api import ApiLLM
        llm = ApiLLM(cfg["generation"], cfg.get("api", {}), a.results / "api_spend.json", f"{a.split}/{a.dataset}/{a.config}")
    else:
        llm = CachedLLM(LLM(cfg["generation"]), cfg["generation"], a.results)
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    t0, deadline = time.time(), (time.time() + a.max_minutes * 60) if a.max_minutes else None
    with pred_path.open("a") as f:
        for i, q in enumerate(todo, 1):
            if _STOP or (deadline and time.time() > deadline):
                _log_calls(out, llm)
                print(f"Paused with {len(todo) - i + 1} questions left. Run the same command to resume.", flush=True)
                sys.exit(3)  # stops run.sh too, so a time limit is not carried on into the next dataset
            try:
                r = answer_question(q, index, llm, cfg, score_cfg, fake)
            except Exception as e:
                if type(e).__name__ != "BudgetExceeded":
                    raise
                print(f"{e}\nStopped with {len(todo) - i + 1} questions left; finished answers are kept.", flush=True)
                sys.exit(3)
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 5 == 0 or i == len(todo):
                eta = (time.time() - t0) / i * (len(todo) - i) / 60
                print(f"  {len(done) + i}/{len(questions)}  ~{eta:.0f} min left", flush=True)
            if cfg["run"]["sleep_seconds"]:
                time.sleep(cfg["run"]["sleep_seconds"])
    _log_calls(out, llm)


def _free_memory() -> None:
    """Release embedding models and GPU (MPS/CUDA) cache between retrieval ablations. Changes no result."""
    import gc
    from . import retrieval
    retrieval._MODELS.clear()
    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def cmd_retrieval_ablations(a) -> None:
    """Retrieval metrics for every retrieval ablation on every test set. No language model."""
    out = a.results / "ablations_retrieval.csv"
    rows = list(csv.DictReader(out.open())) if out.exists() else []
    done = {(r["ablation"], r["dataset"]) for r in rows}
    specs = {"main": {}} | load_ablations()["retrieval"]
    for name, ov in specs.items():
        for ds in DATASETS:
            if (name, ds) in done:
                continue
            cfg = load_config(ov)
            docs, qs = adapters.load(ds, "test")
            idx = Index(ds, "test", docs, cfg, fake=a.fake)
            A = [q for q in qs if q["answerable"]]
            k = cfg["retrieval"]["context_chunks"]
            ctx_hits = top_hits = rr = 0
            for q in A:
                res = idx.search(q["question"], q["doc_id"])
                ctx_hits += hit(res[:k], q["gold"])
                top_hits += hit(res, q["gold"])
                rank = next((i for i, c in enumerate(res, 1) if hit([c], q["gold"])), None)
                rr += 1 / rank if rank else 0
            row = {"ablation": name, "dataset": ds, "answerable": len(A), "hit_context": ctx_hits, "hit_topk": top_hits,
                   "hit_context_rate": round(ctx_hits / len(A), 4), "hit_topk_rate": round(top_hits / len(A), 4),
                   "mrr": round(rr / len(A), 4)}
            rows.append(row)
            print(row, flush=True)
            with out.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                w.writeheader()
                w.writerows(rows)
            del idx
            _free_memory()


def _labels(dataset: str, split: str, preds: list[dict]) -> dict:
    cfg = load_config()
    qs = {q["qid"]: q for q in adapters.load(dataset, split)[1]}
    return {r["qid"]: score_record(r, qs[r["qid"]], cfg)["grounded_correct"] for r in preds}


def cmd_calibrate(a) -> None:
    recs, labels = [], {}
    expand = load_config()["validation"].get("expand_on_refusal", False)
    for ds in ["privacyqa", "cuad"]:
        p = read_jsonl(run_dir(a.results, "dev", ds, "main") / "predictions.jsonl")
        if not p:
            sys.exit(f"No dev predictions for {ds}. Run: ./run.sh dev")
        if not expand:  # fit on the answers the configured system gives (exact: the retry only follows a refusal)
            p = [without_expansion(r) for r in p]
        recs += p
        labels |= _labels(ds, "dev", p)
    cc = load_config()["calibration"]
    model = calibrate.fit(recs, labels, cc["target_risk"], cc.get("objective", "accuracy"))
    path = a.results / "calibration.json"
    calibrate.save(model, path)
    print(json.dumps({k: v for k, v in model.items() if k not in ("mean", "scale", "coef")}, indent=2))


def _scored(results: Path, split: str, ds: str, name: str, model: dict | None = None, fake: bool = False,
            no_expansion: bool = False) -> list[dict] | None:
    path = run_dir(results, split, ds, name)
    preds = read_jsonl(path / "predictions.jsonl")
    if not preds:
        return None
    cfg = load_config()
    qs = {q["qid"]: q for q in adapters.load(ds, split)[1]}
    if no_expansion:  # exact counterfactual from the same run: the first attempt's refusal stands
        preds = [without_expansion(r) for r in preds]
    if model:
        preds = [calibrate.apply(model, r) for r in preds]
    ind = independent_scores(path, preds, cfg["evaluation"]["independent_model"], fake)
    return [score_record(r, qs[r["qid"]], cfg, ind.get(r["qid"])) for r in preds]


def cmd_report(a) -> None:
    rep = a.results / "summary"
    rep.mkdir(parents=True, exist_ok=True)
    cal_path = a.results / "calibration.json"
    model = json.loads(cal_path.read_text()) if cal_path.exists() else None
    thr = load_config()["evaluation"]["answer_f1_threshold"]
    abl = load_ablations()
    names = ["main"] + list(abl["full"]) + list(abl.get("generators", {}))
    gens = set(abl.get("generators", {}))
    table, full = [], {}
    for ds in DATASETS:
        for name in names:
            variants = [(name, None, False)]
            if name == "main":
                if load_config()["validation"].get("expand_on_refusal", False):
                    variants.append(("main-no_expansion", None, True))
                if model:
                    variants.append(("main+calibrated", model, False))
            for variant, mdl, noexp in variants:
                sc = _scored(a.results, "test", ds, name, mdl, a.fake, noexp)
                if not sc:
                    continue
                m = summarize(sc, thr)
                full[f"{ds}/{variant}"] = m
                row = {"dataset": ds, "config": variant, **m["counts"]}
                for key, v in m.items():
                    if isinstance(v, dict) and "rate" in v:
                        row[key] = v["rate"]
                        row[f"{key}_k/n"] = f"{v['k']}/{v['n']}"
                table.append(row)
    (rep / "metrics_full.json").write_text(json.dumps(full, indent=2))
    if table:
        cols = list(dict.fromkeys(k for r in table for k in r))
        with (rep / "metrics_table.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(table)
    if model and model.get("usable"):  # risk-coverage curves from the main run's calibrated scores
        with (rep / "risk_coverage.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["dataset", "threshold", "coverage", "risk"])
            for ds in DATASETS:
                preds = read_jsonl(run_dir(a.results, "test", ds, "main") / "predictions.jsonl")
                if not preds:
                    continue
                lab = _labels(ds, "test", preds)
                pts = [(calibrate.score(model, r), lab[r["qid"]]) for r in preds]
                pts = [(s, y) for s, y in pts if s is not None]
                for t in sorted({s for s, _ in pts}):
                    kept = [y for s, y in pts if s >= t]
                    w.writerow([ds, round(t, 4), round(len(kept) / len(preds), 4), round(1 - sum(kept) / len(kept), 4)])
    print(f"Wrote {rep}/metrics_table.csv, metrics_full.json" + (", risk_coverage.csv" if model else ""))
    for r in table:
        if r["config"].startswith("main") or r["config"] in gens:
            print(f"  {r['dataset']:10s} {r['config']:16s} grounded={r.get('grounded_accuracy')} TR={r.get('true_refusal')} "
                  f"FR={r.get('false_refusal')} support={r.get('evidence_support')} indep_any={r.get('independent_support_any')}")


def cmd_status(a) -> None:
    for split in ["dev", "test"]:
        base = a.results / "runs" / split
        if not base.exists():
            continue
        for d in sorted(p for p in base.glob("*/*") if p.is_dir()):
            n = len(read_jsonl(d / "predictions.jsonl"))
            ds, name = d.parent.name, d.name
            total = len(adapters.load(ds, split)[1])
            print(f"{split:4s} {ds:10s} {name:16s} {n:4d}/{total}{'  done' if n >= total else ''}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="citeguard")
    p.add_argument("--results", type=Path, default=RESULTS_DIR)
    p.add_argument("--fake", action="store_true", help="offline smoke test: no language model, no model downloads")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dataset", choices=DATASETS, required=True)
    r.add_argument("--split", choices=["dev", "test"], default="test")
    r.add_argument("--config", default="main")
    r.add_argument("--limit", type=int)
    r.add_argument("--max-minutes", type=float)
    for c in ["retrieval-ablations", "calibrate", "report", "status"]:
        sub.add_parser(c)
    a = p.parse_args(argv)
    {"run": cmd_run, "retrieval-ablations": cmd_retrieval_ablations, "calibrate": cmd_calibrate,
     "report": cmd_report, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()