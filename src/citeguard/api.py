"""Hosted-model generators (Anthropic Claude, OpenAI) for the generator comparison.

Same SYSTEM prompt and the same pipeline as the local model; only the generator changes.
Keys come from environment variables (ANTHROPIC_API_KEY, OPENAI_API_KEY), which run.sh loads
from a local .env file that is never shared.

Spending is capped: every call's token usage is priced from configs/default.yaml (api.prices_per_million)
and added to results/api_spend.json. Before each call the running total is checked against
api.budget_usd; once it is reached the run stops (resumable), so the cap is never passed by more
than one call (a fraction of a cent).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests

from .llm import SYSTEM

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"


class BudgetExceeded(RuntimeError):
    pass


class Ledger:
    def __init__(self, path: Path, budget_usd: float):
        self.path, self.budget = Path(path), float(budget_usd)
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {"total_usd": 0.0, "runs": {}}

    def check(self) -> None:
        if self.data["total_usd"] >= self.budget:
            raise BudgetExceeded(f"API budget reached: ${self.data['total_usd']:.4f} of ${self.budget:.2f} "
                                 f"(api.budget_usd in configs/default.yaml). Nothing more was sent.")

    def add(self, run_key: str, model: str, served: str, tin: int, tout: int, usd: float, note: str | None = None) -> None:
        r = self.data["runs"].setdefault(run_key, {"model_requested": model, "models_served": [], "calls": 0,
                                                   "input_tokens": 0, "output_tokens": 0, "usd": 0.0, "notes": []})
        if served and served not in r["models_served"]:
            r["models_served"].append(served)
        if note and note not in r["notes"]:
            r["notes"].append(note)
        r["calls"] += 1
        r["input_tokens"] += tin
        r["output_tokens"] += tout
        r["usd"] = round(r["usd"] + usd, 6)
        self.data["total_usd"] = round(self.data["total_usd"] + usd, 6)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2))
        tmp.replace(self.path)


def _is_reasoning_openai(model: str) -> bool:
    return model.startswith(("gpt-5", "o1", "o3", "o4"))


class ApiLLM:
    """Callable like llm.LLM: llm(prompt, num_ctx=None) -> text. num_ctx is ignored (hosted context is large)."""

    def __init__(self, gcfg: dict, acfg: dict, ledger_path: Path, run_key: str):
        self.cfg, self.backend, self.model = gcfg, gcfg["backend"], gcfg["model"]
        prices = (acfg or {}).get("prices_per_million", {})
        if self.model not in prices:
            raise SystemExit(f"No price for '{self.model}' in api.prices_per_million (configs/default.yaml). "
                             "Add it first, so spending can be capped.")
        self.p_in, self.p_out = (float(x) for x in prices[self.model])
        self.ledger = Ledger(ledger_path, acfg.get("budget_usd", 8.0))
        self.run_key = run_key
        var = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}[self.backend]
        self.key = os.environ.get(var)
        if not self.key:
            raise SystemExit(f"{var} is not set. Put it in the .env file in the project folder (see .env.example).")
        self.dropped: set[str] = set()  # sampling parameters the model refused (recorded in api_spend.json)

    def _body(self, prompt: str) -> dict:
        n = int(self.cfg["num_predict"])
        if self.backend == "anthropic":
            # Thinking off: newer Claude models think by default and the thinking counts toward max_tokens,
            # which can leave no answer text within the same answer budget the other generators get.
            body = {"model": self.model, "max_tokens": n, "system": SYSTEM, "thinking": {"type": "disabled"},
                    "messages": [{"role": "user", "content": prompt}], "temperature": self.cfg["temperature"]}
        else:
            body = {"model": self.model, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
            if _is_reasoning_openai(self.model):  # reasoning models: no sampling parameters; keep hidden reasoning minimal
                body |= {"reasoning_effort": "minimal", "max_completion_tokens": n + 2000}
            else:
                body |= {"temperature": self.cfg["temperature"], "seed": self.cfg["seed"], "max_completion_tokens": n}
        for k in self.dropped:
            body.pop(k, None)
        return body

    def _post(self, body: dict) -> requests.Response:
        if self.backend == "anthropic":
            headers = {"x-api-key": self.key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
            return requests.post(ANTHROPIC_URL, json=body, headers=headers, timeout=120)
        return requests.post(OPENAI_URL, json=body, headers={"Authorization": f"Bearer {self.key}"}, timeout=120)

    def __call__(self, prompt: str, num_ctx: int | None = None) -> str:
        self.ledger.check()
        wait = 5.0
        for attempt in range(10):
            body = self._body(prompt)
            try:
                r = self._post(body)
            except requests.RequestException:
                time.sleep(wait); wait = min(wait * 2, 120); continue
            low = r.text.lower() if r.status_code >= 400 else ""
            if any(w in low for w in ("credit balance", "insufficient_quota", "credit_balance_exhausted", "billing")):
                raise BudgetExceeded(f"{self.backend} reports no credit left: {r.text[:300]}")
            if r.status_code == 400:
                msg = low
                bad = [k for k in ("temperature", "seed") if k in body and k in msg and k not in self.dropped]
                if bad:  # the model does not accept this sampling parameter: send without it, and record that
                    self.dropped.update(bad)
                    continue
                raise SystemExit(f"{self.backend} rejected the request: {r.text[:500]}")
            if r.status_code in (401, 403):
                raise SystemExit(f"{self.backend} refused the API key ({r.status_code}). Check the key in .env.")
            if r.status_code == 404:
                raise SystemExit(f"{self.backend} does not know model '{self.model}': {r.text[:300]}")
            if r.status_code == 429 or r.status_code >= 500:  # rate limit or overloaded: wait and retry
                ra = r.headers.get("retry-after")
                time.sleep(float(ra) if ra and ra.replace(".", "").isdigit() else wait)
                wait = min(wait * 2, 120)
                continue
            r.raise_for_status()
            j = r.json()
            if self.backend == "anthropic":
                text = "".join(c.get("text", "") for c in j.get("content", []) if c.get("type") == "text")
                tin, tout, served = j["usage"]["input_tokens"], j["usage"]["output_tokens"], j.get("model", "")
                stop = j.get("stop_reason")
                kinds = sorted({c.get("type", "?") for c in j.get("content", [])})
            else:
                text = j["choices"][0]["message"].get("content") or ""
                tin, tout = j["usage"]["prompt_tokens"], j["usage"]["completion_tokens"]
                served = j.get("model", "") + (f" ({j['system_fingerprint']})" if j.get("system_fingerprint") else "")
                stop, kinds = j["choices"][0].get("finish_reason"), ["text"]
            note = f"not accepted by the model, sent without: {', '.join(sorted(self.dropped))}" if self.dropped else None
            self.ledger.add(self.run_key, self.model, served, tin, tout, (tin * self.p_in + tout * self.p_out) / 1e6, note)
            if not text.strip():  # never let an empty output pass as a refusal
                raise SystemExit(f"{self.backend} returned no answer text (stop_reason={stop}, content={kinds}). "
                                 "Stopped so it is not scored as a refusal; finished answers are kept.")
            return text.strip()
        raise SystemExit(f"{self.backend}: no answer after 10 attempts (rate limits or network). Run the same command later to resume.")